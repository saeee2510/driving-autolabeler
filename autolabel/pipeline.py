"""End-to-end run: auto-label KITTI frames, mine edge cases, evaluate, and write a report.

Usage:
    python -m autolabel.pipeline --root data --limit 1000 --download
"""
import argparse
import json
import os
import time

import numpy as np
from PIL import ImageDraw
from tqdm import tqdm

from .classes import CLASSES, map_kitti_ground_truth
from .edge_cases import EdgeCaseConfig, frame_uncertainty, random_review, select_for_review
from .metrics import evaluate_map, frame_label_errors, precision_recall_f1

COLORS = {"Car": "lime", "Pedestrian": "red", "Cyclist": "yellow", "Truck": "cyan"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="data", help="folder for the KITTI dataset")
    p.add_argument("--download", action="store_true", help="download KITTI via torchvision (~12 GB)")
    p.add_argument("--limit", type=int, default=1000, help="number of training frames to process")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--accept-thresh", type=float, default=0.5)
    p.add_argument("--review-budget", type=float, default=0.2, help="fraction of frames sent to review")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--out", default="reports")
    p.add_argument("--n-examples", type=int, default=12, help="edge-case images to save")
    return p.parse_args()


def run_detection(dataset, n, batch_size):
    """Run the detector over the first n frames; returns frames and throughput."""
    from .detector import detect, load_detector, pick_device  # torch import kept local

    device = pick_device()
    model, preprocess = load_detector(device)
    frames, start = [], time.perf_counter()
    for i in tqdm(range(0, n, batch_size), desc=f"labeling on {device}"):
        idx = list(range(i, min(i + batch_size, n)))
        items = [dataset[j] for j in idx]
        preds = detect(model, preprocess, [img for img, _ in items], device)
        for j, (img, target), pred in zip(idx, items, preds):
            gt_boxes, gt_labels = map_kitti_ground_truth(target)
            frames.append({
                "frame_id": os.path.splitext(os.path.basename(dataset.images[j]))[0],
                "index": j,
                "pred": pred,
                "gt": {"boxes": gt_boxes, "labels": gt_labels},
            })
    elapsed = time.perf_counter() - start
    return frames, {"device": str(device), "seconds": elapsed, "frames_per_sec": n / elapsed}


def accepted_labels(pred, thresh):
    keep = pred["scores"] >= thresh
    return pred["boxes"][keep], pred["labels"][keep]


def label_quality(frames, review_idx, thresh, iou):
    """Final dataset quality if `review_idx` frames get human (ground-truth) labels."""
    review = set(int(i) for i in review_idx)
    tp = fp = fn = 0
    for k, f in enumerate(frames):
        if k in review:
            tp += len(f["gt"]["labels"])  # a reviewer fixes the frame
            continue
        boxes, labels = accepted_labels(f["pred"], thresh)
        a, b, c = frame_label_errors(boxes, labels, f["gt"]["boxes"], f["gt"]["labels"], CLASSES, iou)
        tp, fp, fn = tp + a, fp + b, fn + c
    return {"tp": tp, "fp": fp, "fn": fn, **precision_recall_f1(tp, fp, fn)}


def save_example(dataset, frame, components, path, thresh):
    img = dataset[frame["index"]][0].convert("RGB")
    draw = ImageDraw.Draw(img)
    p = frame["pred"]
    for box, score, label in zip(p["boxes"], p["scores"], p["labels"]):
        if score < 0.2:
            continue
        dashed = score < thresh
        draw.rectangle(list(map(float, box)), outline=COLORS.get(label, "white"), width=1 if dashed else 3)
        draw.text((float(box[0]), float(box[1]) - 10), f"{label} {score:.2f}", fill=COLORS.get(label, "white"))
    header = f"{frame['frame_id']}  {components}"
    draw.rectangle([0, 0, 8 + 7 * len(header), 22], fill="black")
    draw.text((6, 6), header, fill="white")
    img.save(path, quality=90)


def write_report(path, summary):
    m, r = summary["detection"], summary["review"]
    lines = [
        "# Auto-labeling report",
        "",
        f"Frames: {summary['n_frames']} KITTI training frames | device: {summary['throughput']['device']} "
        f"| throughput: {summary['throughput']['frames_per_sec']:.1f} frames/sec",
        "",
        f"## Detection quality (AP @ IoU {summary['iou']})",
        "",
        "| Class | AP |",
        "| --- | --- |",
        *[f"| {c} | {'no ground truth' if np.isnan(v) else f'{v:.3f}'} |" for c, v in m["per_class_AP"].items()],
        f"| **mAP** | **{m['mAP']:.3f}** |",
        "",
        f"## Edge-case review ({summary['review_budget']:.0%} of frames reviewed)",
        "",
        "| Strategy | Label precision | Label recall | Label F1 |",
        "| --- | --- | --- | --- |",
        *[
            f"| {name} | {q['precision']:.3f} | {q['recall']:.3f} | {q['f1']:.3f} |"
            for name, q in [("Auto-labels only", r["none"]), ("Random review", r["random"]),
                            ("Edge-case review", r["edge_case"])]
        ],
        "",
        f"Edge-case frames ({summary['review_budget']:.0%} of the data) contain "
        f"**{r['error_share_in_edge_cases']:.1%}** of all auto-label errors "
        f"(random selection: {r['error_share_in_random']:.1%}).",
        "",
    ]
    with open(path, "w") as fh:
        fh.write("\n".join(lines))


def main():
    args = parse_args()
    from torchvision.datasets import Kitti

    os.makedirs(os.path.join(args.out, "edge_cases"), exist_ok=True)
    dataset = Kitti(args.root, train=True, download=args.download)
    n = min(args.limit, len(dataset))
    frames, throughput = run_detection(dataset, n, args.batch_size)

    cfg = EdgeCaseConfig(accept_thresh=args.accept_thresh)
    scored = [frame_uncertainty(f["pred"]["boxes"], f["pred"]["scores"], f["pred"]["labels"], cfg) for f in frames]
    uncertainties = np.array([s for s, _ in scored])
    edge_idx = select_for_review(uncertainties, args.review_budget)
    rand_idx = random_review(n, args.review_budget, seed=0)

    # Where do the auto-label mistakes live?
    errors = []
    for f in frames:
        boxes, labels = accepted_labels(f["pred"], args.accept_thresh)
        _, fp, fn = frame_label_errors(boxes, labels, f["gt"]["boxes"], f["gt"]["labels"], CLASSES, args.iou)
        errors.append(fp + fn)
    errors = np.array(errors)
    total_err = max(errors.sum(), 1)

    summary = {
        "n_frames": n,
        "iou": args.iou,
        "accept_thresh": args.accept_thresh,
        "review_budget": args.review_budget,
        "throughput": throughput,
        "detection": evaluate_map(frames, CLASSES, args.iou),
        "review": {
            "none": label_quality(frames, [], args.accept_thresh, args.iou),
            "random": label_quality(frames, rand_idx, args.accept_thresh, args.iou),
            "edge_case": label_quality(frames, edge_idx, args.accept_thresh, args.iou),
            "error_share_in_edge_cases": float(errors[edge_idx].sum() / total_err),
            "error_share_in_random": float(errors[rand_idx].sum() / total_err),
        },
    }

    review_set = set(int(i) for i in edge_idx)
    with open(os.path.join(args.out, "autolabels.jsonl"), "w") as fh:
        for k, f in enumerate(frames):
            p = f["pred"]
            fh.write(json.dumps({
                "frame_id": f["frame_id"],
                "needs_review": k in review_set,
                "uncertainty": float(uncertainties[k]),
                "components": scored[k][1],
                "detections": [
                    {"label": str(l), "score": round(float(s), 4), "box": [round(float(v), 1) for v in b]}
                    for b, s, l in zip(p["boxes"], p["scores"], p["labels"]) if s >= cfg.ambiguous_low
                ],
            }) + "\n")

    for rank, k in enumerate(edge_idx[: args.n_examples]):
        save_example(dataset, frames[k], scored[k][1],
                     os.path.join(args.out, "edge_cases", f"{rank:02d}_{frames[k]['frame_id']}.jpg"),
                     args.accept_thresh)

    with open(os.path.join(args.out, "metrics.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    write_report(os.path.join(args.out, "report.md"), summary)
    print(open(os.path.join(args.out, "report.md")).read())


if __name__ == "__main__":
    main()
