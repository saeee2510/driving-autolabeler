"""Detection and label-quality metrics (numpy only, so they are fast to unit test)."""
import numpy as np


def iou_matrix(a, b):
    """Pairwise IoU between boxes a (N,4) and b (M,4) in [x1, y1, x2, y2] format."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def match_class(pred_boxes, pred_scores, gt_boxes, iou_thr=0.5):
    """VOC-style matching for one class in one frame.

    Predictions are visited from highest to lowest score; each takes its best-IoU ground-truth
    box if that box is free and IoU >= threshold. Returns (sorted scores, tp flags, n_gt).
    """
    pred_boxes = np.asarray(pred_boxes, dtype=float).reshape(-1, 4)
    pred_scores = np.asarray(pred_scores, dtype=float).reshape(-1)
    gt_boxes = np.asarray(gt_boxes, dtype=float).reshape(-1, 4)
    order = np.argsort(-pred_scores, kind="stable")
    ious = iou_matrix(pred_boxes[order], gt_boxes)
    matched = np.zeros(len(gt_boxes), dtype=bool)
    tp = np.zeros(len(order), dtype=bool)
    for row in range(len(order)):
        if len(gt_boxes) == 0:
            break
        j = int(np.argmax(ious[row]))
        if ious[row, j] >= iou_thr and not matched[j]:
            matched[j] = True
            tp[row] = True
    return pred_scores[order], tp, len(gt_boxes)


def average_precision(scores, tp, n_gt):
    """All-point interpolated AP (PASCAL VOC 2010+). NaN when the class has no ground truth."""
    if n_gt == 0:
        return float("nan")
    scores = np.asarray(scores, dtype=float)
    tp = np.asarray(tp, dtype=bool)
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp = tp[order]
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(~tp)
    recall = tp_cum / n_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1)
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_map(frames, classes, iou_thr=0.5):
    """mAP over frames. Each frame: {"pred": {boxes, scores, labels}, "gt": {boxes, labels}}."""
    per_class = {}
    for cls in classes:
        all_scores, all_tp, total_gt = [], [], 0
        for f in frames:
            pm = np.asarray(f["pred"]["labels"], dtype=object) == cls
            gm = np.asarray(f["gt"]["labels"], dtype=object) == cls
            s, tp, n = match_class(
                np.asarray(f["pred"]["boxes"]).reshape(-1, 4)[pm],
                np.asarray(f["pred"]["scores"])[pm],
                np.asarray(f["gt"]["boxes"]).reshape(-1, 4)[gm],
                iou_thr,
            )
            all_scores.append(s)
            all_tp.append(tp)
            total_gt += n
        per_class[cls] = average_precision(
            np.concatenate(all_scores) if all_scores else [],
            np.concatenate(all_tp) if all_tp else [],
            total_gt,
        )
    valid = [v for v in per_class.values() if not np.isnan(v)]
    return {"per_class_AP": per_class, "mAP": float(np.mean(valid)) if valid else float("nan")}


def frame_label_errors(pred_boxes, pred_labels, gt_boxes, gt_labels, classes, iou_thr=0.5):
    """Count TP / FP / FN for a frame's final labels (no scores: greedy max-IoU matching)."""
    pred_boxes = np.asarray(pred_boxes, dtype=float).reshape(-1, 4)
    gt_boxes = np.asarray(gt_boxes, dtype=float).reshape(-1, 4)
    pred_labels = np.asarray(pred_labels, dtype=object)
    gt_labels = np.asarray(gt_labels, dtype=object)
    tp = fp = fn = 0
    for cls in classes:
        p = pred_boxes[pred_labels == cls]
        g = gt_boxes[gt_labels == cls]
        ious = iou_matrix(p, g)
        matches = 0
        while ious.size and ious.max() >= iou_thr:
            i, j = np.unravel_index(np.argmax(ious), ious.shape)
            matches += 1
            ious[i, :] = -1
            ious[:, j] = -1
        tp += matches
        fp += len(p) - matches
        fn += len(g) - matches
    return tp, fp, fn


def precision_recall_f1(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}
