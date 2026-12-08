# Driving-Scene Auto-Labeler

Auto-labels driving images with a pretrained **PyTorch** detector, mines **edge cases** that need human review, and measures how much review those edge cases are worth, all on the **KITTI** driving dataset.

The question it answers: *if a labeling team can only review 20% of frames, which 20% should they look at?*

## How it works

```
KITTI frames ──► Faster R-CNN (PyTorch, COCO-pretrained)
                    │
                    ▼
           class mapping + rider merge      person + bicycle ──► Cyclist
                    │
                    ▼
           edge-case scoring per frame      ambiguous scores, rare classes, small objects
                    │
          ┌─────────┴──────────┐
          ▼                    ▼
   auto-accept frames    review queue (top 20%)
          │                    │
          └────────► evaluation vs KITTI ground truth ──► report.md, metrics.json, examples
```

1. **Detect.** `torchvision` Faster R-CNN (ResNet-50 FPN v2) runs on each frame with a low score floor (0.05), so weak detections are kept for AP and for spotting uncertainty.
2. **Add semantics.** COCO has no "cyclist" class. A `person` box overlapping a `bicycle` box (overlap ≥ 30% of the smaller box, bicycle score ≥ 0.3) is merged into one **Cyclist** box. Leftover bicycles are dropped, since KITTI labels riders, not parked bikes.
3. **Score uncertainty.** Each frame's score is a weighted count: detections in the ambiguous band `[0.2, 0.5)` (weight 1.0), rare classes like Cyclist/Truck (0.5), and objects under 25 px tall (0.5; KITTI's "hard" cutoff). Every flagged frame can be explained by its components.
4. **Route.** Detections ≥ 0.5 become auto-labels. The top 20% most uncertain frames go to a review queue.
5. **Evaluate.**
   - Per-class **AP@0.5** and **mAP** against KITTI ground truth.
   - **Label F1** of the final dataset under three strategies: auto-labels only, random 20% review, and edge-case 20% review. Reviewed frames are assumed to be fixed perfectly by a human.
   - **Error concentration:** what share of all auto-label mistakes sit inside the edge-case 20%.

## Results

Fill in from `reports/report.md` after your run.

| Metric | Value |
| --- | --- |
| Frames labeled | [N] |
| Throughput | [X] frames/sec on [GPU] |
| mAP@0.5 (Car / Pedestrian / Cyclist / Truck) | [X] |
| Label F1, auto-labels only | [X] |
| Label F1, random 20% review | [X] |
| Label F1, edge-case 20% review | [X] |
| Share of label errors in edge-case 20% | [X%] |

Example edge cases are saved in `reports/edge_cases/`. Thick boxes are auto-accepted; thin boxes are in the ambiguous band.

## Run it

**Google Colab (recommended, free GPU):** Runtime → Change runtime type → T4 GPU, then:

```bash
!git clone https://github.com/<your-username>/driving-autolabeler.git
%cd driving-autolabeler
!pip install -q -r requirements.txt
!python -m autolabel.pipeline --root data --download --limit 1000
```

`--download` fetches KITTI 2D object detection through `torchvision` (about 12 GB; KITTI's license is for non-commercial research use). Later runs can drop `--download`.

**Options:** `--accept-thresh 0.5`, `--review-budget 0.2`, `--iou 0.5`, `--batch-size 4`, `--limit 1000`.

**Outputs** in `reports/`: `report.md`, `metrics.json`, `autolabels.jsonl` (one line per frame: detections, uncertainty, components, `needs_review`) and `edge_cases/*.jpg`.

### Serve it as an API

```bash
docker build -t autolabeler .
docker run -p 8000:8000 autolabeler
curl -F "file=@frame.png" localhost:8000/label
```

It returns auto-labels, an uncertainty score with its components, and a `needs_review` flag.

### Tests

```bash
pip install -r requirements-dev.txt && pytest -q
```

GitHub Actions runs the tests on every push. The metric, matching, rider-merge and edge-case logic is pure numpy, so the tests run without a GPU or the dataset.

## Design decisions

- **Pretrained, not fine-tuned.** The baseline measures how far an off-the-shelf model gets on driving data. The gap to fine-tuned performance is part of the finding.
- **Simple, explainable uncertainty.** A weighted count is easy to debug and tune. A reviewer can see *why* a frame was flagged.
- **Random-review baseline.** Edge-case mining only counts as working if it beats spending the same budget at random.
- **Conservative merged scores.** A Cyclist box takes the lower of the person and bicycle scores.

## Limitations and next steps

- KITTI `DontCare` regions are not masked, so some correct detections in those regions count as false positives.
- Review is simulated as perfect. Real reviewers make mistakes and take time per frame.
- 2D camera only. KITTI also has LiDAR, which would help with small and occluded objects.
- Next: fine-tune the detector on KITTI classes, tune the uncertainty weights on a held-out split, and add an mAP regression gate in CI.

## Project structure

```
autolabel/
  classes.py      class mapping and person+bicycle -> Cyclist merge
  detector.py     PyTorch model loading and batched inference
  edge_cases.py   per-frame uncertainty and review selection
  metrics.py      IoU, VOC matching, AP/mAP, label precision/recall/F1
  pipeline.py     end-to-end run and report
api/app.py        FastAPI service
tests/            unit tests (numpy only)
```
