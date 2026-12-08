"""Class taxonomy: map COCO detector outputs and KITTI ground truth onto one label set.

The detector is pretrained on COCO, which has no "cyclist" class. A cyclist shows up as a
`person` box overlapping a `bicycle` box, so `merge_riders` turns those pairs into one
Cyclist box. This is a small example of adding semantics on top of raw detections.
"""
import numpy as np

CLASSES = ("Car", "Pedestrian", "Cyclist", "Truck")

# torchvision COCO category ids -> intermediate names (Bicycle is only used for rider merging)
COCO_TO_KITTI = {
    1: "Pedestrian",  # person
    2: "Bicycle",     # bicycle
    3: "Car",         # car
    8: "Truck",       # truck
}

# KITTI ground-truth types -> evaluation classes (others, incl. DontCare/Misc/Tram, are dropped)
KITTI_GT_MAP = {
    "Car": "Car",
    "Van": "Car",
    "Pedestrian": "Pedestrian",
    "Person_sitting": "Pedestrian",
    "Cyclist": "Cyclist",
    "Truck": "Truck",
}


def overlap_over_min_area(a, b):
    """Intersection divided by the smaller box's area (1.0 when one box sits inside the other)."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    smaller = min(area_a, area_b)
    return inter / smaller if smaller > 0 else 0.0


def merge_riders(boxes, scores, labels, min_overlap=0.3, min_bike_score=0.3):
    """Merge person+bicycle pairs into Cyclist boxes; drop leftover bicycles.

    Greedy by person score: each bicycle is used at most once. The merged box is the union of
    both boxes and its score is the lower of the two (a conservative confidence).
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    labels = np.asarray(labels, dtype=object).reshape(-1)

    persons = np.where(labels == "Pedestrian")[0]
    bikes = [b for b in np.where(labels == "Bicycle")[0] if scores[b] >= min_bike_score]
    used_bikes, merged_persons = set(), set()
    out_boxes, out_scores, out_labels = [], [], []

    for p in persons[np.argsort(-scores[persons], kind="stable")]:
        best, best_overlap = None, min_overlap
        for b in bikes:
            if b in used_bikes:
                continue
            ov = overlap_over_min_area(boxes[p], boxes[b])
            if ov >= best_overlap:
                best, best_overlap = b, ov
        if best is not None:
            used_bikes.add(best)
            merged_persons.add(p)
            pb, bb = boxes[p], boxes[best]
            out_boxes.append([min(pb[0], bb[0]), min(pb[1], bb[1]), max(pb[2], bb[2]), max(pb[3], bb[3])])
            out_scores.append(min(scores[p], scores[best]))
            out_labels.append("Cyclist")

    for i in range(len(labels)):
        if labels[i] == "Bicycle" or i in merged_persons:
            continue
        out_boxes.append(boxes[i].tolist())
        out_scores.append(scores[i])
        out_labels.append(labels[i])

    return (
        np.asarray(out_boxes, dtype=float).reshape(-1, 4),
        np.asarray(out_scores, dtype=float),
        np.asarray(out_labels, dtype=object),
    )


def map_coco_detections(boxes, scores, coco_labels):
    """Keep only COCO classes we care about, rename them, then merge riders into cyclists."""
    keep = [i for i, c in enumerate(coco_labels) if int(c) in COCO_TO_KITTI]
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)[keep]
    scores = np.asarray(scores, dtype=float)[keep]
    names = np.asarray([COCO_TO_KITTI[int(coco_labels[i])] for i in keep], dtype=object)
    return merge_riders(boxes, scores, names)


def map_kitti_ground_truth(objects):
    """Convert torchvision Kitti targets (list of dicts) into eval-class boxes and labels."""
    boxes, labels = [], []
    for obj in objects:
        cls = KITTI_GT_MAP.get(obj["type"])
        if cls is not None:
            boxes.append(list(obj["bbox"]))
            labels.append(cls)
    return np.asarray(boxes, dtype=float).reshape(-1, 4), np.asarray(labels, dtype=object)
