import numpy as np

from autolabel.classes import map_coco_detections, map_kitti_ground_truth, merge_riders
from autolabel.edge_cases import EdgeCaseConfig, frame_uncertainty, random_review, select_for_review


def test_rider_merge_creates_cyclist():
    boxes = [[100, 50, 140, 150], [95, 100, 150, 160]]  # person on top of bicycle
    b, s, l = merge_riders(boxes, [0.9, 0.8], ["Pedestrian", "Bicycle"])
    assert l.tolist() == ["Cyclist"]
    assert b[0].tolist() == [95, 50, 150, 160]
    assert s[0] == 0.8


def test_pedestrian_far_from_bike_stays_pedestrian_and_bike_dropped():
    b, s, l = merge_riders([[0, 0, 20, 60], [300, 300, 350, 340]], [0.9, 0.9], ["Pedestrian", "Bicycle"])
    assert l.tolist() == ["Pedestrian"]


def test_weak_bicycle_does_not_convert_pedestrian():
    _, _, l = merge_riders([[100, 50, 140, 150], [95, 100, 150, 160]], [0.9, 0.1], ["Pedestrian", "Bicycle"])
    assert l.tolist() == ["Pedestrian"]


def test_each_bike_used_once():
    boxes = [[100, 50, 140, 150], [102, 52, 142, 152], [95, 100, 150, 160]]
    _, _, l = merge_riders(boxes, [0.9, 0.8, 0.9], ["Pedestrian", "Pedestrian", "Bicycle"])
    assert sorted(l.tolist()) == ["Cyclist", "Pedestrian"]


def test_coco_mapping_drops_unused_classes():
    _, _, l = map_coco_detections([[0, 0, 10, 10], [0, 0, 5, 5]], [0.9, 0.9], [3, 15])  # car, bench
    assert l.tolist() == ["Car"]


def test_kitti_gt_mapping():
    objs = [{"type": "Van", "bbox": [0, 0, 10, 10]}, {"type": "DontCare", "bbox": [1, 1, 2, 2]}]
    boxes, labels = map_kitti_ground_truth(objs)
    assert labels.tolist() == ["Car"] and boxes.shape == (1, 4)


def test_uncertainty_components():
    cfg = EdgeCaseConfig()
    boxes = [[0, 0, 50, 100], [0, 0, 20, 15], [0, 0, 40, 80], [0, 0, 40, 80]]
    scores = [0.95, 0.3, 0.9, 0.1]  # confident, ambiguous+small, confident cyclist, ignored
    labels = ["Car", "Pedestrian", "Cyclist", "Truck"]
    score, comp = frame_uncertainty(boxes, scores, labels, cfg)
    assert comp == {"ambiguous": 1, "rare": 1, "small": 1}
    assert score == 2.0


def test_empty_frame_has_zero_uncertainty():
    score, comp = frame_uncertainty([], [], [], EdgeCaseConfig())
    assert score == 0.0 and comp == {"ambiguous": 0, "rare": 0, "small": 0}


def test_select_for_review_picks_top_fraction():
    idx = select_for_review([0.0, 3.0, 1.0, 2.0, 0.5], budget=0.4)
    assert idx.tolist() == [1, 3]


def test_random_review_size_and_uniqueness():
    idx = random_review(100, 0.2, seed=1)
    assert len(idx) == 20 and len(set(idx.tolist())) == 20
