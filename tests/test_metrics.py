import math

import numpy as np

from autolabel.metrics import (
    average_precision,
    evaluate_map,
    frame_label_errors,
    iou_matrix,
    match_class,
    precision_recall_f1,
)


def test_iou_identical_and_disjoint():
    a = [[0, 0, 10, 10]]
    assert iou_matrix(a, a)[0, 0] == 1.0
    assert iou_matrix(a, [[20, 20, 30, 30]])[0, 0] == 0.0


def test_iou_half_overlap():
    # 10x10 boxes overlapping by 5x10 -> inter 50, union 150
    assert math.isclose(iou_matrix([[0, 0, 10, 10]], [[5, 0, 15, 10]])[0, 0], 1 / 3)


def test_iou_empty_inputs():
    assert iou_matrix([], [[0, 0, 1, 1]]).shape == (0, 1)


def test_match_does_not_double_count_one_gt():
    preds = [[0, 0, 10, 10], [0, 0, 10, 10]]
    scores, tp, n_gt = match_class(preds, [0.9, 0.8], [[0, 0, 10, 10]])
    assert n_gt == 1
    assert tp.tolist() == [True, False]
    assert scores.tolist() == [0.9, 0.8]


def test_ap_perfect_and_no_gt():
    assert average_precision([0.9, 0.8], [True, True], 2) == 1.0
    assert math.isnan(average_precision([0.9], [False], 0))


def test_ap_false_positive_ranked_first():
    # FP at top, TP second: precision at full recall is 0.5
    assert math.isclose(average_precision([0.9, 0.8], [False, True], 1), 0.5)


def test_ap_missed_gt_caps_recall():
    assert math.isclose(average_precision([0.9], [True], 2), 0.5)


def test_evaluate_map_per_class():
    frames = [{
        "pred": {"boxes": np.array([[0, 0, 10, 10], [50, 50, 60, 60]]), "scores": np.array([0.9, 0.7]),
                 "labels": np.array(["Car", "Pedestrian"], dtype=object)},
        "gt": {"boxes": np.array([[0, 0, 10, 10]]), "labels": np.array(["Car"], dtype=object)},
    }]
    result = evaluate_map(frames, ("Car", "Pedestrian"))
    assert result["per_class_AP"]["Car"] == 1.0
    assert math.isnan(result["per_class_AP"]["Pedestrian"])
    assert result["mAP"] == 1.0


def test_frame_label_errors_counts():
    tp, fp, fn = frame_label_errors(
        [[0, 0, 10, 10], [100, 100, 110, 110]], ["Car", "Car"],
        [[0, 0, 10, 10], [200, 200, 210, 210]], ["Car", "Car"],
        ("Car",),
    )
    assert (tp, fp, fn) == (1, 1, 1)


def test_wrong_class_is_fp_and_fn():
    assert frame_label_errors([[0, 0, 10, 10]], ["Truck"], [[0, 0, 10, 10]], ["Car"], ("Car", "Truck")) == (0, 1, 1)


def test_precision_recall_f1():
    q = precision_recall_f1(8, 2, 2)
    assert math.isclose(q["precision"], 0.8) and math.isclose(q["f1"], 0.8)
    assert precision_recall_f1(0, 0, 0)["f1"] == 0.0
