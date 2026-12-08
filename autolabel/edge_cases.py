"""Edge-case mining: score each frame's labeling uncertainty and pick frames for human review.

A frame is "hard" when the detector is unsure (detections just under the accept threshold),
when it contains rare classes, or when it has small (far-away) objects. The score is a simple
weighted count, so every flagged frame can be explained by its components.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class EdgeCaseConfig:
    accept_thresh: float = 0.5        # detections at/above this become auto-labels
    ambiguous_low: float = 0.2        # detections in [ambiguous_low, accept_thresh) are "unsure"
    rare_classes: tuple = ("Cyclist", "Truck")
    small_height_px: float = 25.0     # KITTI's "hard" difficulty uses 25 px minimum box height
    weights: dict = field(default_factory=lambda: {"ambiguous": 1.0, "rare": 0.5, "small": 0.5})


def frame_uncertainty(boxes, scores, labels, cfg: EdgeCaseConfig):
    """Return (uncertainty score, components dict) for one frame's raw detections."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    labels = np.asarray(labels, dtype=object).reshape(-1)
    accepted = scores >= cfg.accept_thresh
    ambiguous = (scores >= cfg.ambiguous_low) & ~accepted
    relevant = accepted | ambiguous
    heights = boxes[:, 3] - boxes[:, 1] if len(boxes) else np.zeros(0)
    components = {
        "ambiguous": int(ambiguous.sum()),
        "rare": int(np.isin(labels[relevant], cfg.rare_classes).sum()),
        "small": int(((heights < cfg.small_height_px) & relevant).sum()),
    }
    score = float(sum(cfg.weights[k] * v for k, v in components.items()))
    return score, components


def select_for_review(uncertainties, budget):
    """Indices of the top `budget` fraction of frames by uncertainty (ties keep input order)."""
    u = np.asarray(uncertainties, dtype=float)
    k = int(round(budget * len(u)))
    return np.argsort(-u, kind="stable")[:k]


def random_review(n_frames, budget, seed=0):
    """Random baseline: the same review budget spent on randomly chosen frames."""
    rng = np.random.default_rng(seed)
    k = int(round(budget * n_frames))
    return rng.choice(n_frames, size=k, replace=False)
