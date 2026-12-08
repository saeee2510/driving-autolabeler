"""PyTorch detector wrapper: a COCO-pretrained Faster R-CNN (torchvision) mapped to driving classes."""
import torch
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)

from .classes import map_coco_detections


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_detector(device, score_floor=0.05):
    """Load the pretrained model. A low score floor keeps weak detections for AP and edge-case mining."""
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=score_floor)
    model.eval().to(device)
    return model, weights.transforms()


@torch.inference_mode()
def detect(model, preprocess, images, device):
    """Run a batch of PIL images; return per-image dicts of KITTI-class boxes, scores, labels."""
    batch = [preprocess(img).to(device) for img in images]
    outputs = model(batch)
    results = []
    for out in outputs:
        boxes, scores, labels = map_coco_detections(
            out["boxes"].cpu().numpy(),
            out["scores"].cpu().numpy(),
            out["labels"].cpu().numpy(),
        )
        results.append({"boxes": boxes, "scores": scores, "labels": labels})
    return results
