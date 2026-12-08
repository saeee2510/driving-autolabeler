"""FastAPI service: upload a driving image, get auto-labels plus a needs-review flag.

Run: uvicorn api.app:app --port 8000
"""
import io
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from autolabel.detector import detect, load_detector, pick_device
from autolabel.edge_cases import EdgeCaseConfig, frame_uncertainty

STATE = {}
CFG = EdgeCaseConfig()
REVIEW_THRESHOLD = 1.0  # uncertainty at/above this flags the frame for human review


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = pick_device()
    STATE["device"] = device
    STATE["model"], STATE["preprocess"] = load_detector(device)
    yield
    STATE.clear()


app = FastAPI(title="Driving-scene auto-labeler", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "device": str(STATE.get("device"))}


@app.post("/label")
async def label(file: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Not a valid image")
    pred = detect(STATE["model"], STATE["preprocess"], [img], STATE["device"])[0]
    score, components = frame_uncertainty(pred["boxes"], pred["scores"], pred["labels"], CFG)
    return {
        "needs_review": score >= REVIEW_THRESHOLD,
        "uncertainty": score,
        "components": components,
        "labels": [
            {"label": str(l), "score": round(float(s), 4), "box": [round(float(v), 1) for v in b]}
            for b, s, l in zip(pred["boxes"], pred["scores"], pred["labels"])
            if s >= CFG.accept_thresh
        ],
    }
