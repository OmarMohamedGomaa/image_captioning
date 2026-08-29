"""FastAPI API: POST an image, get a generated caption back.

Usage:
    uvicorn api:app --host 0.0.0.0 --port 8000
    # then: curl -F "file=@photo.jpg" http://localhost:8000/caption

Set the CAPTION_MODEL_CHECKPOINT environment variable to point at a
non-default checkpoint path if needed.
"""

import io
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel

from image_captioning.checkpoint import load_checkpoint
from image_captioning.config import cfg, get_device
from image_captioning.data.dataset import build_transform
from image_captioning.engine.inference import generate_caption
from image_captioning.models.feature_extractor import build_feature_extractor

CHECKPOINT_PATH = os.environ.get("CAPTION_MODEL_CHECKPOINT", cfg.checkpoint_path)

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = get_device()
    caption_model, vocab, max_len = load_checkpoint(CHECKPOINT_PATH, device)
    feature_extractor = build_feature_extractor(device)

    state["model"] = caption_model
    state["feature_extractor"] = feature_extractor
    state["vocab"] = vocab
    state["max_len"] = max_len
    state["transform"] = build_transform()
    state["device"] = device

    yield
    state.clear()


app = FastAPI(title="Image Captioning API", lifespan=lifespan)


class CaptionResponse(BaseModel):
    caption: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/caption", response_model=CaptionResponse)
async def caption(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not read image file") from exc

    image_tensor = state["transform"](image)
    text = generate_caption(
        state["model"], state["feature_extractor"], state["vocab"],
        image_tensor, state["device"], state["max_len"],
    )
    return CaptionResponse(caption=text)
