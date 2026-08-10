import time

import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from transformers import DistilBertTokenizer

import config
from api.schemas import PredictRequest, PredictResponse
from model.quantize import load_quantized

MAX_CHARS = 512

tokenizer = DistilBertTokenizer.from_pretrained(config.QUANTIZED_MODEL_DIR)
model = load_quantized()
model.eval()

app = FastAPI(title="EmoLite")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="text must not be empty or whitespace-only")
    if len(text) > MAX_CHARS:
        raise HTTPException(
            status_code=422,
            detail=f"text exceeds maximum length of {MAX_CHARS} characters",
        )

    enc = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=config.MAX_LENGTH,
        return_tensors="pt",
    )

    with torch.no_grad():
        t0 = time.perf_counter()
        outputs = model(**enc)
        latency_ms = (time.perf_counter() - t0) * 1000

    probs = F.softmax(outputs.logits, dim=-1)[0]
    pred_id = int(probs.argmax().item())
    all_scores = {
        config.LABEL_MAP[i]: float(probs[i].item()) for i in sorted(config.LABEL_MAP)
    }
    return PredictResponse(
        predicted_emotion=config.LABEL_MAP[pred_id],
        confidence=all_scores[config.LABEL_MAP[pred_id]],
        all_scores=all_scores,
        latency_ms=latency_ms,
    )
