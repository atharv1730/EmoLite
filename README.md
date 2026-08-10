# EmoLite

A lightweight CPU-optimized text emotion classifier — DistilBERT fine-tuned on GoEmotions, quantized for fast inference, served via FastAPI.

## Results

| Metric | Value |
| --- | --- |
| Weighted F1 | 0.686 |
| Accuracy | 0.688 |
| Model size (original) | 255.66 MB |
| Model size (quantized) | 132.52 MB (−48.2%) |
| Latency p50 (quantized) | 30.53 ms |
| Latency p95 (quantized) | 69.12 ms |

![Confusion matrix](artifacts/confusion_matrix.png)

## Tech Stack

- PyTorch
- HuggingFace Transformers / Datasets
- scikit-learn
- FastAPI
- Uvicorn
- Docker

## How to Train

```bash
python data/prepare.py          # load GoEmotions and collapse 27→7 labels
python -m model.train           # fine-tune DistilBERT (manual training loop)
python -m model.evaluate        # test metrics + confusion matrix
python -m model.quantize        # dynamic INT8 quantization + size/latency compare
```

## How to Run the API

**Docker**

```bash
docker build -t emolite .
docker run -p 8000:8000 emolite
```

**Local**

```bash
uvicorn api.main:app --reload
```

## Example Request

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"I am so happy and grateful for everything today!"}'
```

```json
{
  "predicted_emotion": "joy",
  "confidence": 0.993,
  "all_scores": {
    "joy": 0.993,
    "anger": 0.002,
    "sadness": 0.001,
    "fear": 0.0004,
    "surprise": 0.001,
    "disgust": 0.0003,
    "neutral": 0.003
  },
  "latency_ms": 108.13
}
```
