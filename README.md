# EmoLite

A lightweight CPU-oriented text emotion classifier. DistilBERT is fine-tuned on Google's GoEmotions dataset, dynamically quantized for serving, and exposed through a FastAPI `/predict` endpoint.

Send a sentence and get one of seven emotions — **joy**, **anger**, **sadness**, **fear**, **surprise**, **disgust**, or **neutral** — plus a confidence score for every class.

## How it works

```
GoEmotions (Hugging Face, simplified)
        │
        ▼
data/prepare.py          collapse fine-grained labels → 7 classes
        │
        ▼
model/dataset.py         WordPiece tokenize, pad/truncate to 128 tokens
        │
        ▼
model/train.py           fine-tune DistilBERT, keep best validation F1
        │
        ▼
artifacts/model/         float32 checkpoint
        │
        ├─ model/evaluate.py   test metrics + confusion matrix
        │
        └─ model/quantize.py   dynamic INT8 on Linear layers
                │
                ▼
        artifacts/model_quantized/
                │
                ▼
        api/main.py            FastAPI loads the model and serves /predict
```

GoEmotions comments can carry several fine-grained labels. EmoLite keeps the first label, maps it into a coarse class, and trains a single-label classifier. The official train / validation / test splits are reused as-is.

| Coarse label | Fine emotions folded into it |
| --- | --- |
| joy | amusement, excitement, joy, love, optimism, pride, relief, gratitude, desire, caring, approval, admiration |
| anger | anger, annoyance, disapproval |
| sadness | sadness, grief, remorse, disappointment |
| fear | fear, nervousness |
| surprise | surprise, realization, curiosity, confusion |
| disgust | disgust |
| neutral | neutral |

Label ids used everywhere in the code live in `config.py`:

| id | emotion |
| --- | --- |
| 0 | joy |
| 1 | anger |
| 2 | sadness |
| 3 | fear |
| 4 | surprise |
| 5 | disgust |
| 6 | neutral |

## Results

Test-set scores for the float32 checkpoint (`artifacts/metrics.json`, 5,397 examples):

| Metric | Value |
| --- | --- |
| Weighted F1 | 0.686 |
| Accuracy | 0.688 |
| Macro F1 | 0.610 |

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| joy | 0.804 | 0.846 | 0.824 | 2,054 |
| anger | 0.571 | 0.546 | 0.559 | 703 |
| sadness | 0.603 | 0.519 | 0.558 | 287 |
| fear | 0.598 | 0.678 | 0.635 | 90 |
| surprise | 0.580 | 0.609 | 0.594 | 573 |
| disgust | 0.530 | 0.417 | 0.467 | 84 |
| neutral | 0.645 | 0.622 | 0.633 | 1,606 |

Joy is the strongest class. Fear and disgust have fewer than 100 test examples, so those scores move more when a handful of predictions change. The main mix-ups are joy ↔ neutral, anger → neutral, and disgust → anger.

![Confusion matrix](artifacts/confusion_matrix.png)

Quantization comparison from `artifacts/quantize_metrics.json` (CPU, 100 single-example forwards):

| Metric | Original | Quantized | Delta |
| --- | --- | --- | --- |
| Size | 255.66 MB | 132.52 MB | 48.2% smaller |
| Latency p50 | 17.99 ms | 30.53 ms | 69.7% slower |
| Latency p95 | 36.96 ms | 69.12 ms | 87.0% slower |
| Weighted F1 | 0.6856 | 0.6812 | 0.64% degradation |

Dynamic INT8 quantization stores `torch.nn.Linear` weights as 8-bit integers. Embeddings, layer norms, and activations stay float32, which is why the checkpoint shrinks by about half. On the machine that produced these numbers, the size win came with higher CPU latency. The API still serves the quantized model when a quantized backend is available, and falls back to float32 otherwise.

## Tech stack

- PyTorch
- Hugging Face Transformers / Datasets
- scikit-learn
- FastAPI
- Uvicorn
- Docker

## Project layout

```
EmoLite/
├── config.py              hyperparameters, paths, label map
├── data/prepare.py        load GoEmotions and collapse labels
├── model/dataset.py       tokenized PyTorch dataset
├── model/train.py         manual DistilBERT training loop
├── model/evaluate.py      test metrics + confusion matrix
├── model/quantize.py      dynamic INT8 quantization + comparison
├── api/main.py            FastAPI app
├── api/schemas.py         request / response models
├── artifacts/             metrics, confusion matrix, model checkpoints
├── Dockerfile             CPU-only serving image
└── requirements.txt
```

Training settings in `config.py`: DistilBERT `distilbert-base-uncased`, max length 128, batch size 32, learning rate `2e-5`, 3 epochs, 10% warmup, gradient clip 1.0. Training uses a hand-written PyTorch loop (AdamW, linear warmup then decay) and saves the checkpoint with the best validation weighted F1.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Model weight folders under `artifacts/` are gitignored. After cloning, train and quantize before serving locally, or build the Docker image from a machine that already has `artifacts/model_quantized/`.

## How to train

Run these from the repository root, in order:

```bash
python data/prepare.py          # load GoEmotions and collapse labels; prints class counts
python -m model.train           # fine-tune DistilBERT; writes artifacts/model/
python -m model.evaluate        # test metrics + artifacts/confusion_matrix.png
python -m model.quantize        # dynamic INT8 quantization + size/latency compare
```

`python data/prepare.py` is a smoke test. Training and evaluation call the same loader themselves and download GoEmotions through Hugging Face Datasets.

Device selection is CUDA, then Apple MPS, then CPU.

## How to run the API

The server loads the tokenizer from `artifacts/model_quantized/` and rebuilds the quantized model from the float32 copy in `artifacts/model_quantized/fp32/`.

**Local**

```bash
uvicorn api.main:app --reload
```

**Docker**

```bash
docker build -t emolite .
docker run -p 8000:8000 emolite
```

The image uses `python:3.11-slim` and the CPU PyTorch wheel. It copies only what serving needs: `config.py`, `api/`, `model/quantize.py`, and `artifacts/model_quantized/`.

OpenAPI docs are at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Liveness check. Returns `{"status": "ok"}`. |
| `POST` | `/predict` | Classify one string. |

`POST /predict` accepts `{"text": "..."}`. Empty or whitespace-only text is rejected with HTTP 422. Text longer than 512 characters is also rejected. The tokenizer still truncates to 128 tokens, so a shorter string can lose the tail of the sentence.

`latency_ms` is the model forward pass only. Tokenization time is not included.

## Example request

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

Health check:

```bash
curl -s http://127.0.0.1:8000/health
```

```json
{"status": "ok"}
```
