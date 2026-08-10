from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_DIR = ARTIFACTS_DIR / "model"
QUANTIZED_MODEL_DIR = ARTIFACTS_DIR / "model_quantized"

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128
BATCH_SIZE = 32
LEARNING_RATE = 2e-5
NUM_EPOCHS = 3
WARMUP_RATIO = 0.1
MAX_GRAD_NORM = 1.0
LABEL_MAP = {
    0: "joy",
    1: "anger",
    2: "sadness",
    3: "fear",
    4: "surprise",
    5: "disgust",
    6: "neutral",
}
