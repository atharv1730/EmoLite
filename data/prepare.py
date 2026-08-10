import sys
from collections import Counter
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

FINE_TO_COARSE = {
    "amusement": "joy",
    "excitement": "joy",
    "joy": "joy",
    "love": "joy",
    "optimism": "joy",
    "pride": "joy",
    "relief": "joy",
    "gratitude": "joy",
    "desire": "joy",
    "caring": "joy",
    "approval": "joy",
    "admiration": "joy",
    "anger": "anger",
    "annoyance": "anger",
    "disapproval": "anger",
    "sadness": "sadness",
    "grief": "sadness",
    "remorse": "sadness",
    "disappointment": "sadness",
    "fear": "fear",
    "nervousness": "fear",
    "surprise": "surprise",
    "realization": "surprise",
    "curiosity": "surprise",
    "confusion": "surprise",
    "disgust": "disgust",
    "neutral": "neutral",
}

COARSE_TO_ID = {name: idx for idx, name in config.LABEL_MAP.items()}
FINE_TO_ID = {
    fine: COARSE_TO_ID[coarse] for fine, coarse in FINE_TO_COARSE.items()
}


def _collapse_example(example, id2fine):
    fine_ids = example["labels"]
    if not fine_ids:
        return {"text": example["text"], "label": -1}
    fine_name = id2fine[fine_ids[0]]
    label = FINE_TO_ID.get(fine_name, -1)
    return {"text": example["text"], "label": label}


def _print_distribution(split_name, labels):
    total = len(labels)
    counts = Counter(labels)
    print(f"\n{split_name} ({total} examples)")
    for idx in sorted(config.LABEL_MAP):
        name = config.LABEL_MAP[idx]
        n = counts.get(idx, 0)
        pct = 100.0 * n / total if total else 0.0
        print(f"  {name:10s}: {n:6d} ({pct:5.1f}%)")


def prepare_data() -> DatasetDict:
    raw = load_dataset("google-research-datasets/go_emotions", "simplified")
    id2fine = raw["train"].features["labels"].feature.names

    processed = {}
    for split_name, split in raw.items():
        mapped = split.map(
            lambda ex: _collapse_example(ex, id2fine),
            remove_columns=split.column_names,
        )
        mapped = mapped.filter(lambda ex: ex["label"] >= 0)
        processed[split_name] = Dataset.from_dict(
            {"text": mapped["text"], "label": mapped["label"]}
        )
        _print_distribution(split_name, processed[split_name]["label"])

    return DatasetDict(processed)


if __name__ == "__main__":
    prepare_data()
