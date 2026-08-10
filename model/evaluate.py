import json

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer

import config
from data.prepare import prepare_data
from model.dataset import EmotionDataset
from model.train import get_device


def predict(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"]
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = outputs.logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.tolist())
    return all_labels, all_preds


def evaluate(model=None, tokenizer=None, device=None, save_artifacts=True):
    device = device or get_device()
    if tokenizer is None:
        tokenizer = DistilBertTokenizer.from_pretrained(config.MODEL_DIR)
    if model is None:
        model = DistilBertForSequenceClassification.from_pretrained(
            config.MODEL_DIR
        ).to(device)

    data = prepare_data()
    test_ds = EmotionDataset(data["test"]["text"], data["test"]["label"], tokenizer)
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE)

    y_true, y_pred = predict(model, test_loader, device)

    target_names = [config.LABEL_MAP[i] for i in sorted(config.LABEL_MAP)]
    report = classification_report(
        y_true, y_pred, target_names=target_names, output_dict=True
    )
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")
    accuracy = accuracy_score(y_true, y_pred)

    print(classification_report(y_true, y_pred, target_names=target_names))
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    if save_artifacts:
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=target_names,
            yticklabels=target_names,
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Confusion Matrix")
        config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(config.ARTIFACTS_DIR / "confusion_matrix.png", dpi=150)
        plt.close(fig)

        metrics = {
            "weighted_f1": weighted_f1,
            "accuracy": accuracy,
            "per_class": report,
        }
        with open(config.ARTIFACTS_DIR / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

    return {"weighted_f1": weighted_f1, "accuracy": accuracy, "per_class": report}


if __name__ == "__main__":
    evaluate()
