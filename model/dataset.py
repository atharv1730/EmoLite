import torch
from torch.utils.data import Dataset
from transformers import DistilBertTokenizer

import config


class EmotionDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding="max_length",
            max_length=config.MAX_LENGTH,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


if __name__ == "__main__":
    tokenizer = DistilBertTokenizer.from_pretrained(config.MODEL_NAME)
    ds = EmotionDataset(
        texts=["I am so happy today!", "This makes me angry.", "Feeling okay."],
        labels=[0, 1, 6],
        tokenizer=tokenizer,
    )
    item = ds[0]
    print(f"len={len(ds)}")
    print(f"input_ids shape: {item['input_ids'].shape}")
    print(f"attention_mask shape: {item['attention_mask'].shape}")
    print(f"labels shape: {item['labels'].shape} dtype={item['labels'].dtype} value={item['labels'].item()}")
