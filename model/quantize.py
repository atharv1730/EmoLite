import json
import shutil
import time
from pathlib import Path

import torch
from transformers import DistilBertForSequenceClassification, DistilBertTokenizer

import config

SAMPLE_TEXTS = [
    "Wow!",
    "I am so happy today!",
    "This is absolutely disgusting and I hate it.",
    "I'm really scared about what might happen tomorrow at the meeting.",
    "Just a regular day, nothing special going on here at all.",
    "Surprise! I never expected you to show up at my birthday party after all these years of not talking.",
    "Feeling a bit sad and disappointed after everything that went wrong this week at work and home.",
    "The news made me curious and confused about how this could even be possible in the first place.",
]

FP32_SUBDIR = "fp32"


def _set_qengine():
    supported = torch.backends.quantized.supported_engines
    if "fbgemm" in supported:
        torch.backends.quantized.engine = "fbgemm"
    elif "qnnpack" in supported:
        torch.backends.quantized.engine = "qnnpack"


def _dir_size_mb(path: Path, skip_names: set[str] | None = None) -> float:
    skip_names = skip_names or set()
    total = 0
    for p in path.rglob("*"):
        if not p.is_file():
            continue
        if any(part in skip_names for part in p.parts):
            continue
        total += p.stat().st_size
    return total / (1024 * 1024)


def _load_fp_model(device):
    model = DistilBertForSequenceClassification.from_pretrained(config.MODEL_DIR)
    model.to(device)
    model.eval()
    return model


def _quantize(model):
    _set_qengine()
    model_cpu = model.cpu().eval()
    return torch.quantization.quantize_dynamic(
        model_cpu, {torch.nn.Linear}, dtype=torch.qint8
    )


def _save_quantized(qmodel, tokenizer, fp_model):
    config.QUANTIZED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(qmodel.state_dict(), config.QUANTIZED_MODEL_DIR / "pytorch_model.bin")
    tokenizer.save_pretrained(config.QUANTIZED_MODEL_DIR)
    fp_dir = config.QUANTIZED_MODEL_DIR / FP32_SUBDIR
    fp_model.cpu().save_pretrained(fp_dir)
    tokenizer.save_pretrained(fp_dir)
    src_cfg = config.MODEL_DIR / "config.json"
    if src_cfg.exists():
        shutil.copy2(src_cfg, config.QUANTIZED_MODEL_DIR / "config.json")


def load_quantized():
    """Rebuild quantized model from saved fp32 weights (cross-platform)."""
    _set_qengine()
    fp_dir = config.QUANTIZED_MODEL_DIR / FP32_SUBDIR
    model = DistilBertForSequenceClassification.from_pretrained(fp_dir)
    model.eval()
    model = model.cpu()
    try:
        return torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )
    except RuntimeError:
        # Some aarch64/Docker hosts lack a working quantized engine.
        return model


def _latency_ms(model, tokenizer, texts, device, n=100):
    model.eval()
    times = []
    with torch.no_grad():
        for i in range(n):
            text = texts[i % len(texts)]
            enc = tokenizer(
                text,
                truncation=True,
                padding="max_length",
                max_length=config.MAX_LENGTH,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            t0 = time.perf_counter()
            model(**enc)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    p50 = times[len(times) // 2]
    p95 = times[int(len(times) * 0.95)]
    return p50, p95


def quantize():
    from model.evaluate import evaluate
    from model.train import get_device

    device = get_device()
    cpu = torch.device("cpu")
    tokenizer = DistilBertTokenizer.from_pretrained(config.MODEL_DIR)

    fp_model = _load_fp_model(cpu)
    qmodel = _quantize(fp_model)
    _save_quantized(qmodel, tokenizer, fp_model)
    qmodel = load_quantized()

    orig_size = _dir_size_mb(config.MODEL_DIR)
    quant_size = _dir_size_mb(config.QUANTIZED_MODEL_DIR, skip_names={FP32_SUBDIR})

    fp_model = _load_fp_model(cpu)
    fp_p50, fp_p95 = _latency_ms(fp_model, tokenizer, SAMPLE_TEXTS, cpu)
    q_p50, q_p95 = _latency_ms(qmodel, tokenizer, SAMPLE_TEXTS, cpu)

    print("\nEvaluating original model...")
    fp_metrics = evaluate(
        model=fp_model.to(device),
        tokenizer=tokenizer,
        device=device,
        save_artifacts=False,
    )
    print("\nEvaluating quantized model...")
    q_metrics = evaluate(
        model=qmodel,
        tokenizer=tokenizer,
        device=cpu,
        save_artifacts=False,
    )

    size_red = 100.0 * (1 - quant_size / orig_size) if orig_size else 0.0
    p50_delta = 100.0 * (1 - q_p50 / fp_p50) if fp_p50 else 0.0
    p95_delta = 100.0 * (1 - q_p95 / fp_p95) if fp_p95 else 0.0
    f1_deg = 100.0 * (fp_metrics["weighted_f1"] - q_metrics["weighted_f1"]) / max(
        fp_metrics["weighted_f1"], 1e-12
    )

    def _latency_delta(pct):
        return f"{pct:.1f}% faster" if pct >= 0 else f"{abs(pct):.1f}% slower"

    headers = ["metric", "original", "quantized", "delta"]
    rows = [
        (
            "size_mb",
            f"{orig_size:.2f}",
            f"{quant_size:.2f}",
            f"{size_red:.1f}% smaller",
        ),
        ("p50_ms", f"{fp_p50:.2f}", f"{q_p50:.2f}", _latency_delta(p50_delta)),
        ("p95_ms", f"{fp_p95:.2f}", f"{q_p95:.2f}", _latency_delta(p95_delta)),
        (
            "weighted_f1",
            f"{fp_metrics['weighted_f1']:.4f}",
            f"{q_metrics['weighted_f1']:.4f}",
            f"{f1_deg:.2f}% degradation",
        ),
    ]
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print("\n" + fmt.format(*headers))
    print(fmt.format(*["-" * w for w in widths]))
    for row in rows:
        print(fmt.format(*row))

    summary = {
        "original_size_mb": round(orig_size, 2),
        "quantized_size_mb": round(quant_size, 2),
        "size_reduction_pct": round(size_red, 1),
        "original_p50_ms": round(fp_p50, 2),
        "quantized_p50_ms": round(q_p50, 2),
        "original_p95_ms": round(fp_p95, 2),
        "quantized_p95_ms": round(q_p95, 2),
        "original_weighted_f1": fp_metrics["weighted_f1"],
        "quantized_weighted_f1": q_metrics["weighted_f1"],
        "f1_degradation_pct": round(f1_deg, 2),
    }
    with open(config.ARTIFACTS_DIR / "quantize_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    quantize()
