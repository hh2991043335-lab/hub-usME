"""Train Bi-Encoder and Cross-Encoder on LCQMC using the same frozen BERT initialization."""
import argparse
import hashlib
import platform
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from data import DEFAULT_DATA, ROOT, SEED, json_write, load_splits
from metrics import score_metrics, select_threshold
from models import BASE_MODEL, LAYERS, Matcher, checkpoint_state, device_for, precision

BATCH_SIZE = 48
EVAL_BATCH_SIZE = 96
EPOCHS = 3
LR = 3e-4


@torch.inference_mode()
def neural_scores(model, tokenizer, rows, device, batch_size=EVAL_BATCH_SIZE):
    model.eval()
    output = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        with precision(device):
            values = model.scores(tokenizer, [r.left for r in batch], [r.right for r in batch], device)
        output.extend(values.float().cpu().tolist())
    return output


def train(kind, base, train_rows, val_rows, device, output, epochs=EPOCHS):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    model = Matcher(kind, base).to(device)
    tokenizer = AutoTokenizer.from_pretrained(base, use_fast=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    parameter_count = sum(p.numel() for p in trainable)
    opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.01, fused=device.type == "cuda")
    total_steps = ((len(train_rows) + BATCH_SIZE - 1) // BATCH_SIZE) * epochs
    scheduler = get_linear_schedule_with_warmup(opt, total_steps // 10, total_steps)
    y_val = [r.label for r in val_rows]
    history, step_history, best = [], [], -1
    started = time.perf_counter()
    step = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print(kind, "trainable parameters", parameter_count, "steps", total_steps, flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_rows))
        swap = rng.integers(0, 2, len(order), dtype=np.int8)
        losses = []
        count, loss_sum = 0, 0.0
        for start in range(0, len(order), BATCH_SIZE):
            batch = [train_rows[i] for i in order[start:start + BATCH_SIZE]]
            left, right = [], []
            for row, reverse in zip(batch, swap[start:start + len(batch)], strict=True):
                a, b = (row.right, row.left) if reverse else (row.left, row.right)
                left.append(a)
                right.append(b)
            target = torch.tensor([row.label for row in batch], dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            with precision(device):
                loss = model.loss(tokenizer, left, right, target, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            step += 1
            value = loss.detach().item()
            losses.append(value)
            count += len(batch)
            loss_sum += value * len(batch)
            if step % 50 == 0:
                log = {"epoch": epoch, "step": step, "batch_loss": float(np.mean(losses[-50:]))}
                step_history.append(log)
                print(kind, log, flush=True)
        scores = neural_scores(model, tokenizer, val_rows, device)
        threshold = select_threshold(y_val, scores)
        val = score_metrics(y_val, scores, threshold)
        record = {"epoch": epoch, "step": step, "train_loss": loss_sum / count,
                  "validation": val, "seconds": time.perf_counter() - started}
        history.append(record)
        if val["positive_f1"] > best:
            best = val["positive_f1"]
            torch.save({"kind": kind, "base_model": BASE_MODEL, "layers": LAYERS,
                        "epoch": epoch, "threshold": threshold, "state": checkpoint_state(model)},
                       checkpoints / f"{kind}.pt")
        json_write(output / "results" / f"{kind}_training.json", {
            "kind": kind, "layers": LAYERS, "batch_size": BATCH_SIZE, "learning_rate": LR,
            "trainable_parameters": parameter_count,
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None,
            "history": history, "steps": step_history,
        })
        print(kind, record, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "repro")
    parser.add_argument("--base", default=BASE_MODEL)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--method", choices=["both", "bi", "cross"], default="both")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    device = device_for(args.device)
    splits, stats = load_splits(args.data_dir)
    json_write(args.output / "results" / "splits.json", stats)
    json_write(args.output / "results" / "environment.json", {
        "python": platform.python_version(), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "precision": "bf16 autocast" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32",
        "base_model": BASE_MODEL, "seed": SEED,
        "base_files_sha256": {n: hashlib.sha256((Path(args.base) / n).read_bytes()).hexdigest()
                             for n in ("pytorch_model.bin", "config.json", "tokenizer.json")
                             if (Path(args.base) / n).is_file()},
    })
    print({n: len(rows) for n, rows in splits.items()}, flush=True)
    for kind in ("bi", "cross") if args.method == "both" else (args.method,):
        train(kind, args.base, splits["train"], splits["validation"], device, args.output, args.epochs)
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
