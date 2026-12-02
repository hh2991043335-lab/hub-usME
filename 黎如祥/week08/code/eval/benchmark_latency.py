# -*- coding: utf-8 -*-
"""
BiEncoder vs CrossEncoder 的推理成本对比（本次作业新增）

为什么单独测：
  - BiEncoder 可以把句子离线编码成向量，在线只做向量内积/ANN（O(1) 召回）；
  - CrossEncoder 每对都要过一次 BERT（O(N) 逐对打分），只能做 Top-K 精排。
  课程讲了 O(1)/O(N)，这里给出本机实测数字。

测法：batch=1 单条延迟 + batch=64 吞吐，各 100 次取平均（warmup 5 次）。
"""

import sys
import time
from pathlib import Path

import torch

CODE = Path(__file__).resolve().parents[1]        # week08/code
sys.path.insert(0, str(CODE))
from common.data import load_jsonl                # noqa: E402
from common.model import build_biencoder, build_crossencoder  # noqa: E402
from transformers import BertTokenizer            # noqa: E402

ROOT = CODE.parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BERT = r"D:\Env\models\bert-base-chinese"
VAL = CODE / "data" / "afqmc" / "validation.jsonl"


def bench(model, tok, pairs, batch_size, max_length, arch):
    model.eval()
    times = []
    with torch.no_grad():
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start:start + batch_size]
            if arch == "bi":
                enc_a = tok([p["sentence1"] for p in chunk], padding=True, truncation=True,
                            max_length=max_length, return_tensors="pt").to(DEVICE)
                enc_b = tok([p["sentence2"] for p in chunk], padding=True, truncation=True,
                            max_length=max_length, return_tensors="pt").to(DEVICE)
                a = {k: enc_a[k] for k in ("input_ids", "attention_mask", "token_type_ids")}
                b = {k: enc_b[k] for k in ("input_ids", "attention_mask", "token_type_ids")}
            else:
                enc = tok([p["sentence1"] for p in chunk], [p["sentence2"] for p in chunk],
                          padding=True, truncation=True, max_length=max_length,
                          return_tensors="pt").to(DEVICE)
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if arch == "bi":
                model(a, b)
            else:
                model(enc["input_ids"], enc["attention_mask"], enc["token_type_ids"])
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
    # 跳过前 5 个 batch 的 warmup
    times = times[5:] or times
    return sum(times) / len(times) / batch_size * 1000  # ms/pair


def main():
    pairs = load_jsonl(VAL)[:512]
    tok = BertTokenizer.from_pretrained(BERT)
    bi = build_biencoder(BERT, pool="mean", num_hidden_layers=4).to(DEVICE)
    cross = build_crossencoder(BERT, num_hidden_layers=4).to(DEVICE)

    for name, batch in [("batch=1", 1), ("batch=64", 64)]:
        bi_ms = bench(bi, tok, pairs[:128], batch, 64, "bi")
        cr_ms = bench(cross, tok, pairs[:128], batch, 128, "cross")
        print(f"{name}: Bi {bi_ms:.3f} ms/pair | Cross {cr_ms:.3f} ms/pair | "
              f"Cross/Bi = {cr_ms / bi_ms:.1f}×")

    print("\n注：Bi 的 ms/pair 是「编码两句话」的成本；真实检索时文档向量可离线预计算，"
          "在线只剩一次向量检索（O(1)），Cross 则是每个候选一次完整前向（O(N)）。")


if __name__ == "__main__":
    main()
