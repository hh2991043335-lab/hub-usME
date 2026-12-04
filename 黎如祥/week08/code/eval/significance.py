# -*- coding: utf-8 -*-
"""
显著性检验：换数据集 / 换基模带来的 F1 差异，是真实提升还是 4,316 对 val 的噪声？

做法：按句对配对 bootstrap（重采样 2000 次），重算 F1(weighted) / F1(正例) / AUC 并取差，
给 95% 置信区间。区间跨 0 → 不能宣称更好。

用法：python code/eval/significance.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]          # week08/code
ROOT = CODE.parent
sys.path.insert(0, str(CODE))
from common.data import CrossEncoderDataset, PairDataset  # noqa: E402
from common.metrics import eval_biencoder, eval_crossencoder  # noqa: E402
from common.model import build_biencoder, build_crossencoder  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from transformers import BertTokenizer  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VAL = CODE / "data" / "afqmc" / "validation.jsonl"
CKPT = CODE / "outputs" / "checkpoints"
LOGS = CODE / "outputs" / "logs"
RESULTS = ROOT / "results"


def load_scores(tag, arch):
    prefix = "biencoder_cosine" if arch == "Bi" else "crossencoder"
    ckpt = torch.load(CKPT / f"{prefix}_{tag}_best.pt", map_location=DEVICE, weights_only=False)
    args = ckpt["args"]
    tok = BertTokenizer.from_pretrained(args["bert_path"])
    if arch == "Bi":
        model = build_biencoder(args["bert_path"], pool=args.get("pool", "mean"),
                                num_hidden_layers=args.get("num_hidden_layers")).to(DEVICE)
        model.load_state_dict(ckpt["state_dict"])
        ds = PairDataset(VAL, tok, args.get("max_length", 64))
        loader = DataLoader(ds, batch_size=64, shuffle=False)
        m = eval_biencoder(model, loader, DEVICE, find_threshold=True)
        return np.array(m["similarities"]), np.array(m["labels"]), float(m["threshold"])
    model = build_crossencoder(args["bert_path"],
                               num_hidden_layers=args.get("num_hidden_layers")).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    ds = CrossEncoderDataset(VAL, tok, args.get("max_length", 128))
    loader = DataLoader(ds, batch_size=64, shuffle=False)
    m = eval_crossencoder(model, loader, DEVICE)
    logits = np.array(m["logits"])
    mx = logits.max(1, keepdims=True)
    prob = (np.exp(logits[:, 1:2] - mx) /
            np.exp(logits - mx).sum(1, keepdims=True))[:, 0]
    return prob, np.array(m["labels"]), 0.5


def scores_to_pred(scores, threshold):
    return (scores >= threshold).astype(int)


def metrics(y, p, s):
    return {
        "f1w": f1_score(y, p, average="weighted", zero_division=0),
        "f1pos": f1_score(y, p, average="binary", pos_label=1, zero_division=0),
        "auc": roc_auc_score(y, s),
    }


def bootstrap(a, b, n_boot=2000, seed=42):
    """a, b = (scores, labels, threshold)；返回各指标 diff 的 mean/CI。"""
    sa, ya, ta = a
    sb, yb, tb = b
    assert (ya == yb).all()
    n = len(ya)
    rng = np.random.default_rng(seed)
    diffs = {k: [] for k in ("f1w", "f1pos", "auc")}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ma = metrics(ya[idx], scores_to_pred(sa[idx], ta), sa[idx])
        mb = metrics(yb[idx], scores_to_pred(sb[idx], tb), sb[idx])
        for k in diffs:
            diffs[k].append(ma[k] - mb[k])
    out = {}
    for k, v in diffs.items():
        v = np.array(v)
        out[k] = (float(v.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return out


PAIRS = [
    ("lcqmc_roberta_bi", "lcqmc_bert_bi", "Bi", "LCQMC: RoBERTa vs BERT"),
    ("lcqmc_macbert_bi", "lcqmc_bert_bi", "Bi", "LCQMC: MacBERT vs BERT"),
    ("lcqmc_roberta_cross", "lcqmc_bert_cross", "Cross", "LCQMC: RoBERTa vs BERT"),
    ("lcqmc_macbert_cross", "lcqmc_bert_cross", "Cross", "LCQMC: MacBERT vs BERT"),
    ("lcqmc_bert_bi", "afqmc_bert_bi", "Bi", "换数据: LCQMC vs AFQMC（Bi）"),
    ("lcqmc_bert_cross", "afqmc_bert_cross", "Cross", "换数据: LCQMC vs AFQMC（Cross）"),
    ("bq_bert_bi", "afqmc_bert_bi", "Bi", "换数据: BQ vs AFQMC（Bi）"),
    ("bq_bert_cross", "afqmc_bert_cross", "Cross", "换数据: BQ vs AFQMC（Cross）"),
]


def main():
    cache = {}
    lines = ["# 配对 bootstrap（AFQMC val 4,316 对，2000 次重采样）", "",
             "> 差值 = A − B；95% CI 跨 0 表示不显著。", "",
             "| 对比 | ΔF1(weighted) | 95% CI | ΔF1(正例) | 95% CI | ΔAUC | 95% CI |",
             "|---|---|---|---|---|---|---|"]
    for tag_a, tag_b, arch, label in PAIRS:
        for tag in (tag_a, tag_b):
            if (tag, arch) not in cache:
                cache[(tag, arch)] = load_scores(tag, arch)
        res = bootstrap(cache[(tag_a, arch)], cache[(tag_b, arch)])
        def cell(k):
            m, lo, hi = res[k]
            sig = "" if (lo <= 0 <= hi) else " *"
            return f"{m:+.4f}{sig}", f"[{lo:+.4f}, {hi:+.4f}]"
        aw, awci = cell("f1w")
        ap, apci = cell("f1pos")
        aa, aaci = cell("auc")
        lines.append(f"| {label} | {aw} | {awci} | {ap} | {apci} | {aa} | {aaci} |")
        print(label, res)
    lines += ["", "> `*` 表示 95% CI 不跨 0（显著）。"]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "significance.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"→ {RESULTS / 'significance.md'}")


if __name__ == "__main__":
    main()
