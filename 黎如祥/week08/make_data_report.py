# -*- coding: utf-8 -*-
"""
Week08 数据体检：三个匹配数据集的规模 / 正例率 / 句长差异

为什么先做这件事：
  本次要「更换数据集」，从 AFQMC（金融，正例 31%）换到 LCQMC / BQ（通用，正例约 50%）。
  正例率、句长、领域都变了，如果只看一个 F1，分不清「模型变差」还是「数据变难」。

产出：results/fig_data_overview.png + 控制台统计
"""

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "code" / "data"
RESULTS = ROOT / "results"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DATASETS = {
    "AFQMC（金融）": ("afqmc", "train.jsonl", "validation.jsonl"),
    "LCQMC（通用）": ("lcqmc", "train_sample_30k.jsonl", "validation.jsonl"),
    "BQ（通用）": ("bq_corpus", "train_sample_10k.jsonl", "validation.jsonl"),
}


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, (d, train_f, val_f) in DATASETS.items():
        tr = load(DATA / d / train_f)
        va = load(DATA / d / val_f)
        pos = sum(r["label"] for r in tr) / len(tr)
        lens = [len(r["sentence1"]) + len(r["sentence2"]) for r in tr]
        stats[name] = {"train": len(tr), "val": len(va), "pos": pos,
                       "len_mean": float(np.mean(lens)), "lens": lens}

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    names = list(stats)
    colors = ["#1565c0", "#ff9800", "#2e7d32"]

    ax = axes[0]
    vals = [stats[n]["train"] for n in names]
    ax.bar(names, vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=8)
    ax.set_title("训练集规模")
    ax.set_ylabel("句对数量")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    vals = [stats[n]["pos"] for n in names]
    ax.bar(names, vals, color=colors)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.1%}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, 0.7)
    ax.set_title("正例占比（label=1）")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[2]
    for n, c in zip(names, colors):
        ax.hist(stats[n]["lens"], bins=40, alpha=0.5, label=n, color=c, density=True)
    ax.set_title("句对总字符数分布")
    ax.set_xlabel("len(s1) + len(s2)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.suptitle("三个匹配数据集的数据体检", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_data_overview.png", dpi=150)
    plt.close(fig)

    for n, s in stats.items():
        print(f"{n}: train={s['train']:,} val={s['val']:,} pos={s['pos']:.1%} "
              f"len_mean={s['len_mean']:.1f}")
    print(f"→ {RESULTS / 'fig_data_overview.png'}")


if __name__ == "__main__":
    main()
