# -*- coding: utf-8 -*-
"""
Week08 汇总：更换数据集（AFQMC / LCQMC / BQ）× BiEncoder/CrossEncoder × 3 个基模

口径：
  - 训练/评测都在 AFQMC validation（4,316 对）上，正例 31%；
  - 训练集换成 LCQMC（30k，通用域，正例 58%）或 BQ（10k，通用域，正例 50%）；
  - BiEncoder 阈值在 AFQMC val 上搜（课程口径，转导式）；CrossEncoder 用 argmax；
  - 报 Acc / F1(weighted) / F1(正例) / AUC，并单独给 epoch 曲线。

产出：results/summary.md + 4 张图
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "code" / "outputs" / "logs"
RESULTS = ROOT / "results"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# (tag, 训练集, 基模, 架构)
RUNS = [
    ("afqmc_bert_bi", "AFQMC", "BERT", "Bi"),
    ("afqmc_bert_cross", "AFQMC", "BERT", "Cross"),
    ("lcqmc_bert_bi", "LCQMC", "BERT", "Bi"),
    ("lcqmc_roberta_bi", "LCQMC", "RoBERTa", "Bi"),
    ("lcqmc_macbert_bi", "LCQMC", "MacBERT", "Bi"),
    ("lcqmc_bert_cross", "LCQMC", "BERT", "Cross"),
    ("lcqmc_roberta_cross", "LCQMC", "RoBERTa", "Cross"),
    ("lcqmc_macbert_cross", "LCQMC", "MacBERT", "Cross"),
    ("bq_bert_bi", "BQ", "BERT", "Bi"),
    ("bq_bert_cross", "BQ", "BERT", "Cross"),
]

BASELINES = [
    ("BM25", "bm25_eval.json"),
    ("TF-IDF + SVM", "tfidf_svm_eval.json"),
    ("编辑距离", "edit_distance_eval.json"),
]


def load(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def run_files(tag, arch):
    prefix = "biencoder_cosine" if arch == "Bi" else "crossencoder"
    return LOGS / f"{prefix}_{tag}_eval.json", LOGS / f"{prefix}_{tag}_train.json"


def fmt(v, nd=4):
    return "-" if v is None else f"{v:.{nd}f}"


def collect():
    rows = []
    for tag, train, model, arch in RUNS:
        ev_path, tr_path = run_files(tag, arch)
        ev, tr = load(ev_path), load(tr_path)
        if not ev:
            continue
        m = ev.get("metrics", {})
        rows.append({
            "tag": tag, "训练集": train, "基模": model, "架构": arch,
            "Acc": m.get("accuracy"), "F1w": m.get("f1_weighted", m.get("f1")),
            "F1pos": m.get("f1_pos"), "AUC": m.get("auc"),
            "阈值": m.get("threshold"),
            "训练s": (tr or {}).get("train_elapsed_s"),
            "best_epoch": (tr or {}).get("best_epoch"),
            "_ev": ev, "_tr": tr,
        })
    return rows


def table(rows, cols):
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "-")) for c in cols) + " |")
    return "\n".join(lines)


def bar_domain(rows, path):
    """BERT 的域迁移对比：AFQMC / LCQMC→AFQMC / BQ→AFQMC，Bi 与 Cross 分面。"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, arch in zip(axes, ["Bi", "Cross"]):
        sub = {r["训练集"]: r for r in rows if r["架构"] == arch and r["基模"] == "BERT"}
        names = [n for n in ["AFQMC", "LCQMC", "BQ"] if n in sub]
        x = np.arange(len(names))
        f1w = [sub[n]["F1w"] for n in names]
        f1p = [sub[n]["F1pos"] for n in names]
        auc = [sub[n]["AUC"] for n in names]
        w = 0.26
        ax.bar(x - w, f1w, w, label="F1(weighted)", color="#1565c0")
        ax.bar(x, f1p, w, label="F1(正例)", color="#ff9800")
        ax.bar(x + w, auc, w, label="AUC", color="#2e7d32")
        for i in range(len(names)):
            ax.text(i - w, f1w[i] + 0.01, f"{f1w[i]:.3f}", ha="center", fontsize=7)
            ax.text(i, f1p[i] + 0.01, f"{f1p[i]:.3f}", ha="center", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([f"训练集\n{n}" for n in names])
        ax.set_ylim(0, 1.0)
        ax.set_title(f"{arch}Encoder（BERT，4 层）")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("换数据集：从金融域 AFQMC 换到通用域 LCQMC / BQ（评测均在 AFQMC val）")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def bar_models(rows, path):
    """LCQMC 训练下，三个基模 × 两种架构。"""
    sub = [r for r in rows if r["训练集"] == "LCQMC"]
    labels = [f"{r['基模']}-{r['架构']}" for r in sub]
    f1w = [r["F1w"] for r in sub]
    f1p = [r["F1pos"] for r in sub]
    x = np.arange(len(sub))
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.bar(x - 0.2, f1w, 0.4, label="F1(weighted)", color="#1565c0")
    ax.bar(x + 0.2, f1p, 0.4, label="F1(正例)", color="#ff9800")
    for i in range(len(sub)):
        ax.text(i - 0.2, f1w[i] + 0.01, f"{f1w[i]:.3f}", ha="center", fontsize=7)
        ax.text(i + 0.2, f1p[i] + 0.01, f"{f1p[i]:.3f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_title("换基模：LCQMC 训练，AFQMC 评测（F1w / F1 正例）")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def epoch_curves(rows, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for tag, color, ls in [("afqmc_bert_bi", "#1565c0", "-"),
                           ("lcqmc_bert_bi", "#ff9800", "-"),
                           ("lcqmc_bert_cross", "#ff9800", "--"),
                           ("bq_bert_bi", "#2e7d32", "-")]:
        r = next((x for x in rows if x["tag"] == tag), None)
        if not r or not r["_tr"]:
            continue
        ep = r["_tr"].get("epochs", [])
        xs = [e["epoch"] for e in ep]
        ys = [e["val_f1_weighted"] for e in ep]
        ax.plot(xs, ys, marker="o", color=color, linestyle=ls,
                label=f"{r['训练集']} {r['架构']}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("AFQMC val F1(weighted)")
    ax.set_title("验证集 F1 随 epoch 变化")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = collect()
    if not rows:
        print("没有找到评测结果，先跑训练")
        return

    # 基线
    base_rows = []
    for name, f in BASELINES:
        d = load(LOGS / f)
        if not d:
            continue
        m = d["metrics"]
        base_rows.append({"方法": name, "Acc": m.get("accuracy"),
                          "F1w": m.get("f1_weighted", m.get("f1")),
                          "F1pos": m.get("f1_pos"), "AUC": None,
                          "训练s": d.get("runtime_s", 0)})

    main_rows = []
    for r in rows:
        main_rows.append({
            "方法": f"{r['训练集']}→AFQMC / {r['基模']}-{r['架构']}",
            "Acc": fmt(r["Acc"]), "F1w": fmt(r["F1w"]), "F1pos": fmt(r["F1pos"]),
            "AUC": fmt(r["AUC"]), "训练s": r["训练s"], "阈值": fmt(r["阈值"], 2),
        })
    for b in base_rows:
        main_rows.append({
            "方法": f"基线 / {b['方法']}", "Acc": fmt(b["Acc"]),
            "F1w": fmt(b["F1w"]), "F1pos": fmt(b["F1pos"]), "AUC": "-",
            "训练s": round(b["训练s"], 1), "阈值": "-",
        })

    sections = ["# Week08 文本匹配：换数据集 × 换基模 × Bi/Cross 对比", "",
                "> 数据：AFQMC（金融，train 34,334 / val 4,316，正例 31%）；"
                "换数据集：LCQMC 30k（通用，正例 58%）、BQ 10k（通用，正例 50%）。",
                "> 评测：全部在 **AFQMC validation（4,316 对）** 上；BiEncoder 阈值在 AFQMC val 搜，"
                "CrossEncoder 用 argmax。", ""]

    sections += ["## 1. 主表", "", table(main_rows, ["方法", "Acc", "F1w", "F1pos", "AUC", "训练s", "阈值"]), ""]

    # 域迁移
    sections += ["## 2. 换数据集：域迁移损失（BERT）", ""]
    transfer = []
    for arch in ["Bi", "Cross"]:
        sub = {r["训练集"]: r for r in rows if r["架构"] == arch and r["基模"] == "BERT"}
        if "AFQMC" in sub:
            base = sub["AFQMC"]
            for ds in ["AFQMC", "LCQMC", "BQ"]:
                if ds not in sub:
                    continue
                r = sub[ds]
                transfer.append({
                    "架构": arch, "训练集": ds,
                    "F1w": fmt(r["F1w"]), "ΔF1w": "—" if ds == "AFQMC" else f"{r['F1w'] - base['F1w']:+.4f}",
                    "F1pos": fmt(r["F1pos"]),
                    "ΔF1pos": "—" if ds == "AFQMC" else f"{r['F1pos'] - base['F1pos']:+.4f}",
                    "AUC": fmt(r["AUC"]),
                    "ΔAUC": "—" if ds == "AFQMC" else f"{r['AUC'] - base['AUC']:+.4f}",
                })
    sections += [table(transfer, ["架构", "训练集", "F1w", "ΔF1w", "F1pos", "ΔF1pos", "AUC", "ΔAUC"]), ""]

    # 域内 vs 跨域（BiEncoder：源域 val 上重搜阈值，代表域内上界）
    source_specs = [
        ("LCQMC", "lcqmc_bert_bi", "biencoder_cosine_lcqmc_bert_bi_src_eval.json", "BERT"),
        ("LCQMC", "lcqmc_macbert_bi", "biencoder_cosine_lcqmc_macbert_bi_src_eval.json", "MacBERT"),
        ("BQ", "bq_bert_bi", "biencoder_cosine_bq_bert_bi_src_eval.json", "BERT"),
    ]
    src_rows = []
    for ds, tag, fname, model in source_specs:
        s, t = load(LOGS / fname), next((r for r in rows if r["tag"] == tag), None)
        if not s or not t:
            continue
        sm = s["metrics"]
        src_rows.append({
            "训练集": ds, "基模": model,
            "域内 F1w": fmt(sm.get("f1_weighted")), "跨域 F1w": fmt(t["F1w"]),
            "ΔF1w": f"{t['F1w'] - sm['f1_weighted']:+.4f}",
            "域内 F1pos": fmt(sm.get("f1_pos")), "跨域 F1pos": fmt(t["F1pos"]),
            "域内 AUC": fmt(sm.get("auc")), "跨域 AUC": fmt(t["AUC"]),
        })
    if src_rows:
        sections += ["## 2.1 域内 vs 跨域（BiEncoder，源域 val 上重搜阈值）", "",
                     table(src_rows, ["训练集", "基模", "域内 F1w", "跨域 F1w", "ΔF1w",
                                      "域内 F1pos", "跨域 F1pos", "域内 AUC", "跨域 AUC"]), ""]

    # 换基模
    sections += ["## 3. 换基模（LCQMC 训练，AFQMC 评测）", ""]
    model_rows = []
    for arch in ["Bi", "Cross"]:
        sub = [r for r in rows if r["训练集"] == "LCQMC" and r["架构"] == arch]
        base = next((r for r in sub if r["基模"] == "BERT"), None)
        for r in sub:
            model_rows.append({
                "架构": arch, "基模": r["基模"],
                "F1w": fmt(r["F1w"]),
                "ΔF1w": "—" if r["基模"] == "BERT" else f"{r['F1w'] - base['F1w']:+.4f}",
                "F1pos": fmt(r["F1pos"]),
                "ΔF1pos": "—" if r["基模"] == "BERT" else f"{r['F1pos'] - base['F1pos']:+.4f}",
                "AUC": fmt(r["AUC"]),
                "训练s": r["训练s"],
            })
    sections += [table(model_rows, ["架构", "基模", "F1w", "ΔF1w", "F1pos", "ΔF1pos", "AUC", "训练s"]), ""]

    # 图
    bar_domain(rows, RESULTS / "fig_domain_transfer.png")
    bar_models(rows, RESULTS / "fig_model_compare.png")
    epoch_curves(rows, RESULTS / "fig_epoch_curves.png")

    sections += ["## 4. 图表", "",
                 "![域迁移](fig_domain_transfer.png)", "",
                 "![基模对比](fig_model_compare.png)", "",
                 "![epoch 曲线](fig_epoch_curves.png)", ""]

    (RESULTS / "summary.md").write_text("\n".join(sections) + "\n", encoding="utf-8")
    print("\n".join(sections))
    print(f"→ {RESULTS / 'summary.md'}")


if __name__ == "__main__":
    main()
