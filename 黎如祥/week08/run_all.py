# -*- coding: utf-8 -*-
"""
Week08 一键复现：AFQMC / LCQMC→AFQMC / BQ→AFQMC × BiEncoder/CrossEncoder × 3 基模

    python run_all.py                 # 全跑（已有 eval 结果的跳过）
    python run_all.py --only lcqmc    # 只跑 LCQMC→AFQMC
    python run_all.py --force         # 全部重跑

注意：课程 8GB 卡同时跑两个 BERT 会 OOM；本脚本串行执行。
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
PY = sys.executable
DATA = CODE / "data"
LOGS = CODE / "outputs" / "logs"
CKPT = CODE / "outputs" / "checkpoints"
MODELS = {
    "bert": Path(r"D:\Env\models\bert-base-chinese"),
    "roberta": Path(r"D:\Env\models\chinese-roberta-wwm-ext"),
    "macbert": Path(r"D:\Env\models\chinese-macbert-base"),
}

# (tag, data_dir, model_key, arch)
RUNS = [
    ("afqmc_bert_bi", "afqmc", "bert", "Bi"),
    ("afqmc_bert_cross", "afqmc", "bert", "Cross"),
    ("lcqmc_bert_bi", "lcqmc2afqmc", "bert", "Bi"),
    ("lcqmc_roberta_bi", "lcqmc2afqmc", "roberta", "Bi"),
    ("lcqmc_macbert_bi", "lcqmc2afqmc", "macbert", "Bi"),
    ("lcqmc_bert_cross", "lcqmc2afqmc", "bert", "Cross"),
    ("lcqmc_roberta_cross", "lcqmc2afqmc", "roberta", "Cross"),
    ("lcqmc_macbert_cross", "lcqmc2afqmc", "macbert", "Cross"),
    ("bq_bert_bi", "bq2afqmc", "bert", "Bi"),
    ("bq_bert_cross", "bq2afqmc", "bert", "Cross"),
]


def ensure_data():
    """构造跨域训练目录：train 用源域，validation/test 用 AFQMC。"""
    for src_name, train_file, out_name in [
        ("lcqmc", "train_sample_30k.jsonl", "lcqmc2afqmc"),
        ("bq_corpus", "train_sample_10k.jsonl", "bq2afqmc"),
    ]:
        out = DATA / out_name
        out.mkdir(parents=True, exist_ok=True)
        pairs = [
            (DATA / src_name / train_file, out / "train.jsonl"),
            (DATA / "afqmc" / "validation.jsonl", out / "validation.jsonl"),
            (DATA / "afqmc" / "test.jsonl", out / "test.jsonl"),
        ]
        for src, dst in pairs:
            if not dst.exists():
                shutil.copyfile(src, dst)
                print(f"[data] {src.name} -> {dst}")


def run(cmd, log_name, skip_if, force=False):
    if skip_if.exists() and not force:
        print(f"[skip] {skip_if.name}")
        return True
    LOGS.mkdir(parents=True, exist_ok=True)
    print(f"\n[{time.strftime('%H:%M:%S')}] $ {' '.join(str(c) for c in cmd)}")
    t0 = time.time()
    with open(LOGS / log_name, "w", encoding="utf-8") as f:
        p = subprocess.run([str(c) for c in cmd], cwd=CODE, stdout=f, stderr=subprocess.STDOUT)
    print(f"[{time.strftime('%H:%M:%S')}] exit={p.returncode} {time.time()-t0:.0f}s")
    return p.returncode == 0


def run_one(tag, data_name, model_key, arch, force):
    bert = MODELS[model_key]
    if arch == "Bi":
        prefix = "biencoder_cosine"
        ckpt = CKPT / f"{prefix}_{tag}_best.pt"
        eval_json = LOGS / f"{prefix}_{tag}_eval.json"
        if not ckpt.exists() or force:
            run([PY, "biencoder/train.py", "--data_dir", f"data/{data_name}",
                 "--bert_path", bert, "--loss", "cosine", "--epochs", 3,
                 "--num_hidden_layers", 4, "--batch_size", 32, "--max_length", 64,
                 "--seed", 42, "--tag", tag],
                f"run_{tag}.log", ckpt, force)
        run([PY, "biencoder/evaluate.py", "--ckpt", ckpt,
             "--data_dir", f"data/{data_name}", "--bert_path", bert, "--tag", tag],
            f"eval_{tag}.log", eval_json, force)
    else:
        prefix = "crossencoder"
        ckpt = CKPT / f"{prefix}_{tag}_best.pt"
        eval_json = LOGS / f"{prefix}_{tag}_eval.json"
        if not ckpt.exists() or force:
            run([PY, "crossencoder/train.py", "--data_dir", f"data/{data_name}",
                 "--bert_path", bert, "--epochs", 3, "--num_hidden_layers", 4,
                 "--batch_size", 32, "--max_length", 128, "--seed", 42, "--tag", tag],
                f"run_{tag}.log", ckpt, force)
        run([PY, "crossencoder/evaluate.py", "--ckpt", ckpt,
             "--data_dir", f"data/{data_name}", "--bert_path", bert, "--tag", tag],
            f"eval_{tag}.log", eval_json, force)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["afqmc", "lcqmc", "bq"], default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    ensure_data()
    for tag, data_name, model_key, arch in RUNS:
        if args.only and not tag.startswith(args.only):
            continue
        run_one(tag, data_name, model_key, arch, args.force)

    subprocess.run([PY, "make_summary.py"], cwd=ROOT, check=False)
    print("\n完成：results/summary.md + fig_*.png")


if __name__ == "__main__":
    main()
