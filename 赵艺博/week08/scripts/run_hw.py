"""第八周作业：换 LCQMC 数据集，训练 BiEncoder / CrossEncoder，可选换基模。"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

CODE = Path(r"d:\BaiduNetdiskDownload\Agent开发学习资料\第八周 匹配任务\week8-文本匹配\week8-文本匹配\code")
PRETRAIN = Path(r"d:\BaiduNetdiskDownload\Agent开发学习资料\pretrain_models")
HW = Path(__file__).resolve().parents[1]
OUT = HW / "outputs"
PY = sys.executable

BERT = PRETRAIN / "bert-base-chinese"
ROBERTA = PRETRAIN / "chinese-roberta-wwm-ext"
LCQMC = CODE / "data" / "lcqmc"
AFQMC = CODE / "data" / "afqmc"

COMMON = [
    "--device", "xpu",
    "--epochs", "3",
    "--num_hidden_layers", "4",
    "--batch_size", "32",
    "--seed", "42",
    "--log_every", "50",
]


def run(args: list[str], log_name: str) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / log_name
    print(">>>", " ".join(args), flush=True)
    print(f"    log -> {log_path}", flush=True)
    with open(log_path, "w", encoding="utf-8") as f:
        p = subprocess.run(
            [PY, *args],
            cwd=str(CODE),
            stdout=f,
            stderr=subprocess.STDOUT,
            text=True,
        )
    print(f"    exit={p.returncode}", flush=True)
    return p.returncode


def copy_log(src_name: str, dst_name: str) -> None:
    src = CODE / "outputs" / "logs" / src_name
    if src.exists():
        shutil.copy2(src, OUT / dst_name)


def main() -> None:
    assert (LCQMC / "train.jsonl").exists(), "缺少 data/lcqmc/train.jsonl（应由 train_sample_30k 硬链接）"
    assert BERT.is_dir() and ROBERTA.is_dir()

    # 1) BiEncoder cosine @ LCQMC + bert-base
    run(
        [
            "biencoder/train.py",
            "--loss", "cosine",
            "--data_dir", str(LCQMC),
            "--bert_path", str(BERT),
            "--tag", "lcqmc_bert",
            *COMMON,
        ],
        "01_bi_cosine_lcqmc_bert_train.log",
    )
    run(
        [
            "biencoder/evaluate.py",
            "--ckpt", "outputs/checkpoints/biencoder_cosine_lcqmc_bert_best.pt",
            "--data_dir", str(LCQMC),
            "--bert_path", str(BERT),
            "--device", "xpu",
            "--tag", "lcqmc_bert_indomain",
        ],
        "02_bi_cosine_lcqmc_bert_eval_lcqmc.log",
    )
    run(
        [
            "biencoder/evaluate.py",
            "--ckpt", "outputs/checkpoints/biencoder_cosine_lcqmc_bert_best.pt",
            "--data_dir", str(AFQMC),
            "--bert_path", str(BERT),
            "--device", "xpu",
            "--tag", "lcqmc_bert_to_afqmc",
        ],
        "03_bi_cosine_lcqmc_bert_eval_afqmc.log",
    )

    # 2) CrossEncoder @ LCQMC + bert-base
    run(
        [
            "crossencoder/train.py",
            "--data_dir", str(LCQMC),
            "--bert_path", str(BERT),
            "--tag", "lcqmc_bert",
            *COMMON,
        ],
        "04_cross_lcqmc_bert_train.log",
    )
    run(
        [
            "crossencoder/evaluate.py",
            "--ckpt", "outputs/checkpoints/crossencoder_lcqmc_bert_best.pt",
            "--data_dir", str(LCQMC),
            "--bert_path", str(BERT),
            "--device", "xpu",
            "--tag", "lcqmc_bert_indomain",
        ],
        "05_cross_lcqmc_bert_eval_lcqmc.log",
    )
    run(
        [
            "crossencoder/evaluate.py",
            "--ckpt", "outputs/checkpoints/crossencoder_lcqmc_bert_best.pt",
            "--data_dir", str(AFQMC),
            "--bert_path", str(BERT),
            "--device", "xpu",
            "--tag", "lcqmc_bert_to_afqmc",
        ],
        "06_cross_lcqmc_bert_eval_afqmc.log",
    )

    # 3) 不同基模：BiEncoder cosine @ LCQMC + RoBERTa
    run(
        [
            "biencoder/train.py",
            "--loss", "cosine",
            "--data_dir", str(LCQMC),
            "--bert_path", str(ROBERTA),
            "--tag", "lcqmc_roberta",
            *COMMON,
        ],
        "07_bi_cosine_lcqmc_roberta_train.log",
    )
    run(
        [
            "biencoder/evaluate.py",
            "--ckpt", "outputs/checkpoints/biencoder_cosine_lcqmc_roberta_best.pt",
            "--data_dir", str(LCQMC),
            "--bert_path", str(ROBERTA),
            "--device", "xpu",
            "--tag", "lcqmc_roberta_indomain",
        ],
        "08_bi_cosine_lcqmc_roberta_eval_lcqmc.log",
    )

    # 汇总课包 logs 里的 eval json
    for name in [
        "biencoder_cosine_lcqmc_bert_indomain_eval.json",
        "biencoder_cosine_lcqmc_bert_to_afqmc_eval.json",
        "crossencoder_lcqmc_bert_indomain_eval.json",
        "crossencoder_lcqmc_bert_to_afqmc_eval.json",
        "biencoder_cosine_lcqmc_roberta_indomain_eval.json",
        "biencoder_cosine_lcqmc_bert_train.json",
        "crossencoder_lcqmc_bert_train.json",
        "biencoder_cosine_lcqmc_roberta_train.json",
    ]:
        copy_log(name, name)

    # EvalLogger 命名可能是 biencoder_cosine_TAG_eval.json — 核对实际文件名
    logs = CODE / "outputs" / "logs"
    summary = {"evals": {}}
    for p in sorted(logs.glob("*lcqmc*_eval.json")):
        shutil.copy2(p, OUT / p.name)
        try:
            summary["evals"][p.name] = json.loads(p.read_text(encoding="utf-8")).get("metrics")
        except Exception as e:
            summary["evals"][p.name] = {"error": str(e)}
    (OUT / "results_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("DONE", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
