"""统计 train/validate 数据集的正负样本分布与句对长度分位数，用于确定 seq_len。

用法:
    python analyze_dataset.py
    python analyze_dataset.py --files train_sample_10k.jsonl validation.jsonl
"""

import argparse
import json
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).parent / "bq_corpus"


def percentile(sorted_vals, p):
    if not sorted_vals:
        return 0
    idx = int(round((p / 100) * (len(sorted_vals) - 1)))
    return sorted_vals[idx]


def analyze(path):
    pos = neg = 0
    lengths = []  # sentence1 + sentence2 的字符总长度
    len1 = []
    len2 = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            label = int(obj["label"])
            if label == 1:
                pos += 1
            else:
                neg += 1
            s1, s2 = obj["sentence1"], obj["sentence2"]
            len1.append(len(s1))
            len2.append(len(s2))
            lengths.append(len(s1) + len(s2))

    n = pos + neg
    lengths.sort()
    len1.sort()
    len2.sort()

    print("=" * 60)
    print(f"文件: {path.name}")
    print("=" * 60)
    print(f"样本总数      : {n}")
    print(f"正例 (label=1): {pos}")
    print(f"负例 (label=0): {neg}")
    print(f"正例占比      : {pos / n:.2%}" if n else "正例占比      : N/A")

    print("\n句对总长度 (len(sentence1)+len(sentence2)):")
    for p in (50, 90, 95, 99):
        print(f"  p{p:<3}: {percentile(lengths, p)}")
    print(f"  max : {lengths[-1] if lengths else 0}")
    print(f"  mean: {np.mean(lengths):.1f}" if lengths else "  mean: N/A")

    print("\n单句长度分位数:")
    for name, arr in (("sentence1", len1), ("sentence2", len2)):
        p50, p95 = percentile(arr, 50), percentile(arr, 95)
        print(f"  {name}: p50={p50}, p95={p95}, max={arr[-1] if arr else 0}")

    # 在句对总长基础上加上 [CLS] 与 [SEP] 等特殊 token 的粗略估算
    p95 = percentile(lengths, 95)
    print(f"\n建议 seq_len (覆盖 p95 + 3 个特殊 token): {p95 + 3}")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--files",
        nargs="+",
        default=["train_sample_10k.jsonl", "validation.jsonl"],
        help="相对 data/bq_corpus 的文件名",
    )
    args = parser.parse_args()
    for name in args.files:
        analyze(DATA_DIR / name)


if __name__ == "__main__":
    main()
