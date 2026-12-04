# -*- coding: utf-8 -*-
"""
Bad case 抽取：跨域模型（LCQMC 训练）在 AFQMC val 上的 FP/FN 样例

用法：
  python code/eval/badcases.py --tag lcqmc_bert_bi --arch Bi
  python code/eval/badcases.py --tag lcqmc_bert_cross --arch Cross
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE))
from common.data import CrossEncoderDataset, PairDataset, load_jsonl  # noqa: E402
from common.metrics import eval_biencoder, eval_crossencoder  # noqa: E402
from common.model import build_biencoder, build_crossencoder  # noqa: E402
from transformers import BertTokenizer  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VAL = CODE / "data" / "afqmc" / "validation.jsonl"
CKPT = CODE / "outputs" / "checkpoints"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arch", choices=["Bi", "Cross"], required=True)
    args = ap.parse_args()

    prefix = "biencoder_cosine" if args.arch == "Bi" else "crossencoder"
    ckpt = torch.load(CKPT / f"{prefix}_{args.tag}_best.pt", map_location=DEVICE,
                      weights_only=False)
    targs = ckpt["args"]
    tok = BertTokenizer.from_pretrained(targs["bert_path"])

    if args.arch == "Bi":
        model = build_biencoder(targs["bert_path"], pool=targs.get("pool", "mean"),
                                num_hidden_layers=targs.get("num_hidden_layers")).to(DEVICE)
        model.load_state_dict(ckpt["state_dict"])
        ds = PairDataset(VAL, tok, targs.get("max_length", 64))
        m = eval_biencoder(model, DataLoader(ds, batch_size=64, shuffle=False), DEVICE,
                           find_threshold=True)
        scores = np.array(m["similarities"])
        threshold = float(m["threshold"])
        pred = (scores >= threshold).astype(int)
        desc = f"cosine ≥ {threshold:.3f}"
    else:
        model = build_crossencoder(targs["bert_path"],
                                   num_hidden_layers=targs.get("num_hidden_layers")).to(DEVICE)
        model.load_state_dict(ckpt["state_dict"])
        ds = CrossEncoderDataset(VAL, tok, targs.get("max_length", 128))
        m = eval_crossencoder(model, DataLoader(ds, batch_size=64, shuffle=False), DEVICE)
        logits = np.array(m["logits"])
        mx = logits.max(1, keepdims=True)
        prob = (np.exp(logits[:, 1:2] - mx) /
                np.exp(logits - mx).sum(1, keepdims=True))[:, 0]
        scores = prob
        pred = (prob >= 0.5).astype(int)
        desc = "P(相似) ≥ 0.5"

    rows = load_jsonl(VAL)
    labels = np.array([r["label"] for r in rows])
    fp = np.where((pred == 1) & (labels == 0))[0]
    fn = np.where((pred == 0) & (labels == 1))[0]
    fp = fp[np.argsort(-scores[fp])][:6]
    fn = fn[np.argsort(scores[fn])][:6]

    lines = [f"# Bad cases：{args.tag}（{args.arch}，AFQMC val）", "",
             f"决策规则：{desc}。FP {len(fp)} 条、FN {len(fn)} 条抽样。", "",
             "## 假阳性（判相似，实为不相似）", ""]
    for i in fp:
        lines += [f"- score={scores[i]:.3f}", f"  - A：{rows[i]['sentence1']}",
                  f"  - B：{rows[i]['sentence2']}"]
    lines += ["", "## 假阴性（判不相似，实为相似）", ""]
    for i in fn:
        lines += [f"- score={scores[i]:.3f}", f"  - A：{rows[i]['sentence1']}",
                  f"  - B：{rows[i]['sentence2']}"]
    out = ROOT / "results" / f"badcases_{args.tag}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
