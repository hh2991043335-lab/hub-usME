"""Apply a calibrated text-matching checkpoint to a pair of questions."""
import argparse
import json
from pathlib import Path

import torch

from data import ROOT
from models import BASE_MODEL, device_for, load_matcher, precision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", required=True)
    parser.add_argument("--right", required=True)
    parser.add_argument("--method", choices=["bi", "cross"], default="bi")
    parser.add_argument("--artifacts", type=Path, default=ROOT)
    parser.add_argument("--base", default=BASE_MODEL)
    parser.add_argument("--device", choices=["auto","cuda","cpu"], default="auto")
    args = parser.parse_args()
    if not args.left.strip() or not args.right.strip():
        parser.error("Both questions must be nonempty")
    device = device_for(args.device)
    model, tokenizer, checkpoint = load_matcher(args.artifacts / "checkpoints" / f"{args.method}.pt",
                                               args.base, device)
    with torch.inference_mode(), precision(device):
        score = model.scores(tokenizer, [args.left], [args.right], device).item()
    threshold = checkpoint["threshold"]
    print(json.dumps({"method":args.method, "left":args.left, "right":args.right,
                      "score":score, "threshold":threshold, "matched":score>=threshold},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
