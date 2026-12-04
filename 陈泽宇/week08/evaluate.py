"""Evaluate saved models and lexical baselines with one fixed validation protocol."""
import argparse
import csv
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from data import DEFAULT_DATA, ROOT, json_write, load_splits
from metrics import paired_bootstrap, score_metrics, select_threshold
from models import BASE_MODEL, device_for, load_matcher
from train import neural_scores

RANKED_SPLITS = ("validation", "test", "transfer")


def tfidf_scores(vectorizer, rows):
    a = vectorizer.transform([r.left for r in rows])
    b = vectorizer.transform([r.right for r in rows])
    return np.asarray(a.multiply(b).sum(axis=1)).ravel()


def confusion_cases(rows, score_map, thresholds):
    truth = np.asarray([r.label for r in rows])
    bi = np.asarray(score_map["bi"])
    cross = np.asarray(score_map["cross"])
    right_bi = (bi >= thresholds["bi"]) == truth
    right_cross = (cross >= thresholds["cross"]) == truth
    cases = []
    for kind, match in (("bi_only_correct", right_bi & ~right_cross),
                        ("cross_only_correct", right_cross & ~right_bi),
                        ("both_wrong", ~right_bi & ~right_cross)):
        for label in (0, 1):
            # Choose the first two cases in source order so this report can be regenerated.
            for idx in np.flatnonzero(match & (truth == label))[:2]:
                row = rows[idx]
                cases.append({"case":kind, "source_line":row.line, "sentence1":row.left,
                              "sentence2":row.right, "label":row.label, "bi":float(bi[idx]),
                              "cross":float(cross[idx])})
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--artifacts", type=Path, default=ROOT)
    parser.add_argument("--base", default=BASE_MODEL)
    parser.add_argument("--device", choices=["auto","cuda","cpu"], default="auto")
    args = parser.parse_args()
    device = device_for(args.device)
    data, stats = load_splits(args.data_dir)
    results = args.artifacts / "results"
    from json import loads
    recorded = loads((results / "splits.json").read_text(encoding="utf-8"))
    if stats != recorded:
        raise ValueError("Dataset files differ from the files used for training")
    targets = {name: [row.label for row in rows] for name, rows in data.items()}
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2,
                                  sublinear_tf=True, max_features=80000, dtype=np.float32)
    with threadpool_limits(limits=4):
        vectorizer.fit([text for row in data["train"] for text in (row.left, row.right)])
    joblib.dump(vectorizer, args.artifacts / "checkpoints" / "tfidf.joblib", compress=3)
    majority = int(np.mean(targets["train"]) >= 0.5)
    all_scores = {s: {"majority": [majority] * len(data[s])} for s in RANKED_SPLITS}
    timings = {}
    for s in RANKED_SPLITS:
        started = time.perf_counter()
        all_scores[s]["tfidf"] = tfidf_scores(vectorizer, data[s])
        timings.setdefault("tfidf", {})[s] = time.perf_counter() - started
    thresholds = {"majority":0.5,
                  "tfidf":select_threshold(targets["validation"], all_scores["validation"]["tfidf"])}
    best_epochs = {}
    for kind in ("bi", "cross"):
        model, tokenizer, saved = load_matcher(args.artifacts / "checkpoints" / f"{kind}.pt",
                                              args.base, device)
        best_epochs[kind] = saved["epoch"]
        thresholds[kind] = saved["threshold"]
        neural_scores(model, tokenizer, data["validation"][:96], device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        for s in RANKED_SPLITS:
            started = time.perf_counter()
            all_scores[s][kind] = neural_scores(model, tokenizer, data[s], device)
            timings.setdefault(kind, {})[s] = time.perf_counter() - started
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    summary = {"thresholds":thresholds, "best_epochs":best_epochs, "metrics":{}, "paired":{}}
    for split in RANKED_SPLITS:
        y = targets[split]
        smap = all_scores[split]
        summary["metrics"][split] = {}
        for kind, scores in smap.items():
            record = score_metrics(y, scores, thresholds[kind])
            if kind != "majority":
                record["ms_per_pair"] = timings[kind][split] * 1000 / len(y)
            summary["metrics"][split][kind] = record
            print(split, kind, f"Acc={record['accuracy']:.4f} F1+={record['positive_f1']:.4f}", flush=True)
        with (results / f"{split}_scores.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["source_line", "label", *smap])
            writer.writerows(zip([r.line for r in data[split]], y, *smap.values(), strict=True))
        if split != "validation":
            summary["paired"][split] = paired_bootstrap(y, smap["bi"], thresholds["bi"],
                                                         smap["cross"], thresholds["cross"])
            json_write(results / f"{split}_examples.json", confusion_cases(data[split], smap, thresholds))
    json_write(results / "comparison.json", summary)


if __name__ == "__main__":
    main()
