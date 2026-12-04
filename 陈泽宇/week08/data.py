"""Load unchanged question text and remove duplicate unordered pairs."""
import hashlib
import json
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT.parent / "code" / "data"
SEED = 42
FILES = {
    "train": "lcqmc/train_sample_30k.jsonl",
    "validation": "lcqmc/validation.jsonl",
    "test": "lcqmc/test.jsonl",
    "transfer": "afqmc/validation.jsonl",
}


@dataclass(frozen=True)
class Pair:
    line: int
    left: str
    right: str
    label: int


def json_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def normalize(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def pair_key(row):
    return tuple(sorted((normalize(row.left), normalize(row.right))))


def load_splits(data_dir):
    used = set()
    splits, stats = {}, {}
    for name, relative in FILES.items():
        path = data_dir / relative
        raw = path.read_bytes()
        groups = {}
        for line, record in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
            if not record.strip():
                continue
            row = json.loads(record)
            pair = Pair(line, row["sentence1"], row["sentence2"], int(row["label"]))
            if pair.label not in (0, 1) or not normalize(pair.left) or not normalize(pair.right):
                raise ValueError(f"{path}:{line}: expected a labeled nonempty pair")
            groups.setdefault(pair_key(pair), []).append(pair)
        kept = []
        cross_split = conflicting = identical = 0
        for key, pairs in groups.items():
            if key in used:
                cross_split += len(pairs)
            elif len({p.label for p in pairs}) > 1:
                conflicting += len(pairs)
            else:
                kept.append(pairs[0])
                identical += len(pairs) - 1
        # Block even keys dropped for inconsistent labels from downstream splits.
        used.update(groups)
        splits[name] = kept
        stats[name] = {
            "file": relative, "sha256": hashlib.sha256(raw).hexdigest(),
            "source_rows": sum(map(len, groups.values())), "rows": len(kept),
            "duplicate_rows_removed": identical,
            "conflicting_rows_removed": conflicting,
            "earlier_split_rows_removed": cross_split,
            "labels": dict(Counter(str(p.label) for p in kept)),
        }
    return splits, stats
