"""Build disjoint decision tasks from three ModelScope review datasets and Banking77."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from areno.experimental.sage.protocol import SageProtocol
from examples.jev.sage.banking77 import TRANSFERS, load_split

REPOS = {
    "Waimai": "C-MTEB/waimai-classification",
    "JDReview": "C-MTEB/JDReview-classification",
    "OnlineShopping": "C-MTEB/OnlineShopping-classification",
    "Banking77": "MTEB/banking77",
}
DOMAINS = {"Waimai": "外卖", "JDReview": "手机", "OnlineShopping": "网购"}
SEED = 20260920
SPLIT_HASHES = {
    "Waimai": {
        "train": "c715d904e7a68d2a8b97eb5215a06cae56c4c2195676f0daff924e83e8b18b81",
        "test": "5482d4ea1ccd8edd5e748a97f6aaf2a14b03d3303fe0463774905c4b9bd1e171",
    },
    "JDReview": {
        "train": "be2f00a23e7860094424d7d0b9b00f4acbf2ff573b5316565cb299350ed8659e",
        "test": "fa26dfc7594ab14ab2c641c154e2a0ab0f73491849b36d613fa44f61e42966c0",
    },
    "OnlineShopping": {
        "train": "9d52feb78e9f6b139b1e87338d1c323414a9ab0292917a42997ef6abc845690b",
        "test": "f0707dbb7737d52999e6bddfd0b1031ee50c574be00edf148682f64551c59305",
    },
    "Banking77": {
        "train": "482d07d5f8027debcaca8fb3b8fa9da9d81a01318bba746eb36e5bb4fcd785af",
        "test": "9575f636fdeae0c94a0f3f2d926ca8f9a2833b998cf94108936dfd5d72322bf9",
    },
}


def convert(name: str, row: dict) -> dict | None:
    text = row["text"].strip()
    if name == "Banking77":
        label = row["label_text"]
        if label not in TRANSFERS:
            return None
        question = {
            "type": "choice",
            "instructions": "Which banking intent best matches this request?",
            "criteria": {k.replace("_", " "): "" for k in sorted(TRANSFERS)},
        }
        field, value = "intent", label.replace("_", " ")
    else:
        if name == "JDReview":
            text = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", text)
        if row["label"] not in (0, 1):
            raise ValueError("Unknown review label")
        # JDReview class names are POS=0, NEG=1. The other two corpora use 1 for positive.
        positive = row["label"] == (0 if name == "JDReview" else 1)
        question = {
            "type": "choice",
            "instructions": f"这条{DOMAINS[name]}评论整体表达的消费体验如何？",
            "criteria": {"好评": "总体满意、认可或推荐", "差评": "总体不满、投诉或不推荐"},
        }
        field, value = "sentiment", "好评" if positive else "差评"
    if not text:
        return None
    return {"source": name, "request": {"state": text, "questions": {field: question}}, "targets": {field: value}}


def key(row: dict) -> str:
    return "".join(unicodedata.normalize("NFKC", row["request"]["state"]).casefold().split())


def select(records: list[dict], size: int, rng: random.Random) -> tuple[list, list]:
    """Stratify by answer without removing a class from the training pool."""
    buckets = defaultdict(list)
    for item in records:
        buckets[next(iter(item["targets"].values()))].append(item)
    chosen, rest = [], []
    for name in sorted(buckets):
        items = buckets[name]
        rng.shuffle(items)
        n = min(len(items) - 1, max(1, round(size * len(items) / len(records))))
        chosen.extend(items[:n])
        rest.extend(items[n:])
    rng.shuffle(chosen)
    rng.shuffle(rest)
    return chosen, rest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = SageProtocol(args.ckpt, 1536)
    rng = random.Random(SEED)
    seen, stats = set(), Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        # Reserve the entire official test set before processing any training data.
        for split in ("test", "train"):
            for name, repo in REPOS.items():
                root = args.root / repo.split("/")[-1]
                if not list((root / "data").glob(f"{split}-*.parquet")):
                    from modelscope import snapshot_download

                    snapshot_download(repo, repo_type="dataset", allow_patterns=["data/*.parquet"], local_dir=str(root))
                parts = list((root / "data").glob(f"{split}-*.parquet"))
                if len(parts) != 1 or hashlib.sha256(parts[0].read_bytes()).hexdigest() != SPLIT_HASHES[name][split]:
                    raise ValueError(
                        f"Unexpected {name} {split} snapshot. Check the ModelScope revision and label map."
                    )
                records = []
                for row in load_split(root, split):
                    item = convert(name, row)
                    if not item:
                        continue
                    fingerprint = key(item)
                    if fingerprint in seen:
                        stats["duplicates"] += 1
                        continue
                    seen.add(fingerprint)
                    try:
                        tokens = len(protocol.rows(item)[0].tokens)
                    except ValueError as exc:
                        if "prompt length" not in str(exc) and "reserved" not in str(exc):
                            raise
                        stats["excluded"] += 1
                        continue
                    item["length"] = tokens
                    records.append(item)
                selected, rest = select(records, 200 if split == "test" else 128, rng)
                groups = {"test": selected} if split == "test" else {"dev": selected, "train": rest}
                for part, items in groups.items():
                    stats[name + "." + part] = len(items)
                    stats[part + "_tokens"] += sum(r["length"] for r in items)
                    for r in items:
                        file.write(json.dumps({**r, "split": part}, ensure_ascii=False) + "\n")
    print(json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    main()
