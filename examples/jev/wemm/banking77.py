"""Prepare disjoint JEV intent-routing splits from ModelScope MTEB/banking77."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

DATASET = "MTEB/banking77"
REVISION = "588ccd73a99e31574c36e10a038b2982e91edbb0"
TRANSFERS = (
    "beneficiary_not_allowed",
    "cancel_transfer",
    "declined_transfer",
    "failed_transfer",
    "pending_transfer",
    "transfer_fee_charged",
    "transfer_not_received_by_recipient",
    "transfer_timing",
)


def load_split(root: Path, split: str):
    from modelscope.msdatasets import MsDataset

    files = sorted(str(p.resolve()) for p in (root / "data").glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"missing {split} parquet files in {root}")
    return MsDataset.load("parquet", data_files={split: files}, split=split)


def split_rows(train, test, *, seed: int, transfers: bool) -> dict[str, list]:
    def key(row):
        return " ".join(row["text"].casefold().split())

    def included(row):
        return not transfers or row["label_text"] in TRANSFERS

    seen = {key(row) for row in test}
    classes = defaultdict(list)
    for row in train:
        if included(row) and key(row) not in seen:
            seen.add(key(row))
            classes[row["label_text"]].append(row)
    rng = random.Random(seed)
    result = {"train": [], "dev": [], "test": [r for r in test if included(r)]}
    for label in sorted(classes):
        group = classes[label]
        rng.shuffle(group)
        n = max(1, round(0.1 * len(group)))
        result["dev"].extend(group[:n])
        result["train"].extend(group[n:])
    for rows in result.values():
        if not rows or {r["label_text"] for r in rows} != set(classes):
            raise ValueError("each split must cover every training intent")
        rng.shuffle(rows)
    return result


def records(splits: dict[str, list]):
    names = {row["label_text"] for row in splits["train"]}
    criteria = {label.replace("_", " "): "" for label in sorted(names)}
    if len(criteria) != len(names):
        raise ValueError("intent display names must be unique")
    question = {
        "type": "choice",
        "instructions": "Which banking intent best matches this request?",
        "criteria": criteria,
    }
    for split, rows in splits.items():
        for i, row in enumerate(rows):
            answer = row["label_text"].replace("_", " ")
            yield {
                "id": f"banking77-{split}-{i}",
                "split": split,
                "request": {"state": row["text"], "questions": {"intent": question}},
                "targets": {"intent": {name: float(name == answer) for name in criteria}},
                "target_kinds": {"intent": "deterministic_truth"},
            }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Existing ModelScope dataset snapshot")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scope", choices=["transfers", "all"], default="all")
    parser.add_argument("--seed", type=int, default=20260920)
    args = parser.parse_args()
    root = args.source
    if root is None:
        from modelscope import snapshot_download

        root = Path(
            snapshot_download(DATASET, repo_type="dataset", revision=REVISION, allow_patterns=["data/*.parquet"])
        )
    splits = split_rows(
        load_split(root, "train"), load_split(root, "test"), seed=args.seed, transfers=args.scope == "transfers"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for record in records(splits):
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({split: len(rows) for split, rows in splits.items()}))


if __name__ == "__main__":
    main()
