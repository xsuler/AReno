"""Dataset isolation and streaming batches for the timed business example."""

import json
import random
from collections import Counter
from itertools import islice

import pytest

from examples.jev.sage.business import convert, key, select
from examples.jev.sage.timed import read_mixture, stream_batches


def test_review_polarity_and_cross_dataset_normalization():
    jd = convert("JDReview", {"text": "质 量 好", "label": 0})
    food = convert("Waimai", {"text": "质量好", "label": 1})
    retail = convert("OnlineShopping", {"text": "质量好", "label": 0})
    assert jd["request"]["state"] == "质量好"
    assert jd["targets"] == food["targets"] == {"sentiment": "好评"}
    assert retail["targets"] == {"sentiment": "差评"}
    assert key(jd) == key(food) == key(retail)
    assert convert("Banking77", {"text": "card lost", "label_text": "lost_or_stolen_card"}) is None
    bank = convert("Banking77", {"text": "  CANCEL  now ", "label_text": "cancel_transfer"})
    assert key(bank) == "cancelnow" and bank["targets"]["intent"] == "cancel transfer"
    assert len(bank["request"]["questions"]["intent"]["criteria"]) == 8
    with pytest.raises(ValueError):
        convert("JDReview", {"text": "未知", "label": 2})


def test_mixed_records_exclude_duplicates_and_unrepresented_sources(tmp_path):
    def record(split, text, name="JDReview"):
        return {**convert(name, {"text": text, "label": 1}), "split": split, "length": 200}

    rows = [record(split, split) for split in ("train", "test", "dev")]
    path = tmp_path / "mix.jsonl"

    def write(extra):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows + extra), encoding="utf-8")

    write([])
    groups, counts = read_mixture(path)
    assert groups["dev"][0]["request"]["state"] == "dev"
    assert counts["JDReview"]["train"] == 1
    write([record("test", "ＴＲＡＩＮ", "Waimai")])
    with pytest.raises(ValueError, match="unique"):
        read_mixture(path)
    write([record("train", "new", "Waimai")])
    with pytest.raises(ValueError, match="Every source"):
        read_mixture(path)


def test_stratified_holdout_and_stream_visit_every_training_record():
    rows = [{"targets": {"q": str(i % 2)}, "length": i} for i in range(42)]
    dev, train = select(rows, 8, random.Random(1))
    assert Counter(r["targets"]["q"] for r in dev) == {"0": 4, "1": 4}
    assert not {r["length"] for r in dev} & {r["length"] for r in train}
    batches = stream_batches(train, 4, random.Random(1))
    for _ in range(2):
        epoch = list(islice(batches, 9))
        assert max(map(len, epoch)) == 4
        assert sorted(r["length"] for batch in epoch for r in batch) == sorted(r["length"] for r in train)
