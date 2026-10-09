from pathlib import Path

import pytest

SPLITS = Path(__file__).resolve().parents[1] / "data" / "splits"


def rows(name):
    path = SPLITS / name
    if not path.exists():
        pytest.skip(f"{name} not generated; run python training/make_splits.py")
    lines = path.read_text(encoding="utf-8").splitlines()
    return [l.split("\t") for l in lines if l and not l.startswith("#")]


def test_segmentation_splits_are_disjoint():
    parts = [{r[0] for r in rows(f"seg_{s}.txt")} for s in ("train", "val", "test")]
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])


def test_sdnet_source_photos_never_span_two_splits():
    def groups(split):
        return {(r[0].split("/")[0], Path(r[0]).stem.split("-")[0]) for r in rows(f"sdnet_{split}.txt")}

    train, val, test = groups("train"), groups("val"), groups("test")
    assert not (train & val or train & test or val & test)


def test_sdnet_eval_is_balanced_subset_of_test():
    test = {tuple(r) for r in rows("sdnet_test.txt")}
    subset = [tuple(r) for r in rows("sdnet_eval.txt")]
    assert set(subset) <= test
    assert sum(r[1] == "1" for r in subset) == sum(r[1] == "0" for r in subset)


def test_masonry_eval_is_balanced():
    labels = [r[1] for r in rows("masonry_eval.txt")]
    assert labels.count("1") == labels.count("0") > 0
