"""Create fixed, reproducible dataset splits in data/splits/.

Usage:  python training/make_splits.py

Each split file lists paths relative to its dataset root (recorded in the
`# root:` header) so the image folders themselves never need to be committed.

  seg_{train,val,test}.txt     Özgenel segmentation: "image<TAB>mask"
  sdnet_{train,val,test}.txt   SDNET2018, grouped by source photo: "path<TAB>label"
  sdnet_eval.txt               1,000 cracked + 1,000 uncracked patches from sdnet_test
  masonry_eval.txt             out-of-domain test (masonry): "path<TAB>label"

Labels: 1 = crack, 0 = no crack.
"""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from pathlib import Path

SEED = 42
FRACTIONS = (0.70, 0.15, 0.15)
SDNET_EVAL_PER_CLASS = 1000

REPO = Path(__file__).resolve().parents[1]
PUBLIC = REPO / "data" / "public"
SPLITS = REPO / "data" / "splits"

SEG_ROOT = PUBLIC / "Ozgenel Segmentation"
SDNET_ROOT = PUBLIC / "SDNET2018"
MASONRY_ROOT = PUBLIC / "Masonry crack set"

# Image 593 is truncated inside the published archive (concreteCrackSegmentationDataset.rar).
SEG_EXCLUDE = {"593"}

# SDNET2018 structure folders and their cracked / uncracked subfolders.
SDNET_STRUCTURES = {"D": ("CD", "UD"), "P": ("CP", "UP"), "W": ("CW", "UW")}


def _three_way(items: list, rng: random.Random) -> tuple[list, list, list]:
    items = sorted(items)
    rng.shuffle(items)
    n_train = round(len(items) * FRACTIONS[0])
    n_val = round(len(items) * FRACTIONS[1])
    return items[:n_train], items[n_train:n_train + n_val], items[n_train + n_val:]


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _write(name: str, root: Path, rows: list[tuple[str, ...]], note: str) -> None:
    lines = [f"# root: {_rel(root, REPO)}", f"# seed: {SEED}", f"# {note}"]
    lines += ["\t".join(row) for row in rows]
    (SPLITS / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{name:20s} {len(rows):6d}")


def read_split(name: str) -> tuple[Path, list[list[str]]]:
    """Return (dataset_root, rows) for a split file written by this script."""
    text = (SPLITS / name).read_text(encoding="utf-8").splitlines()
    root = REPO / next(l for l in text if l.startswith("# root:")).split(":", 1)[1].strip()
    rows = [l.split("\t") for l in text if l and not l.startswith("#")]
    return root, rows


def segmentation_splits(rng: random.Random) -> None:
    images = {p.stem: p for p in (SEG_ROOT / "rgb").iterdir() if p.is_file()}
    masks = {p.stem: p for p in (SEG_ROOT / "BW").iterdir() if p.is_file()}
    stems = sorted((images.keys() & masks.keys()) - SEG_EXCLUDE)
    print(f"segmentation pairs: {len(stems)} "
          f"(masks without image: {len(masks.keys() - images.keys())}, excluded: {sorted(SEG_EXCLUDE)})")

    for split, part in zip(("train", "val", "test"), _three_way(stems, rng)):
        rows = [(_rel(images[s], SEG_ROOT), _rel(masks[s], SEG_ROOT)) for s in sorted(part)]
        _write(f"seg_{split}.txt", SEG_ROOT, rows, "image<TAB>mask; mask is a JPEG, threshold at 127")


def sdnet_splits(rng: random.Random) -> list[tuple[str, str]]:
    split_rows: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for structure, (cracked, uncracked) in SDNET_STRUCTURES.items():
        groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for sub, label in ((cracked, "1"), (uncracked, "0")):
            for p in (SDNET_ROOT / structure / sub).glob("*.jpg"):
                groups[p.stem.split("-")[0]].append((_rel(p, SDNET_ROOT), label))
        for split, part in zip(("train", "val", "test"), _three_way(list(groups), rng)):
            for g in part:
                split_rows[split] += groups[g]

    for split in ("train", "val", "test"):
        _write(f"sdnet_{split}.txt", SDNET_ROOT, sorted(split_rows[split]),
               "path<TAB>label; grouped by source photo so no photo spans two splits")
    return sorted(split_rows["test"])


def sdnet_eval_subset(test_rows: list[tuple[str, str]], rng: random.Random) -> None:
    rows = []
    for label in ("1", "0"):
        pool = [r for r in test_rows if r[1] == label]
        rows += rng.sample(pool, min(SDNET_EVAL_PER_CLASS, len(pool)))
    _write("sdnet_eval.txt", SDNET_ROOT, sorted(rows), "path<TAB>label; balanced subset of sdnet_test")


def _unique_by_content(paths: list[Path], seen: set[str], limit: int | None = None) -> list[Path]:
    kept = []
    for p in paths:
        digest = hashlib.md5(p.read_bytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        kept.append(p)
        if limit is not None and len(kept) == limit:
            break
    return kept


def masonry_eval(rng: random.Random) -> None:
    # The published masonry set contains byte-identical repeated tiles; keep one copy of each.
    seen: set[str] = set()
    positives = _unique_by_content(sorted((MASONRY_ROOT / "Positive").glob("*.jpg")), seen)
    negatives = sorted((MASONRY_ROOT / "Negative").glob("*.jpg"))
    rng.shuffle(negatives)
    negatives = _unique_by_content(negatives, seen, limit=len(positives))
    rows = [(_rel(p, MASONRY_ROOT), "1") for p in positives] + [(_rel(p, MASONRY_ROOT), "0") for p in negatives]
    _write("masonry_eval.txt", MASONRY_ROOT, sorted(rows),
           "path<TAB>label; out-of-domain, never used for training; duplicate tiles removed")


def main() -> None:
    SPLITS.mkdir(parents=True, exist_ok=True)
    segmentation_splits(random.Random(SEED))
    test_rows = sdnet_splits(random.Random(SEED))
    sdnet_eval_subset(test_rows, random.Random(SEED))
    masonry_eval(random.Random(SEED))


if __name__ == "__main__":
    main()
