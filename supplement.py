"""Check benchmark-provided candidates and account for generated output tokens."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import replay

DATA = Path(__file__).resolve().parent / "data"


def read_rows(path, fields=None):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if fields is not None and reader.fieldnames != fields:
            raise ValueError(f"Unexpected columns in {path.name}")
        rows = list(reader)
    if any(None in r or None in r.values() or not replay.DIGEST.fullmatch(r["id"]) for r in rows):
        raise ValueError(f"Invalid row in {path.name}")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Repeated IDs in {path.name}")
    return rows


def candidates(directory):
    columns = ["id", "raw_correct", "raw_incorrect", "contextual_correct", "contextual_incorrect"]
    rows = read_rows(directory / "source_candidates.csv", columns)
    dev = read_rows(directory / "development.csv")
    ids = {r["id"] for r in dev if r["dataset"] == "halueval"}
    if len(rows) != 400 or ids != {r["id"] for r in rows}:
        raise ValueError("HaluEval development IDs differ")
    report = {}
    for name in ("raw", "contextual"):
        positive, negative = [np.array([float(r[name + "_" + label]) for r in rows])
                              for label in ("correct", "incorrect")]
        for scores in (positive, negative):
            if not np.all((scores >= 0) & (scores <= 1)):
                raise ValueError("Entailment outside [0,1]")
        delta = positive[:, None] - negative
        report[name] = dict(true_positive=int((positive >= .5).sum()),
                            false_negative=int((positive < .5).sum()),
                            true_negative=int((negative < .5).sum()),
                            false_positive=int((negative >= .5).sum()),
                            auroc=float((delta > 0).mean() + .5 * (delta == 0).mean()))
    return report


def totals(base, rag, masks):
    if base.shape != rag.shape or base.ndim != 1:
        raise ValueError("Length alignment")
    for lengths in (base, rag):
        if lengths.dtype.kind not in "ui" or not np.all((lengths >= 1) & (lengths <= 96)):
            raise ValueError("Expected integer output lengths within the generation limit")
    direct = int(base.sum())
    policies = {}
    for name, mask in masks.items():
        if mask.shape != base.shape or mask.dtype != bool:
            raise ValueError("Decision alignment")
        selected = int(rag[mask].sum())
        policies[name] = dict(k=int(mask.sum()), selected_rag_tokens=selected,
                              routed_tokens=direct + selected)
    return dict(base_tokens=direct, rag_tokens=int(rag.sum()), policies=policies)


def lengths(directory):
    rows = read_rows(directory / "lengths.csv", ["id", "qwen_base", "qwen_rag", "smol_base", "smol_rag"])
    replay.check_shared_order(directory)
    report = {}
    for name, prefix in (("popqa", "qwen"), ("replication", "smol")):
        path = directory / (name + ".csv")
        cell, = replay.read_study(path, name).values()
        if [r["id"] for r in rows] != [r["id"] for r in read_rows(path)]:
            raise ValueError("Lengths are out of order")
        base, rag = [np.asarray([int(r[prefix + "_" + key]) for r in rows], dtype=np.int64)
                     for key in ("base", "rag")]
        report[name] = totals(base, rag, cell.masks())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=["candidates", "lengths"])
    parser.add_argument("--data-dir", default=DATA, type=Path)
    parser.add_argument("--output", type=Path, help="New JSON file, otherwise stdout")
    args = parser.parse_args()
    func = candidates if args.analysis == "candidates" else lengths
    text = json.dumps(func(args.data_dir), indent=2, allow_nan=False)
    if args.output is None:
        print(text)
    else:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            print(text, file=stream)


if __name__ == "__main__":
    main()
