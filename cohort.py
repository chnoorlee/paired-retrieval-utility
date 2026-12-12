"""Reconstruct the PopQA cohort and tabulate Qwen hits by relation."""

import argparse
import csv
import hashlib
import io
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

import replay

SOURCE_SHA = "9a5227f41bff0e4c331d4a774d946b12f95307892b58f860a9606ef356e6089b"
SOURCE_ROWS = 14267
DATA = Path(__file__).resolve().parent / "data"


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize(text):
    return re.sub(r"[\W_]+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def select(source):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("PopQA TSV SHA-256 mismatch")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""), delimiter="\t"))
    if len(rows) != SOURCE_ROWS or len({r["id"] for r in rows}) != SOURCE_ROWS:
        raise ValueError("Unexpected PopQA size or duplicate IDs")

    counts = Counter(normalize(r["question"]) for r in rows)
    subjects, dropped = {}, Counter()
    for row in sorted(rows, key=lambda r: sha("row|" + r["id"])):
        question = normalize(row["question"])
        if not question or not row["subj"].strip():
            dropped["blank"] += 1
        elif counts[question] > 1:
            dropped["repeated_question"] += 1
        elif row["subj_id"] in subjects:
            dropped["further_row_same_subject"] += 1
        else:
            subjects[row["subj_id"]] = row
    n = replay.SIZES["popqa"]["popqa"]
    if len(subjects) < n:
        raise ValueError("Too few eligible subjects")
    order = sorted(subjects, key=lambda s: sha("subject|" + s))
    selected = [subjects[s] for s in order[:n]]
    info = dict(source_sha256=SOURCE_SHA, rows=len(rows), exclusions=dropped,
                unique_subjects=len(subjects), n=n,
                assumption="No additional rows match development questions. "
                           "The public TSV alone cannot verify this assumption.")
    return selected, info


def aligned(data_dir, study, selected):
    path = data_dir / f"{study}.csv"
    cell, = replay.read_study(path, study).values()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row, source in zip(csv.DictReader(stream), selected, strict=True):
            uid = source["id"]
            if row["id"] != sha(uid) or row["tie"] != sha("tie|" + uid):
                raise ValueError(f"ID, order or tie mismatch in {path.name}")
            if study == "popqa" and float(row["score_low_popularity"]) != -int(source["s_pop"]):
                raise ValueError("Qwen popularity score mismatch")
    return cell


def report(source, data_dir):
    selected, info = select(source)
    cell = aligned(data_dir, "popqa", selected)
    aligned(data_dir, "replication", selected)

    props = np.array([r["prop_id"] for r in selected])
    masks = cell.masks()
    measures = {}
    for i, metric in enumerate(replay.METRICS["popqa"]):
        base, rag = cell.base[:, i], cell.rag[:, i]
        hits = {"base": base, "rag": rag}
        for policy in ("four_50", "three_50"):
            hits[policy] = np.where(masks[policy], rag, base)
        relations = {}
        for prop in np.unique(props):
            group = props == prop
            totals = {name: int(values[group].sum()) for name, values in hits.items()}
            relations[str(prop)] = dict(n=int(group.sum()), **totals)
        measures[metric] = {"relations": relations}
    return dict(cohort=info, aligned=["popqa", "replication"], model="qwen2.5-3b", measures=measures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Pinned PopQA TSV")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, help="New JSON file (defaults to stdout)")
    args = parser.parse_args()
    result = json.dumps(report(args.source, args.data_dir), indent=2, allow_nan=False)
    if args.output is None:
        print(result)
    else:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            print(result, file=stream)


if __name__ == "__main__":
    main()
