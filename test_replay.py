"""Synthetic checks for replay.py. No benchmark files are needed."""

import csv
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import replay


POLICIES = ("four", "three", "tangent")
METRICS = ("em", "token")
MODELS = ("flan_t5_xl", "flan_t5_xxl", "gpt")


def examples(n=8):
    # Ties are deliberate. The digest order runs against the CSV row order.
    return [
        dict(
            dataset="nq", model=MODELS[0], id=f"{i:064x}", tie=f"{n-i:064x}",
            score_four=str(i % 3), score_three=str(i % 4), score_tangent=str(i % 3),
            base_em=str(int(i % 4 in (0, 1))), rag_em=str(int(i % 4 in (1, 2))),
            base_token=str(int(i % 5 < 3)), rag_token=str(int(i % 3 == 0)),
        )
        for i in range(n)
    ]


def expanded(rows, draws, metrics=METRICS):
    """Slow reference using a separate entry for each copy of each question."""
    n = len(rows)
    k = n // 2
    keys = {
        p: [(-float(r["score_" + p]), r["tie"]) for r in rows]
        for p in ("four", "three")
    }
    fixed = {p: set(sorted(range(n), key=key.__getitem__)[:k]) for p, key in keys.items()}
    out = np.zeros((len(draws), len(metrics), 2), dtype=int)
    for j, draw in enumerate(draws):
        for p, sign in (("four", 1), ("three", -1)):
            for pos, i in enumerate(sorted(draw, key=keys[p].__getitem__)):
                for mode, chosen in enumerate((pos < k, i in fixed[p])):
                    branch = "rag_" if chosen else "base_"
                    for col, metric in enumerate(metrics):
                        out[j, col, mode] += sign * int(rows[i][branch + metric])
    return out


class NumericTests(unittest.TestCase):
    def test_ties_and_cutoff_through_repeated_question(self):
        rows = examples()
        cell = replay.parse_cell(rows, POLICIES, METRICS)
        np.testing.assert_array_equal(cell.orders["four"], [5, 2, 7, 4, 1, 6, 3, 0])
        draws = [[5, 2, 7, 4, 4, 4, 3, 0], [2] * 8, list(range(8))]
        weights = np.array([np.bincount(row, minlength=8) for row in draws])
        got = replay.resampled_counts(cell, weights)
        np.testing.assert_array_equal(got, expanded(rows, draws))
        self.assertTrue(np.any(got[:, :, 0] != got[:, :, 1]))

    def test_paired_bootstrap_across_generators_and_metrics(self):
        # Swapping the two branches reverses every unit's signed utility.
        # With shared draws, the two generators must cancel exactly.
        for n, iterations in ((8, 137), (500, 67)):
            rows = examples(n)
            cell = replay.parse_cell(rows, POLICIES, METRICS)
            mirror = replay.Cell(cell.orders, cell.rag, cell.base)
            cells = {(ds, m): c for ds in ("a", "b") for m, c in (("X", cell), ("Y", mirror))}
            samples = replay.bootstrap(cells, seed=617, iterations=iterations)
            rng = np.random.Generator(np.random.PCG64(617))
            for ds in ("a", "b"):
                draws = rng.integers(n, size=(iterations, n), dtype=np.int64)
                expected = expanded(rows, draws)
                np.testing.assert_array_equal(samples[ds, "X"], expected)
                np.testing.assert_array_equal(samples[ds, "Y"], -expected)

    def test_random_oracle_and_gain_decomposition(self):
        cell = replay.parse_cell(examples(), POLICIES, METRICS)
        b, r = cell.base[:, 0], cell.rag[:, 0]
        masks = cell.masks()
        report = replay.summarize(b, r, masks)
        for key, mask in masks.items():
            item = report["policies"][key]
            k = int(mask.sum())
            possible = [
                sum(r[i] if i in s else b[i] for i in range(cell.n))
                for s in combinations(range(cell.n), k)
            ]
            self.assertEqual(item["k"], k)
            self.assertEqual(item["hits"], np.where(mask, r, b).sum())
            self.assertAlmostEqual(item["random_pct"], 100 * np.mean(possible) / cell.n)
            self.assertAlmostEqual(item["oracle_pct"], 100 * max(possible) / cell.n)
            delta = item["hit_pct"] - item["random_pct"]
            self.assertAlmostEqual(item["versus_random_pp"], delta)
            self.assertAlmostEqual(item["extra_benefits_pp"] + item["avoided_harms_pp"], delta)
        for pct in ("25", "50", "75"):
            self.assertEqual(report["tangent"][pct]["disagree"], 0)
            pair = report["comparison"][pct]
            a, c = [report["policies"][p + "_" + pct] for p in ("four", "three")]
            self.assertEqual(pair["four_wins"] - pair["three_wins"], a["hits"] - c["hits"])
            self.assertEqual(pair["delta_pp"], a["hit_pct"] - c["hit_pct"])

    def test_macro_intervals_use_paired_sums_before_percentiles(self):
        rows = examples()
        cell = replay.parse_cell(rows, POLICIES, METRICS)
        mirror = replay.Cell(cell.orders, cell.rag, cell.base)
        cells = {("nq", m): c for m, c in zip(MODELS, (cell, mirror, cell), strict=True)}
        with patch.dict(replay.SIZES, {"adaptive": {"nq": 8}}):
            result = replay.analyze(cells, "adaptive", iterations=80)
        rng = np.random.Generator(np.random.PCG64(20261213))
        # The first two cells cancel, leaving one cell's difference over all 24 pairs.
        counts = expanded(rows, rng.integers(8, size=(80, 8), dtype=np.int64))
        for i, metric in enumerate(METRICS):
            paired = result["measures"][metric]["macro"]["paired"]
            for j, method in enumerate(("rerank", "fixed")):
                values = 100.0 * counts[:, i, j] / 24
                interval = np.percentile(values, [2.5, 97.5], method="linear")
                np.testing.assert_allclose(paired[method]["interval"], interval)
                self.assertAlmostEqual(paired[method]["mean"], values.mean())

    def test_unequal_cell_sizes_use_macro_rates_and_sum_counts(self):
        reports = []
        for n, hit in ((4, 1), (12, 0)):
            cell = replay.parse_cell(examples(n), POLICIES, METRICS)
            b = np.full(n, hit)
            reports.append(replay.summarize(b, 1 - b, cell.masks()))
        total = replay.aggregate(reports)
        self.assertEqual(total["n"], 16)
        self.assertEqual(total["policies"]["direct"]["hits"], 4)
        self.assertEqual(total["policies"]["direct"]["hit_pct"], 50)
        self.assertEqual(total["policies"]["three_25"]["k"], 4)
        self.assertEqual(total["policies"]["three_25"]["net_pp"], 0)


class ReplicationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "replication.csv"

    def write(self, n, **overrides):
        rows = []
        for i, row in enumerate(examples(n)):
            del row["score_tangent"]
            row.update(dataset="popqa", model="smollm2-1.7b",
                       base_verbatim=row.pop("base_em"), rag_verbatim=row.pop("rag_em"),
                       base_exact=str(int(i % 7 == 0)), rag_exact=str(int(i % 11 == 0)))
            row.update(overrides)
            rows.append(row)
        with self.path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        return rows

    def test_full_size_and_shared_draws(self):
        rows = self.write(3200)
        cells = replay.read_study(self.path, "replication")
        self.assertEqual(set(cells), {("popqa", "smollm2-1.7b")})
        result = replay.analyze(cells, "replication", iterations=67)["measures"]
        metrics = ("token", "verbatim", "exact")
        self.assertEqual(tuple(result), metrics)
        rng = np.random.Generator(np.random.PCG64(20261212))
        draws = [rng.integers(3200, size=3200) for _ in range(67)]
        reference = expanded(rows, draws, metrics)
        for i, metric in enumerate(metrics):
            report = result[metric]["macro"]
            self.assertNotIn("tangent", report)
            self.assertEqual(set(report["policies"]), {"direct", "always"} |
                             {f"{p}_{q}" for p in ("three", "four") for q in (25, 50, 75)})
            self.assertEqual(report["paired"]["seed"], 20261212)
            for pct in (25, 50, 75):
                for name in ("four", "three"):
                    self.assertEqual(report["policies"][f"{name}_{pct}"]["k"], 32 * pct)
            for j, mode in enumerate(("rerank", "fixed")):
                values = 100.0 * reference[:, i, j] / 3200
                observed = report["paired"][mode]
                np.testing.assert_allclose(observed["interval"], np.percentile(values, [2.5, 97.5]))
                self.assertAlmostEqual(observed["mean"], values.mean())

    def test_reject_other_study_conventions(self):
        for override, reason in (({"score_tangent": "0"}, "columns"),
                                 ({"transport": "1"}, "columns"),
                                 ({"model": "qwen2.5-3b"}, "SmolLM2"),
                                 ({}, "row count")):
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, reason):
                self.write(8, **override)
                replay.read_study(self.path, "replication")

    def test_default_uses_only_available_studies(self):
        self.write(8)
        dest = self.path.with_suffix(".json")
        argv = ["replay.py", "--data-dir", str(self.path.parent), "--output", str(dest)]
        with patch("sys.argv", argv), patch.dict(replay.SIZES, {"replication": {"popqa": 8}}):
            replay.main()
        result = json.loads(dest.read_text(encoding="utf-8"))
        self.assertEqual(set(result), {"replication"})
        self.assertEqual(result["replication"]["measures"]["token"]["macro"]["paired"]
                         ["iterations"], 10_000)
        with patch("sys.argv", argv), self.assertRaises(FileExistsError):
            replay.main()
        self.assertEqual(result, json.loads(dest.read_text(encoding="utf-8")))

    def test_shared_question_order(self):
        self.write(8)
        other = self.path.parent / "popqa.csv"
        lines = self.path.read_text(encoding="utf-8").splitlines(keepends=True)
        other.write_text("".join(lines), encoding="utf-8")
        replay.check_shared_order(self.path.parent)
        lines[1], lines[2] = lines[2], lines[1]
        other.write_text("".join(lines), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "order"):
            replay.check_shared_order(self.path.parent)


class CsvTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "synthetic.csv"
        self.rows = [dict(row, model=m) for m in MODELS for row in examples()]
        for row in self.rows:
            for key in replay.POLICIES["adaptive"]:
                row.setdefault("score_" + key, "0")

    def test_missing_secondary_policy(self):
        for row in self.rows:
            del row["score_length"]
        with self.assertRaisesRegex(ValueError, "missing columns"):
            self.read(self.rows)

    def test_wrong_development_generator(self):
        fields = ["dataset", "model", "id", "tie", "transport", "base_proxy", "rag_proxy"]
        fields.extend("score_" + k for k in replay.POLICIES["development"])
        with self.path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerow({**dict.fromkeys(fields, "0"), "dataset": "truthfulqa",
                             "id": "1"*64, "tie": "2"*64, "model": "other"})
        with self.assertRaisesRegex(ValueError, "Qwen"):
            replay.read_study(self.path, "development")

    def read(self, rows):
        with self.path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        with patch.dict(replay.SIZES, {"adaptive": {"nq": 8}}):
            return replay.read_study(self.path, "adaptive")

    def test_complete_csv_and_reordered_generator(self):
        self.assertEqual(set(self.read(self.rows)), {("nq", m) for m in MODELS})
        self.rows[-2], self.rows[-1] = self.rows[-1], self.rows[-2]
        with self.assertRaisesRegex(ValueError, "alignment"):
            self.read(self.rows)

    def test_reject_incomplete_duplicate_and_invalid_fields(self):
        with self.assertRaisesRegex(ValueError, "row count"):
            self.read(self.rows[:-1])
        for field, value, message in (
            ("id", self.rows[1]["id"], "duplicate"),
            ("tie", "truncated", "digest"),
            ("base_em", "2", "binary"),
            ("score_three", "nan", "Nonfinite"),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                self.read([{**self.rows[0], field: value}, *self.rows[1:]])


if __name__ == "__main__":
    unittest.main()
