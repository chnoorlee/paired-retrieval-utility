"""Only invented inputs are used, including the TSV and both public table fixtures."""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cohort
import replay


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class TestCohort(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "source.tsv"
        rows = [
            ("qa1", "first", "alpha", "A", "1", 1),
            ("qa2", "second", "alpha", "A", "10", 2),
            ("sB", "third", "beta", "B", "2", 3),
            ("sC", "fourth", "gamma", "C", "1", 4),
            ("sD", "fifth", "delta", "D", "2", 5),
            ("sE", "sixth", "epsilon", "E", "2", 6),
            ("f", "Ｔest__row?", "zeta", "F", "1", 7),
            ("g", "test row", "eta", "G", "1", 8),
            ("h", "_!", "theta", "H", "1", 9),
            ("i", "ninth", " ", "I", "1", 10),
        ]
        with self.source.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(["id", "question", "subj", "subj_id", "prop_id", "s_pop"])
            writer.writerows(rows)
        expected_sha = hashlib.sha256(self.source.read_bytes()).hexdigest()
        for change in (patch.object(cohort, "SOURCE_SHA", expected_sha),
                       patch.object(cohort, "SOURCE_ROWS", len(rows)),
                       patch.dict(replay.SIZES, {"popqa": {"popqa": 4}, "replication": {"popqa": 4}})):
            change.start()
            self.addCleanup(change.stop)

        # Subject order B,E,A,D,C. Within A, qa2 precedes qa1 by the row digest.
        self.tables = {}
        for study, model in (("popqa", "qwen2.5-3b"), ("replication", "smollm2-1.7b")):
            table = []
            for i, uid in enumerate(("sB", "sE", "qa2", "sD")):
                row = dict(dataset="popqa", model=model, id=digest(uid), tie=digest("tie|" + uid))
                row.update({"score_" + name: 0 for name in replay.POLICIES[study]})
                for metric, base, rag in (("token", "0101", "1010"), ("verbatim", "0001", "1000"),
                                          ("exact", "0001", "0000")):
                    row["base_" + metric] = base[i] if study == "popqa" else "0"
                    row["rag_" + metric] = rag[i] if study == "popqa" else "0"
                if study == "popqa":
                    # Four selects B,E. Three selects E,D by tie digest among E,A,D.
                    row.update(transport=0, score_low_popularity=(-3, -6, -2, -5)[i],
                               score_four=-i, score_three=int(i > 0))
                table.append(row)
            self.tables[study] = table
            self.write_table(study, table)

    def write_table(self, study, rows):
        with (self.root / f"{study}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    def test_selection_and_global_quota_before_relations(self):
        out = cohort.report(self.source, self.root)
        self.assertEqual(out["cohort"]["unique_subjects"], 5)
        self.assertEqual(out["cohort"]["exclusions"], {
            "blank": 2, "repeated_question": 2, "further_row_same_subject": 1})
        self.assertIn("cannot verify", out["cohort"]["assumption"])
        measures = out["measures"]
        self.assertEqual(set(measures), {"token", "verbatim", "exact"})
        self.assertEqual(list(measures["token"]["relations"]), ["10", "2"])
        self.assertEqual(measures["token"]["relations"]["10"],
                         dict(n=1, base=0, rag=1, four_50=0, three_50=0))
        for metric, counts in (("token", (2, 1, 2, 0)),
                               ("verbatim", (1, 1, 2, 0)), ("exact", (1, 0, 1, 0))):
            base, rag, four, three = counts
            self.assertEqual(measures[metric]["relations"]["2"],
                             dict(n=3, base=base, rag=rag, four_50=four, three_50=three))

    def test_cli(self):
        output = self.root / "relations.json"
        args = ["cohort.py", "--source", str(self.source), "--data-dir", str(self.root),
                "--output", str(output)]
        with patch("sys.argv", args):
            cohort.main()
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")),
                             cohort.report(self.source, self.root))
            with self.assertRaises(FileExistsError):
                cohort.main()

    def test_hash_before_decode(self):
        self.source.write_bytes(b"\xff")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            cohort.report(self.source, self.root)

    def test_alignment(self):
        for study, rows in self.tables.items():
            for field in ("id", "tie", "order"):
                with self.subTest(study=study, field=field):
                    changed = [r.copy() for r in rows]
                    if field == "order":
                        changed.reverse()
                    else:
                        changed[0][field] = digest("unrelated")
                    self.write_table(study, changed)
                    with self.assertRaisesRegex(ValueError, "mismatch in " + study):
                        cohort.report(self.source, self.root)
            self.write_table(study, rows)

    def test_popularity_sign(self):
        rows = self.tables["popqa"]
        rows[0]["score_low_popularity"] = 3
        self.write_table("popqa", rows)
        with self.assertRaisesRegex(ValueError, "popularity"):
            cohort.report(self.source, self.root)


if __name__ == "__main__":
    unittest.main()
