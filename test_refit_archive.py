"""Synthetic archive checks with no model downloads or benchmark reads."""

import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import refit_archive as refit


class RefitTests(unittest.TestCase):
    def test_rules_do_not_treat_every_substring_as_a_hit(self):
        self.assertEqual(refit.exact("The North-West", ["northwest"]), 1)
        self.assertEqual(refit.token("The North-West", ["northwest"]), 0)
        self.assertEqual(refit.exact("A blue bird sang.", ["blue bird"]), 0)
        self.assertEqual(refit.token("A blue bird sang.", ["blue bird"]), 1)
        self.assertEqual(refit.token("larger", ["large"]), 0)
        self.assertEqual(refit.token("ＲＥＤ_car", ["red car"]), 1)
        self.assertEqual(refit.exact("the", ["a", "the"]), 0)
        for metric in (refit.exact, refit.token):
            self.assertEqual(metric("", ["", "..."]), 0)
            self.assertEqual(metric("X", ["Y", "X"]), 1)

    def test_selective_archive_read(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "inputs.tar.gz"

            def archive(names):
                with tarfile.open(path, "w:gz") as tar:
                    for name in names:
                        entry = tarfile.TarInfo(name)
                        entry.size = 2
                        tar.addfile(entry, io.BytesIO(b"{}"))

            def read():
                return [(k, stream.read()) for k, stream in refit.read_members(path, {"keep": 7})]

            archive(["unused", "keep"])
            self.assertEqual(read(), [(7, b"{}")])
            self.assertEqual(list(path.parent.iterdir()), [path])
            archive(["keep", "keep"])
            with self.assertRaisesRegex(ValueError, "Invalid archive member"):
                read()
            archive(["unused"])
            with self.assertRaisesRegex(ValueError, "Incomplete archive"):
                read()

    def test_remove_both_duplicates_across_tasks(self):
        def synthetic_members(path, wanted):
            for part, ds in wanted.values():
                rows = []
                for i in range(500):
                    text = f"{part} {ds} {i}"
                    if part == refit.DEV and ds in refit.TASKS[:2] and i == 8:
                        text = "Duplicate!" if ds == "nq" else "duplicate"
                    rows.append(json.dumps(dict(question_id=f"{part}-{i}", question_text=text)))
                yield (part, ds), rows

        with patch.object(refit, "read_members", synthetic_members):
            _, _, train, cal, held = refit.split_questions(Path("."))
        all_ids = train + cal + held
        self.assertEqual(len(set(all_ids)), 5998)
        for ds in refit.TASKS:
            chosen = [uid for uid in cal if uid.startswith(ds + "|")]
            eligible = [uid for uid in train + cal if uid.startswith(ds + "|")]
            self.assertEqual(chosen, sorted(eligible, key=lambda u: refit.sha("cal|" + u))[:100])
            if ds in refit.TASKS[:2]:
                self.assertNotIn(ds + "|dev_500-8", eligible)
        self.assertEqual(held[0], "nq|test-0")
        self.assertEqual(held[-1], "musique|test-499")


if __name__ == "__main__":
    unittest.main()
