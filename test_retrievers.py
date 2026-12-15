"""Unit checks for the exploratory retrieval and matched-answer comparisons."""
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import retrievers as rt


class TestRetrievers(unittest.TestCase):
    def test_alias_boundaries(self):
        passages = [dict(title="Ａ_New", text="Yorker and São-Paulo.")]
        self.assertTrue(rt.covers(passages, ["a new"]))
        self.assertTrue(rt.covers(passages, ["São Paulo"]))
        self.assertFalse(rt.covers(passages, ["", "!", "new yorker", "York"]))

    def test_rrf(self):
        self.assertEqual(rt.fusion(["z", "b"], ["b", "z", "a"]), ["b", "z", "a"])
        self.assertEqual(rt.fusion([], list("azbycx")), list("azbyc"))
        with self.assertRaises(ValueError):
            rt.fusion(["b", "b"], ["b"])

    def test_whole_prefix(self):
        class ToyTokenizer:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return messages[-1]["content"]

            def __call__(self, prompt):
                return {"input_ids": range(1441 if "[b]" in prompt else 1440)}

        passages = [dict(chunk_id=k, title="Title", text="Text") for k in "abc"]
        prompt = rt.render_prompt(ToyTokenizer(), "Where?", passages)
        self.assertIn("[a] Title\nText", prompt)
        self.assertNotIn("[b]", prompt)
        self.assertNotIn("[c]", prompt)

    def test_smollm2_tokenizer_options(self):
        class ToyTokenizer:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return messages[-1]["content"]

            def __call__(self, prompt, *, add_special_tokens):
                return {"input_ids": range(1440 + int(add_special_tokens))}

        passages = [dict(chunk_id="first", title="Title", text="Text")]
        prompt = rt.render_prompt(ToyTokenizer(), "Where?", passages, smollm2=True)
        self.assertIn("[first] Title", prompt)

    def test_changed_bm25_answers(self):
        ids = ["x", "y", "a", "b"]
        cell = SimpleNamespace(n=4, base=np.array([[1], [0], [1], [0]]),
                               rag=np.array([[0], [1], [0], [1]]))
        four = np.array([True, False, True, False])
        three = np.array([True, False, False, True])
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                rt, "study_data", return_value=(ids, cell, four, three)):
            path = Path(tmp) / "sample.csv"
            head = "id,bm25,dense,hybrid,bm25_text_changed\n"
            path.write_text(head + "a,1,0,0,1\nb,0,1,0,1\n", encoding="utf-8")
            out = rt.generation_summary(path, "replication")
            self.assertEqual((out["bm25_gains"], out["bm25_losses"]), (1, 1))
            self.assertEqual(out["four_minus_three"]["original"]["net"], -2)
            self.assertEqual(out["four_minus_three"]["bm25"]["net"], 0)
            self.assertEqual(out["four_minus_three"]["hybrid"]["net"], -1)
            path.write_text(head + "a,1,0,0,0\nb,0,1,0,1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                rt.generation_summary(path, "replication")

    def test_tie_boundary(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE passages(chunk_id TEXT)")
        db.execute("CREATE VIRTUAL TABLE passages_fts USING fts5(title, text)")
        for pid in "zyxcba":
            db.execute("INSERT INTO passages VALUES (?)", (pid,))
            db.execute("INSERT INTO passages_fts VALUES ('same title','place')")
        self.assertEqual(rt.sparse_search(db, "What is THE place?", 2), ["a", "b"])
        self.assertEqual(rt.sparse_search(db, "Why?", 2), [])

    def test_bad_flags_and_order(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "sample.csv"
            path.write_text("id,bm25,dense,hybrid\na,1,1,0\nb,0,0,0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                rt.read_numeric(path, ["b", "a"])
            path.write_text("id,bm25,dense,hybrid\na,2,1,0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                rt.read_numeric(path, ["a"])

    def test_released_coverage(self):
        data = rt.cohort.DATA
        out = rt.report(data / "retrieval.csv", data / "retrieval_qwen.csv",
                        data / "retrieval_smollm2.csv")
        counts = {k: [v[s]["hits"] for s in rt.SYSTEMS] for k, v in out["coverage"].items()}
        self.assertEqual(counts, {"all": [832, 835, 910], "popqa_four_50": [286, 286, 312],
                                  "popqa_three_50": [287, 289, 314],
                                  "replication_four_50": [330, 335, 363],
                                  "replication_three_50": [313, 318, 347]})
        self.assertEqual(out["qwen"]["discordant"], 12)
        self.assertEqual(out["qwen"]["bm25_text_changes"], 0)
        self.assertEqual(out["qwen"]["bm25_hit_changes"], 0)
        pair = out["qwen"]["four_minus_three"]
        for k in ("original", "bm25", "hybrid"):
            self.assertEqual(pair[k], dict(positive=1, negative=1, neutral=10, net=0))
        self.assertEqual(pair["dense"], dict(positive=0, negative=2, neutral=10, net=-2))
        smol = out["smollm2"]
        self.assertEqual((smol["n"], smol["discordant"]), (3200, 86))
        self.assertEqual((smol["bm25_text_changes"], smol["bm25_hit_changes"]), (11, 2))
        self.assertEqual((smol["bm25_gains"], smol["bm25_losses"]), (0, 2))
        pair = smol["four_minus_three"]
        self.assertEqual(pair["original"], dict(positive=6, negative=3, neutral=77, net=3))
        for k in ("bm25", "hybrid"):
            self.assertEqual(pair[k], dict(positive=6, negative=5, neutral=75, net=1))
        self.assertEqual(pair["dense"], dict(positive=4, negative=6, neutral=76, net=-2))
