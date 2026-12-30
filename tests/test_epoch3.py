import ast
import unittest
from copy import deepcopy
from unittest.mock import Mock, patch

from scripts.common import ROOT, digest, read
from scripts.epoch3 import check_inputs, validate
from scripts.experiment import generate


class Comparison(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(model="Alpha", revision="abc", system="Beta", backend="mock",
                        template_hash="template", load_in_4bit=True, max_seq_length=2048,
                        generation=dict(do_sample=False, enable_thinking=False, max_new_tokens=256))
        qs = [dict(id=str(i), question="Alpha?") for i in range(84)]
        answers = [dict(id=q["id"], condition=c, prompt_hash="x", text="Beta")
                   for q in qs for c in "AB"]
        self.before = dict(evaluation=qs, summary="Alpha", answers=answers,
                           metadata=dict(config=self.cfg, evaluation_hash=digest(qs),
                                         summary_hash=digest("Alpha"), decoding="greedy",
                                         baseline_hash=digest(answers)))

    def test_reuse(self):
        run = validate(self.before, self.cfg)
        engine = Mock(config=self.cfg)
        engine.answer.side_effect = lambda q, c, *_: dict(id=q["id"], condition=c, prompt_hash="x")
        generate(engine, run, "CD")
        self.assertEqual(engine.answer.call_count, 168)
        self.assertEqual(len(self.before["answers"]), 168)
        self.assertEqual([x["condition"] for x in run["answers"][168:]], list("CD"*84))

    def test_mismatch(self):
        for field in ("system", "template_hash", "revision", "model"):
            with self.assertRaises(ValueError):
                validate(self.before, dict(self.cfg, **{field: "changed"}))
        for field in self.cfg["generation"]:
            data = deepcopy(self.before)
            data["metadata"]["config"]["generation"][field] = 123
            with self.assertRaises(ValueError):
                validate(data, data["metadata"]["config"])
        self.before["answers"][0]["text"] = "changed"
        with self.assertRaises(ValueError):
            validate(self.before, self.cfg)

    @patch("scripts.epoch3.encode", return_value=[1])
    @patch("scripts.epoch3.render", return_value="Alpha")
    def test_tokens(self, *_):
        with self.assertRaises(ValueError):
            check_inputs(Mock(config=self.cfg), self.before)

    def test_book(self):
        book = read(ROOT / "notebooks/epoch3_compare.ipynb")
        for cell in book["cells"][1:]:
            ast.parse("".join(cell["source"]))
            self.assertFalse(cell["outputs"])
            self.assertIsNone(cell["execution_count"])
