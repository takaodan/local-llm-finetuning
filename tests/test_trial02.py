import ast
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

from scripts.common import read, digest
from scripts.engine import training_options
from scripts.trial02 import archive, shared_run

ROOT = Path(__file__).resolve().parents[1]


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        self.cfg = read(ROOT / "configs/trial02_qlora.json")
        self.cfg["template_hash"] = "example"
        items = [{"id": "alpha"}]
        self.before = dict(
            metadata=dict(config=self.cfg, evaluation_hash=digest(items), summary_hash=digest("Alpha")),
            evaluation=items, summary="Alpha",
            answers=[dict(id="alpha", condition=c) for c in "AB"],
        )

    def test_shared(self):
        result = shared_run(self.before, self.cfg)
        result["answers"].append({})
        self.assertEqual(len(self.before["answers"]), 2)
        self.before["answers"].pop()
        with self.assertRaises(ValueError):
            shared_run(self.before, self.cfg)

    def test_changed_config(self):
        cfg = deepcopy(self.cfg)
        cfg["generation"]["max_new_tokens"] = 128
        with self.assertRaises(ValueError):
            shared_run(self.before, cfg)
        self.before["summary"] = "Beta"
        with self.assertRaises(ValueError):
            shared_run(self.before, self.cfg)

    def test_scheduler(self):
        for size, steps in [(300, 38), (380, 48)]:
            options = training_options(self.cfg, lambda warmup_steps: None, size)
            self.assertEqual(options["warmup_steps"], steps)
            self.assertEqual(options["lr_scheduler_type"], "cosine")
            other = training_options(self.cfg, lambda warmup_ratio: None, size)
            self.assertEqual(other["warmup_ratio"], .05)

    def test_archives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "run"
            main = ["model/results.json", "model/adapter/a", "model/charts/example.svg"]
            extra = ["model/checkpoint-1/optimizer.pt", "model/training.json"]
            epoch = ["model/epoch-3/adapter/a"]
            for name in main + extra + epoch + ["smoke/adapter/a", "before.json"]:
                path = root / name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.touch()
            for index, (checkpoints, early, expected) in enumerate([
                (False, False, main), (True, False, main + extra), (False, True, epoch)
            ]):
                dest = Path(tmp) / f"{index}.zip"
                with ZipFile(archive(root, dest, checkpoints, early)) as z:
                    self.assertCountEqual(z.namelist(), expected)

    def test_notebook(self):
        nb = read(ROOT / "notebooks/trial02_compare.ipynb")
        self.assertFalse(nb["metadata"])
        for cell in nb["cells"]:
            self.assertFalse(cell["metadata"])
            if cell["cell_type"] == "code":
                self.assertFalse(cell["outputs"])
                self.assertIsNone(cell["execution_count"])
                source = "".join(cell["source"])
                ast.parse(source)
                self.assertNotIn("input(", source)
        self.assertIn("runtime.unassign()", source)
