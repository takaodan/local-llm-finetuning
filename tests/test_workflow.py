import ast
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from demo.app import cards, choices, replay
from scripts import charts, common, experiment, score


class CharacterTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        if tokenize or enable_thinking:
            raise AssertionError("生成設定が不正です")
        rendered = "".join(m["role"] + ">" + m["content"] + "<turn|>\n" for m in messages)
        return rendered + "assistant>" if add_generation_prompt else rendered

    def encode(self, text, add_special_tokens=False):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


class Workflow(unittest.TestCase):
    def setUp(self):
        self.run_data = common.read(common.SAMPLE)
        self.config = common.read(common.CONFIG)
        self.tokenizer = CharacterTokenizer()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def test_prompt(self):
        history = self.run_data["evaluation"][1]["history"]
        results = {c: common.prompt("共通", "形式は？", c, "資料", history) for c in "ABCD"}
        self.assertEqual(results["A"], results["C"])
        self.assertEqual(results["B"], results["D"])
        self.assertEqual(
            results["A"][1:-1],
            [
                {"role": "user", "content": "訪問者の質問：Project Beta はどんな作品？"},
                {"role": "assistant", "content": "読書記録アプリです。"},
            ],
        )
        prefixed = [
            {"role": "user", "content": "訪問者の質問：Project Beta はどんな作品？"},
            {"role": "assistant", "content": "読書記録アプリです。"},
        ]
        self.assertEqual(common.prompt("共通", "形式は？", "A", "", prefixed), results["A"])
        self.assertEqual(results["A"][-1]["content"], "訪問者の質問：形式は？")
        self.assertEqual(results["B"][-1]["content"], "資料\n訪問者の質問：形式は？")
        override = common.prompt("共通", "問", "D", "全文", context="指定")
        self.assertEqual(override[-1]["content"], "指定\n訪問者の質問：問")
        with self.assertRaises(ValueError):
            common.prompt("共通", "問", "B")

    def test_mask(self):
        rows = self.run_data["training"]
        rows[1]["messages"][-2]["content"] = "追加資料\n訪問者の質問：形式は？"
        items = [common.masked(self.tokenizer, row, self.config) for row in rows]
        batch = common.pad(items, 0)
        self.assertIn(0, sum(batch["attention_mask"], []))
        for i, row in enumerate(rows):
            item = {k: v[i] for k, v in batch.items()}
            answer = row["messages"][-1]["content"] + "<turn|>"
            actual = common.inspect_mask(self.tokenizer, item, row["messages"], False)
            self.assertEqual(actual, answer)
            self.assertEqual([x for x in item["labels"] if x != -100], list(map(ord, answer)))
            item["labels"][0] = 1
            with self.assertRaises(ValueError):
                common.inspect_mask(self.tokenizer, item, row["messages"], False)
        self.config["max_seq_length"] = 3
        with self.assertRaises(ValueError):
            common.masked(self.tokenizer, rows[0], self.config)

    def test_jsonl_and_same(self):
        for name in ("training", "evaluation"):
            (self.out / name).write_text("".join(json.dumps(x) + "\n" for x in self.run_data[name]))
        qs = experiment.questions(self.out / "evaluation", self.out / "training", self.config)
        self.assertEqual(len(qs), 6)
        self.assertEqual(qs[4]["history"], qs[1]["history"])
        self.assertEqual(qs[4]["question"], "出力ファイルの形式は？")
        self.assertNotEqual(qs[4]["question"], qs[1]["question"])
        self.assertEqual(qs[4]["group"], "same")
        self.assertIsNone(qs[4]["answerable"])

    def test_scoring(self):
        result = score.process(self.run_data, self.out)["trials"]["greedy"]["development"]
        self.assertEqual(
            result["pairs"]["C-A"], dict(improved=1, unchanged=0, worsened=1, pending=0)
        )
        self.assertEqual(result["pairs"]["D-B"]["unchanged"], 2)
        metrics = result["metrics"]["A"]
        self.assertEqual(metrics["accuracy"]["denominator"], 2)
        self.assertEqual(metrics["unsupported"]["numerator"], 2)
        self.assertEqual(metrics["abstention"]["rate"], 0)
        self.assertEqual(metrics["false_abstention"]["numerator"], 0)
        self.assertEqual(metrics["direct"]["numerator"], 3)
        self.assertTrue(metrics["characters"]["maximum"] >= metrics["characters"]["median"])

    def test_unconfirmed_and_missing(self):
        for row in self.run_data["answers"]:
            del row["grade"]
        self.run_data["answers"].pop()
        sheet = score.worksheet(self.run_data)
        row = self.run_data["answers"][0]
        code = score.ticket(self.run_data["evaluation"][0], row)
        self.assertTrue(sheet[code]["hints"]["flagged"])
        report = score.process(self.run_data, self.out, sheet)
        group = report["trials"]["greedy"]["development"]
        self.assertIsNone(group["metrics"]["A"]["accuracy"]["rate"])
        self.assertEqual(group["metrics"]["D"]["missing"], 1)
        self.assertEqual(group["pairs"]["C-A"]["pending"], 2)
        sheet[code].update(
            confirmed=True, correct=False, unsupported=True, abstained=False, direct=True
        )
        updated = score.process(self.run_data, self.out, sheet)
        self.assertEqual(
            updated["trials"]["greedy"]["development"]["metrics"]["A"]["accuracy"]["pending"], 1
        )

    def test_human_override(self):
        row = self.run_data["answers"][0]
        code = score.ticket(self.run_data["evaluation"][0], row)
        grades = {
            code: dict(
                confirmed=True, correct=True, unsupported=False, abstained=False, direct=True
            )
        }
        run = score.reviewed(self.run_data, grades)
        self.assertTrue(run["answers"][0]["grade"]["correct"])
        with self.assertRaises(ValueError):
            score.process(self.run_data, self.out, {"missing": {}})

    def test_seed_and_pairing(self):
        class Fake:
            config = self.config

            def answer(self, q, c, summary, seed):
                return dict(
                    id=q["id"], condition=c, seed=seed, prompt_hash=str(c in "BD"), text="回答"
                )

        self.config["generation"]["do_sample"] = True
        run = self.run_data
        run["answers"] = []
        experiment.generate(Fake(), run, "AB")
        experiment.generate(Fake(), run, "ABCD")
        self.assertEqual(len(run["answers"]), 36)
        self.assertEqual(len(score.aggregate(run)["trials"]), 3)
        first = run["answers"][0]
        first["prompt_hash"] = "different"
        run["answers"] = [first]
        with self.assertRaises(ValueError):
            experiment.generate(Fake(), run, "C")

    def test_svg(self):
        report = score.process(self.run_data, self.out)
        charts.draw(report, self.out)
        files = list(self.out.rglob("*.svg"))
        self.assertEqual(len(files), 4)
        for path in files:
            root = ET.parse(path).getroot()
            self.assertTrue(root.tag.endswith("svg"))
            self.assertIn("架空例", "".join(root.itertext()))

    def test_replay(self):
        key = choices(self.run_data)[0][1]
        rows = replay(self.run_data, key)
        self.assertEqual([x[0] for x in rows], list("ABCD"))
        self.assertEqual(rows[1][2], self.run_data["summary"])
        self.assertEqual(rows[2][2], "資料なし")
        rows[0][1]["text"] = "<script>bad()</script>"
        html = cards(rows)
        self.assertNotIn("<script>", html)
        self.assertIn("文字", html)
        self.assertIn("誤答", html)

    def test_question_comparison(self):
        run = self.run_data
        same = dict(run["evaluation"][0], id="same", group="same", answerable=None)
        run["evaluation"].append(same)
        run["answers"].append(
            dict(
                id="same",
                condition="A",
                text="記録",
                grade=dict(
                    confirmed=True,
                    answerable=True,
                    correct=True,
                    unsupported=False,
                    direct=True,
                    abstained=False,
                ),
            )
        )
        report = score.process(run, self.out)
        comparison = report["question_comparison"]["greedy"]
        self.assertEqual(comparison["A"]["other_minus_same"], -0.5)
        self.assertIsNone(comparison["B"]["other_minus_same"])

    def test_separate_context(self):
        self.run_data["evaluation"][0].update(context="指定資料", context_required=True)
        result = score.process(self.run_data, self.out)["trials"]["greedy"]
        self.assertEqual(result["context"]["total"], 1)
        self.assertEqual(result["development"]["total"], 2)

    def test_corrupt_padding_and_ungraded(self):
        row = self.run_data["training"][0]
        item = common.masked(self.tokenizer, row, self.config)
        for k, v in (("input_ids", 0), ("labels", 0), ("attention_mask", 0)):
            item[k].append(v)
        with self.assertRaises(ValueError):
            common.inspect_mask(self.tokenizer, item, row["messages"], False)
        self.run_data["answers"] = []
        stats = score.process(self.run_data, self.out)["trials"]["greedy"]["development"]
        self.assertEqual(stats["metrics"]["A"]["missing"], 3)
        self.assertIsNone(stats["metrics"]["C"]["accuracy"]["rate"])

    def test_notebook(self):
        notebook = common.read(common.ROOT / "notebooks/step1_qlora.ipynb")
        self.assertEqual(notebook["metadata"], {})
        code = []
        for cell in notebook["cells"]:
            self.assertEqual(cell["metadata"], {})
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                ast.parse(source)
                self.assertNotIn("input(", source)
                self.assertNotIn("== 50", source)
                self.assertNotIn("== 74", source)
                self.assertEqual(cell["outputs"], [])
                self.assertIsNone(cell["execution_count"])
                code.append(source)
        self.assertIn("runtime.unassign()", code[-1])
        self.assertIn("AUTO_DISCONNECT = True", code[-1])

    def test_gemma4_meta_and_tokenizer_if_available(self):
        try:
            import torch
            from peft import LoraConfig, get_peft_model
            from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer
        except ImportError:
            return
        from scripts.engine import language_targets

        try:
            cfg = AutoConfig.from_pretrained("google/gemma-4-E4B-it", local_files_only=True)
            tok = AutoTokenizer.from_pretrained("google/gemma-4-E4B-it", local_files_only=True)
        except OSError:
            return
        with torch.device("meta"):
            model = AutoModelForImageTextToText.from_config(cfg)
            targets = language_targets(model, self.config["target_modules"])
            self.assertTrue(all("language_model" in name for name in targets))
            self.assertFalse(any("vision_tower" in name or "audio_tower" in name for name in targets))
            peft_model = get_peft_model(
                model,
                LoraConfig(
                    task_type="CAUSAL_LM",
                    r=self.config["r"],
                    lora_alpha=self.config["lora_alpha"],
                    target_modules=targets,
                ),
            )
            trainable = [n for n, p in peft_model.named_parameters() if p.requires_grad]
            self.assertGreater(len(trainable), 0)
        for row in self.run_data["training"]:
            item = common.masked(tok, row, self.config)
            decoded = common.inspect_mask(tok, item, row["messages"], False)
            self.assertTrue(decoded.endswith("<turn|>"))


if __name__ == "__main__":
    unittest.main()
