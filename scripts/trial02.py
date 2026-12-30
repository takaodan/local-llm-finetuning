"""Trial 02 の比較と退避。"""

import gc
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from .charts import draw, label, save, bar
from .common import digest, records, read, write, split_question
from .engine import load
from .experiment import create_run, questions, generate, fit
from .score import process


def inputs(root, config):
    base = records(root / "train_300.jsonl", "training")
    mixed = records(root / "train_380.jsonl", "training")
    dev = questions(root / "eval_dev_54.jsonl", None, config)
    same = questions(root / "same_sample_30.jsonl", None, config)
    if (len(base), len(mixed), len(dev), len(same)) != (300, 380, 54, 30):
        raise ValueError("入力件数が不正")
    if mixed[:300] != base or len({q["id"] for q in dev + same}) != 84:
        raise ValueError("共通データまたは評価IDが不一致")
    flags = [bool(split_question(row["messages"][-2]["content"])[1]) for row in mixed]
    if flags != [False] * 300 + [True] * 50 + [False] * 20 + [True] * 10:
        raise ValueError("資料混合比または並びが不正")
    return base, mixed, dev + same, (root / "summary.md").read_text().strip()


def shared_run(before, config):
    meta = before["metadata"]
    for field in ("model", "revision", "backend", "system", "template_hash",
                  "load_in_4bit", "max_seq_length", "generation"):
        if config[field] != meta["config"][field]:
            raise ValueError(f"ベースラインの条件不一致 {field}")
    if (digest(before["evaluation"]) != meta["evaluation_hash"]
            or digest(before["summary"]) != meta["summary_hash"]):
        raise ValueError("評価問題または資料が変更されています")
    expected = {(q["id"], c) for q in before["evaluation"] for c in "AB"}
    actual = [(x["id"], x["condition"]) for x in before["answers"]]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("A・Bの欠落または重複")
    run = deepcopy(before)
    run["metadata"]["baseline_hash"] = digest(run["answers"])
    return run


def baseline(cfg, items, summary, out, units):
    engine = load(deepcopy(cfg))
    run = create_run(engine.config, items, summary, units)
    return generate(engine, run, "AB", out / "before.json")


def measure(before, folder, rows=None, adapter=None):
    if (rows is None) == (adapter is None):
        raise ValueError("学習データまたは既存アダプターを一方だけ指定")
    folder.mkdir(parents=True, exist_ok=False)
    cfg = deepcopy(before["metadata"]["config"])
    engine = load(cfg, adapter)
    run = shared_run(before, engine.config)
    dest = folder / "results.json"
    if rows is not None:
        stats = fit(engine, rows, run, folder)
        if stats["steps"] != len(rows) * 5 // 2:
            raise ValueError("更新回数を確認してください")
    else:
        run["metadata"]["adapter_training_config"] = read(adapter / "experiment.json")
        write(folder / "metrics.json", {"inference_only": True})
    write(dest, run)
    generate(engine, run, "CD", dest)
    report = process(run, folder / "scoring")
    draw(report, folder / "charts")
    return run


def release():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def compare(runs, folder):
    body = []
    shared = None
    for i, (name, run) in enumerate(runs.items()):
        rows = run["answers"]
        key = digest([x for x in rows if x["condition"] in "AB"])
        if shared is not None and key != shared:
            raise ValueError("モデル間のA・Bが不一致")
        shared = key
        ids = {q["id"] for q in run["evaluation"] if q.get("group") != "same"}
        for j, c in enumerate("ABCD"):
            selected = [x for x in rows if x["id"] in ids and x["condition"] == c]
            if len(selected) != len(ids):
                raise ValueError("回答数が不正")
            count = sum(x["truncated"] for x in selected)
            y = 108 + 30 * (4 * i + j)
            body.extend([label(35, y + 14, f"{name} / {c}"),
                         bar(210, y, 630 * count / len(ids), "#146c64"),
                         label(865, y + 14, f"{count}/{len(ids)}")])
    save(folder / "comparison.svg", "開発問題の出力上限到達数",
         "256トークン・貪欲復号 ／ A・B共通 ／ 正誤は全件未採点", body, 145 + 120 * len(runs))


def archive(root, dest, include_checkpoints=False, epoch_only=False):
    with ZipFile(dest, "x", compression=ZIP_DEFLATED, compresslevel=2) as z:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            rel = path.relative_to(root)
            parts = rel.parts
            if "smoke" in parts or any(p.is_symlink() for p in path.parents):
                continue
            if epoch_only:
                keep = parts[1:3] == ("epoch-3", "adapter")
            elif any(p.startswith("checkpoint-") for p in parts):
                keep = include_checkpoints
            else:
                keep = (parts[0] == "charts" or parts[1:2] in (("adapter",), ("charts",), ("scoring",))
                        or len(parts) == 2 and path.name in ("metrics.json", "results.json")
                        or include_checkpoints and parts[1:] == ("training.json",))
            if keep:
                z.write(path, rel)
    with ZipFile(dest) as z:
        if not z.namelist() or z.testzip() is not None:
            raise ValueError("退避ZIPが空または破損")
    return dest
