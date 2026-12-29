"""学習前後の比較と再開用CLI。"""

import argparse
from pathlib import Path

from .common import CONFIG, SAMPLE, digest, memorization, read, records, write
from .engine import environment, load


def questions(eval_path, same_path, config):
    rows = records(eval_path, "evaluation") if eval_path else []
    for q in rows:
        for key in ("projects", "fact_ids", "required_facts", "forbidden_claims"):
            if not isinstance(q[key], list) or not all(isinstance(v, str) for v in q[key]):
                raise ValueError(f"{key} は文字列の配列で指定してください")
        for key in ("id", "family_id", "category", "question", "reference_answer"):
            if not isinstance(q[key], str) or not q[key].strip():
                raise ValueError(f"{key} が不正です")
        if type(q["answerable"]) is not bool or type(q.get("context_required", False)) is not bool:
            raise ValueError("回答可能性と資料要否は真偽値で指定してください")
    if same_path:
        rows += memorization(records(same_path, "training"), config["system"])
    if not rows or len({x["id"] for x in rows}) != len(rows):
        raise ValueError("評価問題の欠落またはID重複")
    for q in rows:
        if q.get("context_required") and not q.get("context"):
            raise ValueError("読解用の資料がありません")
    return rows


def create_run(config, items, summary, units="", synthetic=False):
    return dict(
        synthetic=synthetic,
        summary=summary,
        evaluation=items,
        answers=[],
        metadata=dict(
            **environment(),
            config=config,
            units_start=units,
            units_end="",
            evaluation_hash=digest(items),
            summary_hash=digest(summary),
            decoding="sampling" if config["generation"]["do_sample"] else "greedy",
        ),
    )


def generate(engine, run, conditions, destination=None):
    cfg = engine.config
    seeds = cfg["variation"]["seeds"] if cfg["generation"]["do_sample"] else [None]
    existing = {(x["id"], x["condition"], x.get("seed")): x for x in run["answers"]}
    for seed in seeds:
        for q in run["evaluation"]:
            for c in conditions:
                key = (q["id"], c, seed)
                if key in existing:
                    continue
                answer = engine.answer(q, c, run["summary"], seed)
                other = existing.get((q["id"], {"A": "C", "B": "D", "C": "A", "D": "B"}[c], seed))
                if other and other["prompt_hash"] != answer["prompt_hash"]:
                    raise ValueError("学習前後の入力トークンが一致しません")
                run["answers"].append(answer)
                existing[key] = answer
                if destination:
                    write(destination, run)
    return run


def fit(engine, train, run, out, resume=None, steps=-1):
    stats = engine.train(train, out, resume, steps)
    run["metadata"]["training"] = {k: v for k, v in stats.items() if k != "loss"}
    run["metadata"]["training_hash"] = digest(train)
    run["loss"] = stats["loss"]
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "infer", "compare"])
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--train")
    parser.add_argument("--eval")
    parser.add_argument("--same", help="同一質問用の学習JSONL")
    parser.add_argument("--summary", help="承認済み要約のテキスト")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--units", default="")
    parser.add_argument("--backend", choices=["unsloth", "standard"])
    parser.add_argument("--lr", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--variation", action="store_true")
    args = parser.parse_args()
    cfg = read(args.config)
    if args.resume:
        saved = read(args.resume.parent / "training.json")["config"]
        cfg["revision"] = saved["revision"]
        cfg["backend"] = saved["backend"]
    if args.backend:
        cfg["backend"] = args.backend
    if args.lr is not None:
        cfg["training"]["learning_rate"] = args.lr
    if args.epochs is not None:
        cfg["training"]["num_train_epochs"] = args.epochs
    if args.variation:
        cfg["generation"]["do_sample"] = True
    if args.action != "infer" and (not args.train or args.adapter):
        parser.error("学習時は --train を指定し、--adapter は省略してください")
    train = records(args.train, "training") if args.action != "infer" else []
    if args.action != "train":
        items = questions(args.eval, args.same, cfg)
        if not args.summary:
            parser.error("--summary が必要です")
        summary = Path(args.summary).read_text(encoding="utf-8").strip()
    else:
        items, summary = [], ""
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("新しい出力先を指定してください")
    if args.resume and args.action == "infer":
        parser.error("推論には --resume ではなく --adapter を指定してください")
    engine = load(cfg, args.adapter)
    run = create_run(
        cfg,
        items,
        summary,
        args.units,
        any(p and Path(p).resolve() == SAMPLE for p in (args.eval, args.same, args.train)),
    )
    destination = args.out / "results.json"
    write(destination, run)
    if items:
        generate(engine, run, "AB", destination)
    if train:
        fit(engine, train, run, args.out, args.resume)
        write(destination, run)
    if items and (train or args.adapter):
        generate(engine, run, "CD", destination)


if __name__ == "__main__":
    main()
