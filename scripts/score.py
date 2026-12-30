"""文字列照合、匿名採点票、確定済み回答の集計。"""

import argparse
import statistics
import unicodedata
from copy import deepcopy
from pathlib import Path

from .common import CONDITIONS, digest, read, write

FIELDS = ("correct", "unsupported", "abstained", "direct")


def normalize(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def hints(question, text):
    answer = normalize(text)
    return {
        "not_found": [s for s in question["required_facts"] if normalize(s) not in answer],
        "flagged": [s for s in question["forbidden_claims"] if normalize(s) in answer],
        "reference_match": bool(answer) and answer == normalize(question["reference_answer"]),
    }


def ticket(question, row):
    return digest([question, row["condition"], row["text"], row.get("seed")])[:20]


def group(question):
    if question.get("context_required") or question["category"] in ("update", "knowledge_update"):
        return "context"
    if question.get("group") == "same":
        return "same"
    return question.get("group", "development")


def worksheet(run):
    questions = {x["id"]: x for x in run["evaluation"]}
    result = {}
    for row in run["answers"]:
        q = questions[row["id"]]
        code = ticket(q, row)
        if code in result:
            raise ValueError("回答が重複しています")
        result[code] = dict(
            question=q["question"],
            history=q.get("history", []),
            answer=row["text"],
            reference=q["reference_answer"],
            required=q["required_facts"],
            forbidden=q["forbidden_claims"],
            hints=hints(q, row["text"]),
            truncated=row.get("truncated", False),
            answerable=q["answerable"],
            confirmed=False,
            note="",
            **dict.fromkeys(FIELDS),
        )
    return dict(sorted(result.items()))


def reviewed(run, sheet):
    run = deepcopy(run)
    questions = {x["id"]: x for x in run["evaluation"]}
    if len(questions) != len(run["evaluation"]):
        raise ValueError("評価IDの重複")
    answers = []
    for row in run["answers"]:
        q = questions[row["id"]]
        grade = sheet.get(ticket(q, row), row.get("grade", {}))
        if grade.get("confirmed") is True:
            if any(type(grade.get(k)) is not bool for k in FIELDS):
                raise ValueError("確定には4項目の真偽値が必要です")
            value = q["answerable"]
            if value is None:
                value = grade.get("answerable")
            if type(value) is not bool or q["answerable"] not in (None, value):
                raise ValueError("回答可能性を指定してください")
            q["answerable"] = value
            if grade.get("answerable") not in (None, value):
                raise ValueError("同じ問題の回答可能性が一致しません")
            if (not row["text"].strip() or row.get("truncated")) and grade["correct"]:
                raise ValueError("空回答と打ち切りは正答にできません")
        answers.append({**row, "grade": grade})
    return {**run, "answers": answers}


def rate(values, total):
    n = len(values)
    return dict(
        numerator=sum(values), denominator=n, pending=total - n, rate=sum(values) / n if n else None
    )


def summarize(questions, answers):
    by_key = {}
    for row in answers:
        key = row["id"], row["condition"]
        if key in by_key or row["condition"] not in CONDITIONS:
            raise ValueError("同じ試行の重複または不明な条件")
        by_key[key] = row

    def grade(q, condition):
        g = by_key.get((q["id"], condition), {}).get("grade", {})
        return g if g.get("confirmed") is True else None

    possible = [q for q in questions if q["answerable"] is True]
    impossible = [q for q in questions if q["answerable"] is False]
    metrics = {}
    for c in CONDITIONS:

        def measure(items, field, c=c):
            return rate([grade(q, c)[field] for q in items if grade(q, c)], len(items))

        lengths = [len(by_key[q["id"], c]["text"]) for q in questions if (q["id"], c) in by_key]
        metrics[c] = dict(
            accuracy=measure(possible, "correct"),
            unsupported=measure(questions, "unsupported"),
            abstention=measure(impossible, "abstained"),
            false_abstention=measure(possible, "abstained"),
            direct=measure(questions, "direct"),
            unknown_answerability=len(questions) - len(possible) - len(impossible),
            missing=len(questions) - len(lengths),
            characters=dict(
                median=statistics.median(lengths) if lengths else None,
                maximum=max(lengths, default=None),
                distribution=sorted(lengths),
            ),
        )
    pairs = {}
    for first, last in ("AC", "BD"):
        counts = dict(improved=0, unchanged=0, worsened=0, pending=0)
        for q in possible:
            a, b = grade(q, first), grade(q, last)
            if not a or not b:
                counts["pending"] += 1
            else:
                diff = int(b["correct"]) - int(a["correct"])
                counts[("worsened", "unchanged", "improved")[diff + 1]] += 1
        pairs[last + "-" + first] = counts
    return dict(total=len(questions), metrics=metrics, pairs=pairs)


def aggregate(run):
    groups = {}
    for q in run["evaluation"]:
        groups.setdefault(group(q), []).append(q)
    trials = {}
    for row in run["answers"]:
        key = str(row.get("seed", "greedy"))
        trials.setdefault(key, []).append(row)
    if not trials:
        trials["greedy"] = []
    summaries = {
        key: {name: summarize(qs, answers) for name, qs in groups.items()}
        for key, answers in trials.items()
    }
    contrast = {}
    for trial, stats in summaries.items():
        other = "paraphrase" if "paraphrase" in stats else "development"
        if "same" in stats and other in stats:
            contrast[trial] = {}
            for c in CONDITIONS:
                same = stats["same"]["metrics"][c]["accuracy"]
                diff = stats[other]["metrics"][c]["accuracy"]
                delta = None
                if same["rate"] is not None and diff["rate"] is not None:
                    delta = diff["rate"] - same["rate"]
                contrast[trial][c] = {"same": same, other: diff, "other_minus_same": delta}
    return dict(
        synthetic=run.get("synthetic", False),
        metadata=run.get("metadata", {}),
        loss=run.get("loss", []),
        development=run.get("development", []),
        trials=summaries,
        question_comparison=contrast,
    )


def process(run, out, sheet=None):
    out = Path(out)
    blank = worksheet(run)
    if sheet is not None and not sheet.keys() <= blank.keys():
        raise ValueError("採点票がこの結果と一致しません")
    if not (out / "worksheet.json").exists():
        write(out / "worksheet.json", blank)
    graded = reviewed(run, sheet or {})
    report = aggregate(graded)
    write(out / "reviewed.json", graded)
    write(out / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--grades")
    args = parser.parse_args()
    process(read(args.input), args.out, read(args.grades) if args.grades else None)


if __name__ == "__main__":
    main()
