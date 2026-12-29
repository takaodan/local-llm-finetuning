"""保存済み集計から外部依存なしでSVGを生成。"""

import argparse
from html import escape
from pathlib import Path

from .common import CONDITIONS, read

COLORS = ["#146c64", "#ba452e", "#516c88"]


def label(x, y, value, size=15, color="#203344"):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{escape(str(value))}</text>'


def save(path, title, subtitle, body, height=460, width=1040):
    path.parent.mkdir(parents=True, exist_ok=True)
    svg = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            'font-family="sans-serif">'
        ),
        '<rect width="100%" height="100%" fill="#f7fafb"/>',
        label(32, 43, title, 24),
        label(32, 74, subtitle, 14),
        *body,
        "</svg>",
    ]
    path.write_text("\n".join(svg), encoding="utf-8")


def bar(x, y, width, color):
    return f'<rect x="{x}" y="{y}" width="{width:.2f}" height="16" fill="{color}" rx="3"/>'


def comparison(out, result, subtitle):
    body = []
    for i, (c, title) in enumerate(CONDITIONS.items()):
        y = 112 + i * 96
        metrics = result["metrics"][c]
        body.append(
            label(32, y, f"{c}  {title}　回答可能性未分類 {metrics['unknown_answerability']}")
        )
        for j, (name, key) in enumerate([("事実正答率", "accuracy"), ("捏造率", "unsupported")]):
            stat = metrics[key]
            value = stat["rate"]
            desc = "未確定" if value is None else f"{value:.1%}"
            desc += f"　{stat['numerator']}/{stat['denominator']}　未採点 {stat['pending']}"
            top = y + 10 + j * 25
            body.extend(
                [
                    label(32, top + 14, name),
                    bar(150, top, 500, "#dae4e9"),
                    bar(150, top, 500 * (value or 0), COLORS[j]),
                    label(675, top + 14, desc),
                ]
            )
    save(out / "rates.svg", "正答と根拠のない主張", subtitle, body, 490)
    body = []
    for i, (pair, values) in enumerate(result["pairs"].items()):
        y = 122 + i * 105
        n = sum(values[k] for k in ("improved", "unchanged", "worsened"))
        body.append(label(32, y, f"{pair}　採点済み {n}　未採点 {values['pending']}"))
        x = 32
        for j, (k, title) in enumerate(
            [("improved", "改善"), ("unchanged", "不変"), ("worsened", "悪化")]
        ):
            width = 930 * values[k] / max(1, n)
            color = COLORS[[0, 2, 1][j]]
            body.extend(
                [
                    bar(x, y + 14, width, color),
                    label(32 + j * 225, y + 58, f"{title} {values[k]}", color=color),
                ]
            )
            x += width
    save(out / "pairs.svg", "同一問題の変化  ／  C−A 資料なし・D−B 資料あり", subtitle, body, 325)


def curve(path, title, subtitle, points):
    if not points:
        save(path, title, subtitle, [label(32, 150, "記録なし")], 210)
        return
    width = max(1040, 120 * len(points) + 120)
    scale = max([value or 0 for _, value, _ in points]) or 1
    if path.name == "development.svg":
        scale = 1
    body = []
    for fraction in (0, 0.5, 1):
        y = 310 - 185 * fraction
        body.append(f'<line x1="55" y1="{y}" x2="{width - 50}" y2="{y}" stroke="#cedbe1"/>')
        body.append(label(8, y + 4, f"{scale * fraction:.2f}", 12))
    last = None
    for j, (name, value, desc) in enumerate(points):
        x = 60 + j * (width - 180) / max(1, len(points) - 1)
        body.extend([label(x, 354, name, 13), label(x, 378, desc, 12)])
        if value is None:
            last = None
            continue
        y = 310 - value / scale * 185
        if last:
            body.append(
                f'<line x1="{last[0]}" y1="{last[1]}" x2="{x}" y2="{y}" '
                'stroke="#146c64" stroke-width="3"/>'
            )
        body.append(f'<circle cx="{x}" cy="{y}" r="5" fill="#146c64"/>')
        body.append(label(x, y - 13, f"{value:.3f}"))
        last = x, y
    save(path, title, subtitle, body, 410, width)


def draw(report, out, previous=()):
    out = Path(out)
    prefix = "架空例" if report["synthetic"] else "実験記録"
    mode = report["metadata"].get("decoding", "greedy")
    for trial, groups in report["trials"].items():
        for name, result in groups.items():
            if not all(s.replace("_", "").replace("-", "").isalnum() for s in (trial, name)):
                raise ValueError("無効な系列名")
            subtitle = f"{prefix} ／ {mode} ／ {trial} ／ {name} ／ 全{result['total']}問"
            comparison(out / trial / name, result, subtitle)
    loss = report["loss"]
    train = report["metadata"].get("training", {})
    curve(
        out / "loss.svg",
        "学習損失と更新ステップ",
        f"{prefix} ／ 学習 {train.get('size', '不明')}件 ／ 記録 {len(loss)}点 ／ 採点対象外",
        [(f"step {p['step']}", p["loss"], "") for p in loss],
    )
    points = []
    for item in [*previous, report]:
        if item["synthetic"] != report["synthetic"]:
            raise ValueError("架空データと実験記録は混合できません")
        for p in item["development"]:
            points.append(
                (
                    f"{p['size']}件 E{p['epoch']}",
                    p["correct"] / p["graded"] if p["graded"] else None,
                    f"{p['correct']}/{p['graded']} 未採点{p['pending']}",
                )
            )
        dev = item["trials"].get("greedy", {}).get("development")
        training = item["metadata"].get("training")
        if dev and training and not item["development"]:
            a = dev["metrics"]["C"]["accuracy"]
            points.append(
                (
                    f"{training['size']}件 E{training['epoch']:.2f}",
                    a["rate"],
                    f"{a['numerator']}/{a['denominator']} 未採点{a['pending']}",
                )
            )
    curve(
        out / "development.svg",
        "データ件数・epoch別の開発正答率（0〜1）",
        f"{prefix} ／ C 学習後・資料なし ／ 貪欲復号 ／ 入力順",
        points,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--previous", nargs="*", default=[])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    draw(read(args.input), args.out, [read(p) for p in args.previous])
