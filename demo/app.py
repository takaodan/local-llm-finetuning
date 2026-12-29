"""保存結果の再生と、評価に記録しないライブ比較。"""

import argparse
from html import escape
from pathlib import Path

from scripts.common import CONDITIONS, CONFIG, SAMPLE, read

STYLE = """
<style>
.compare {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}
.compare article {background:#ffffff !important;border:1px solid #cbd5e1;border-radius:16px;
  color:#0f172a !important;overflow:hidden;box-shadow:0 3px 10px #162f4214}
.compare article :is(header,section,footer,details) {color:#0f172a !important}
.compare header {display:flex;align-items:center;gap:10px;padding:16px 18px;
  background:#eef3f8 !important;font-weight:600}
.compare .trained {border-color:#86d3c4}
.compare .trained header {background:#dcf5ec !important}
.compare b {background:#385670 !important;color:#ffffff !important;
  padding:6px 11px;border-radius:9px}
.compare .trained b {background:#0f6b5d !important;color:#ffffff !important}
.compare section {padding:18px;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.8}
.compare .answer {font-size:17px;min-height:155px}
.compare footer {margin:0 18px;padding:14px 0;border-top:1px solid #dde6ea;
  color:#334155 !important;font-size:14px;line-height:1.7;overflow-wrap:anywhere}
.compare details {margin:0 18px 18px;font-size:14px}
.compare summary {cursor:pointer;color:#0f5c54 !important;font-weight:600}
.compare .source {padding:10px 0;color:#1e293b !important;font-size:13px}
.dark .compare article {background:#16202c !important;border-color:#2c3d50;
  color:#f1f5f9 !important;box-shadow:0 4px 14px #00000040}
.dark .compare .trained {border-color:#1f7a6c}
.dark .compare article :is(header,section,details) {color:#f1f5f9 !important}
.dark .compare header {background:#1f2d3d !important}
.dark .compare .trained header {background:#123833 !important}
.dark .compare b {background:#476a8a !important;color:#ffffff !important}
.dark .compare .trained b {background:#138472 !important;color:#ffffff !important}
.dark .compare footer {border-top-color:#2c3d50;color:#cbd5e1 !important}
.dark .compare summary {color:#5eead4 !important}
.dark .compare .source {color:#e2e8f0 !important}
@media(max-width:990px){.compare{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:540px){.compare{grid-template-columns:1fr}}
</style>
"""


def choices(run):
    return [(f"{q['id']}　{q['question']}", q["id"]) for q in run["evaluation"]]


def replay(run, key, trial="greedy"):
    question = next(q for q in run["evaluation"] if q["id"] == key)
    answers = {
        r["condition"]: r
        for r in run["answers"]
        if r["id"] == key and str(r.get("seed", "greedy")) == trial
    }
    docs = question.get("context") or run["summary"]
    return [(c, answers.get(c), docs if c in "BD" else "資料なし") for c in CONDITIONS]


def cards(results):
    html = [STYLE, '<div class="compare">']
    for c, row, source in results:
        text = row["text"] if row else ""
        grade = (row or {}).get("grade", {})
        memo = "未採点" if row else "未測定"
        if grade.get("confirmed") is True:
            memo = ("正答" if grade["correct"] else "誤答") + "　" + grade.get("note", "")
        if row and row.get("truncated"):
            memo += "　出力上限"
        style = "trained" if c in "CD" else "base"
        html.append(
            f'<article class="{style}"><header><b>{c}</b>{CONDITIONS[c]}</header>'
            f'<section class="answer">{escape(text or ("空回答" if row else "—"))}</section>'
            f"<footer>{len(text)}文字　{escape(memo)}</footer>"
            f"<details><summary>参照根拠 · {'資料あり' if c in 'BD' else '資料なし'}</summary>"
            f'<section class="source">{escape(source)}</section></details></article>'
        )
    return "".join(html) + "</div>"


def build(run, engine=None):
    import gradio as gr

    live = engine is not None
    mode = "ライブ生成" if live else "保存済み結果の再生"
    if run.get("synthetic"):
        mode += "　／　架空サンプル"
    with gr.Blocks(title="回答比較 | 4条件") as app:
        gr.Markdown(f"### {mode}\n# 学習と資料で、回答はどう変わる？")
        gr.Markdown(
            "A → C は資料なし、B → D は資料ありの学習前後です。 自由入力は評価集計に加えません。"
        )
        if live:

            def respond(text):
                q = dict(id="live", question=text)
                return cards(
                    [
                        (
                            c,
                            engine.answer(q, c, run["summary"]),
                            run["summary"] if c in "BD" else "資料なし",
                        )
                        for c in CONDITIONS
                    ]
                )

            question = gr.Textbox(label="比較する質問", lines=2)
            button = gr.Button("4条件を順に生成", variant="primary")
            result = gr.HTML()
            button.click(respond, question, result, concurrency_limit=1)
        else:
            options = choices(run)
            trials = sorted({str(x.get("seed", "greedy")) for x in run["answers"]}) or ["greedy"]

            def show(key, trial):
                q = next(x for x in run["evaluation"] if x["id"] == key)
                history = "\n".join(f"{m['role']}　{m['content']}" for m in q.get("history", []))
                return history or "なし", cards(replay(run, key, trial))

            initial, content = show(options[0][1], trials[0])
            with gr.Row():
                selected = gr.Dropdown(options, value=options[0][1], label="質問", scale=5)
                seed = gr.Dropdown(trials, value=trials[0], label="試行")
            history = gr.Textbox(value=initial, label="固定履歴", interactive=False)
            result = gr.HTML(value=content)
            for control in (selected, seed):
                control.change(show, [selected, seed], [history, result])
    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=SAMPLE)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--model")
    parser.add_argument("--adapter")
    parser.add_argument("--summary")
    args = parser.parse_args()
    engine = None
    if args.model or args.adapter:
        if not (args.model and args.adapter and args.summary):
            parser.error("ライブには --model --adapter --summary が必要です")
        from scripts.engine import load

        run = {"summary": Path(args.summary).read_text(encoding="utf-8").strip()}
        cfg = read(args.config)
        cfg["model"] = args.model
        engine = load(cfg, args.adapter)
    else:
        run = read(args.results)
    build(run, engine).launch(share=False)


if __name__ == "__main__":
    main()
