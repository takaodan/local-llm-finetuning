"""学習・評価・デモで共有する入出力と会話形式。"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/step1_qlora.json"
SAMPLE = ROOT / "examples/synthetic_sample.json"
PREFIX = "訪問者の質問："
CONDITIONS = {
    "A": "学習前・資料なし",
    "B": "学習前・資料あり",
    "C": "学習後・資料なし",
    "D": "学習後・資料あり",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def records(path, key):
    path = Path(path)
    if path.suffix == ".json":
        rows = read(path)[key]
    else:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows:
        raise ValueError("空のデータです")
    return rows


def split_question(text):
    head, found, tail = text.rpartition(PREFIX)
    if found and (not head or head.endswith("\n")):
        return tail, head.removesuffix("\n")
    return text, ""


def normalize_history(history):
    if [x["role"] for x in history] != ["user", "assistant"] * (len(history) // 2):
        raise ValueError("履歴は利用者と回答の組で指定してください")
    normalized = []
    for item in history:
        text = item["content"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("履歴の発話が空です")
        if item["role"] == "user":
            q, doc = split_question(text)
            text = f"{doc}\n{PREFIX}{q}" if doc else (text if text.startswith(PREFIX) else PREFIX + text)
        normalized.append({"role": item["role"], "content": text})
    return normalized


def prompt(system, question, condition, summary="", history=(), context=None):
    if condition not in CONDITIONS or not question.strip() or not system.strip():
        raise ValueError("条件、質問、共通指示を確認してください")
    past = normalize_history(history)
    user = PREFIX + question
    if condition in "BD":
        document = context if context is not None else summary
        if not document.strip():
            raise ValueError("資料あり条件に資料がありません")
        user = document + "\n" + user
    return [{"role": "system", "content": system}, *past, {"role": "user", "content": user}]


def training_messages(record, system):
    messages = record["messages"]
    roles = [x["role"] for x in messages]
    if roles not in (
        ["system", "user", "assistant"],
        ["system", "user", "assistant", "user", "assistant"],
    ):
        raise ValueError("1往復または2往復の対話が必要です")
    if messages[0]["content"] != system or any(not x["content"].strip() for x in messages):
        raise ValueError("共通指示の不一致または空の発話")
    q, doc = split_question(messages[-2]["content"])
    return prompt(system, q, "B" if doc else "A", doc, messages[1:-2]) + [messages[-1]]


def memorization(rows, system):
    result = []
    for i, row in enumerate(rows, 1):
        messages = training_messages(row, system)
        q, _ = split_question(messages[-2]["content"])
        past = [
            {
                "role": m["role"],
                "content": split_question(m["content"])[0] if m["role"] == "user" else m["content"],
            }
            for m in messages[1:-2]
        ]
        key = f"same-{i:04}"
        result.append(
            dict(
                id=key,
                family_id=key,
                category="same",
                projects=[],
                fact_ids=[],
                question=q,
                history=past,
                answerable=row.get("answerable"),
                required_facts=[],
                forbidden_claims=[],
                reference_answer=messages[-1]["content"],
                group="same",
            )
        )
    return result


def render(tokenizer, messages, generation=True):
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=generation,
        enable_thinking=False,
    )


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def target_span(tokenizer, messages):
    prefix = render(tokenizer, messages[:-1], generation=True)
    full = render(tokenizer, messages, generation=False).rstrip("\n")
    answer = messages[-1]["content"].strip()
    if not full.startswith(prefix + answer) or len(full) <= len(prefix + answer):
        raise ValueError("最終回答またはターン終端記号の境界を分離できません")
    return prefix, full, full[len(prefix) :]


def masked(tokenizer, record, config):
    messages = training_messages(record, config["system"])
    prefix, full, _ = target_span(tokenizer, messages)
    # 生成時と同じ接頭辞を使い、最終回答とターン終端記号のみを損失対象に設定
    before = encode(tokenizer, prefix)
    ids = encode(tokenizer, full)
    if ids[: len(before)] != before or len(ids) <= len(before):
        raise ValueError("最終回答のトークン境界を分離できません")
    if len(ids) > config["max_seq_length"]:
        raise ValueError("学習系列長を超過。切り捨てずに停止")
    item = dict(
        input_ids=ids,
        attention_mask=[1] * len(ids),
        labels=[-100] * len(before) + ids[len(before) :],
    )
    inspect_mask(tokenizer, item, messages, display=False)
    return item


def inspect_mask(tokenizer, item, messages, display=True):
    prefix_text, _, expected_target = target_span(tokenizer, messages)
    prefix = encode(tokenizer, prefix_text)
    ids, labels, attention = (list(item[k]) for k in ("input_ids", "labels", "attention_mask"))
    size = sum(attention)
    if (
        attention != [1] * size + [0] * (len(ids) - size)
        or ids[: len(prefix)] != prefix
        or labels != [-100] * len(prefix) + ids[len(prefix) : size] + [-100] * (len(ids) - size)
    ):
        raise ValueError("履歴・質問・パディングのマスク不一致")
    target = tokenizer.decode(
        ids[len(prefix) : size], skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    if target != expected_target:
        raise ValueError("復号結果が最終回答＋終端記号と一致しません")
    if display:
        print("除外", tokenizer.decode(prefix), "損失対象", target, "パディング", len(ids) - size)
    return target


def pad(items, pad_id):
    width = max(len(x["input_ids"]) for x in items)
    return {
        key: [list(x[key]) + [value] * (width - len(x[key])) for x in items]
        for key, value in (("input_ids", pad_id), ("attention_mask", 0), ("labels", -100))
    }
