"""保存済みアダプターの対照推論専用経路。"""

from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from .common import digest, encode, prompt, read, render, write
from .engine import environment, load
from .experiment import generate
from .trial02 import release, shared_run

STEPS = {"trial02-a-ep3": 450, "trial02-b-ep3": 570}


def validate(before, config):
    meta = before["metadata"]
    run = shared_run(before, config)
    if (len(run["answers"]) != 168 or len(run["evaluation"]) != 84
            or meta["baseline_hash"] != digest(run["answers"])
            or meta["decoding"] != "greedy" or config != meta["config"]
            or config["generation"] != dict(do_sample=False, max_new_tokens=256,
                                             enable_thinking=False)):
        raise ValueError("保存済み回答または推論条件の不一致")
    return run


def prepare(root):
    before = read(root / "before.json")
    cfg = before["metadata"]["config"]
    validate(before, cfg)
    for name, step in STEPS.items():
        adapter = root / name / "adapter"
        if (read(adapter / "epoch.json") != dict(epoch=3, step=step)
                or read(adapter / "experiment.json") != cfg):
            raise ValueError(name)
    return before


def check_inputs(engine, run):
    hashes = {(x["id"], x["condition"]): x["prompt_hash"] for x in run["answers"]}
    for q in run["evaluation"]:
        for old, new in zip("AB", "CD"):
            messages = prompt(engine.config["system"], q["question"], new,
                              run["summary"], q.get("history", []), q.get("context"))
            tokens = encode(engine.tokenizer, render(engine.tokenizer, messages))
            if digest(tokens) != hashes[q["id"], old]:
                raise ValueError("入力トークンが不一致")


def infer(before, adapter, dest):
    engine = load(deepcopy(before["metadata"]["config"]), adapter)
    run = validate(before, engine.config)
    check_inputs(engine, run)
    run["metadata"]["adapter_epoch"] = read(adapter / "epoch.json")
    run["metadata"]["inference_environment"] = environment()
    generate(engine, run, "CD", dest)
    expected = {(q["id"], c) for q in run["evaluation"] for c in "ABCD"}
    if len(run["answers"]) != 336 or {
        (x["id"], x["condition"]) for x in run["answers"]
    } != expected:
        raise ValueError("回答の不足または重複")
    write(dest, run)


def main():
    root = Path("private")
    before = prepare(root)
    env = environment()
    meta = before["metadata"]
    for field in ("gpu", "cuda", "versions"):
        if env[field] != meta[field]:
            raise ValueError(f"環境差異 {field}: {env[field]} / {meta[field]}")
    with ZipFile("trial-02-epoch3-results.zip", "x", ZIP_DEFLATED) as archive:
        for name in STEPS:
            dest = Path("output") / name / "results.json"
            infer(before, root / name / "adapter", dest)
            release()
            archive.write(dest, name + "/results.json")
            print(name, "C・D 168件", flush=True)


if __name__ == "__main__":
    import unsloth

    main()
