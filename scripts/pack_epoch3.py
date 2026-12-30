"""比較用の非公開入力と配布コードの分離。"""

import json
import sys
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from .common import ROOT, read, write
from .epoch3 import STEPS, validate


def build(results, out):
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with ZipFile(results / "trial-02.zip") as z:
        saved = [json.loads(z.read(name + "/results.json"))
                 for name in ("trial02-a", "trial02-b")]
    for r in saved:
        r["answers"] = [x for x in r["answers"] if x["condition"] in ("A", "B")]
        r.pop("loss", None)
        for field in ("training", "training_hash", "units_start", "units_end"):
            r["metadata"].pop(field, None)
        validate(r, r["metadata"]["config"])
    first, second = saved
    for field in ("answers", "evaluation", "summary"):
        if first[field] != second[field]:
            raise ValueError(field)
    cfg = first["metadata"]["config"]
    if cfg != second["metadata"]["config"]:
        raise ValueError("設定不一致")
    with ZipFile(results / "trial-02-epoch3.zip") as src, ZipFile(
            out / "private_epoch3.zip", "x", ZIP_DEFLATED) as dst:
        dst.writestr("private/before.json", json.dumps(first, ensure_ascii=False))
        for name, step in STEPS.items():
            base = name.removesuffix("-ep3") + "/epoch-3/adapter/"
            if (json.loads(src.read(base + "experiment.json")) != cfg
                    or json.loads(src.read(base + "epoch.json")) != dict(epoch=3, step=step)):
                raise ValueError(name)
            for file in ("experiment.json", "epoch.json", "adapter_config.json",
                         "adapter_model.safetensors"):
                dst.writestr(f"private/{name}/adapter/{file}", src.read(base + file))
    with ZipFile(out / "colab_code.zip", "x", ZIP_DEFLATED) as dst:
        for module in ("__init__", "common", "engine", "experiment", "score",
                       "charts", "trial02", "epoch3"):
            path = f"scripts/{module}.py"
            dst.write(ROOT / path, path)
    book = read(ROOT / "notebooks/epoch3_compare.ipynb")
    hashes = {p.name: sha256(p.read_bytes()).hexdigest()
              for p in (out / "private_epoch3.zip", out / "colab_code.zip")}
    book["cells"][1]["source"] = [f"EXPECTED = {hashes!r}\n"]
    write(out / "epoch3_compare.ipynb", book)


if __name__ == "__main__":
    import os

    os.umask(0o077)
    build(*map(Path, sys.argv[1:]))
