"""GPU依存は実行時のみ読み込み。"""

import importlib.metadata
import platform
import time
from contextlib import nullcontext
from pathlib import Path

from .common import digest, encode, masked, pad, prompt, render, write


def versions():
    result = {"python": platform.python_version()}
    for name in (
        "torch",
        "transformers",
        "trl",
        "peft",
        "unsloth",
        "bitsandbytes",
        "accelerate",
        "datasets",
        "huggingface-hub",
        "gradio",
    ):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def environment():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPUが必要です")
    free, total = torch.cuda.mem_get_info()
    return dict(
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        free_bytes=free,
        total_bytes=total,
        versions=versions(),
    )


def start():
    import torch

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()


def elapsed(begin):
    import torch

    torch.cuda.synchronize()
    return dict(
        seconds=time.perf_counter() - begin, peak_vram_bytes=torch.cuda.max_memory_allocated()
    )


def training_options(cfg, config_class, size):
    import inspect
    import math

    options = dict(cfg["training"])
    # 比率引数を持たない版向けに単一GPUの更新数へ換算
    if "warmup_ratio" in options and "warmup_ratio" not in inspect.signature(config_class).parameters:
        batch = options["gradient_accumulation_steps"] * options["per_device_train_batch_size"]
        updates = math.ceil(size / batch) * options["num_train_epochs"]
        options["warmup_steps"] = math.ceil(updates * options.pop("warmup_ratio"))
    return options


def language_targets(model, names):
    import torch

    # 画像・音声タワーの特殊線形層を除外し、言語モデルの対象線形層のみ抽出
    blocked = {
        "vision_tower",
        "audio_tower",
        "multi_modal_projector",
        "embed_vision",
        "embed_audio",
    }
    target_set = set(names)
    matched = [
        key
        for key, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear)
        and key.rsplit(".", 1)[-1] in target_set
        and not blocked.intersection(key.split("."))
    ]
    if not matched:
        raise ValueError("LoRA対象の言語線形層が見つかりません")
    return matched


def load(config, adapter=None):
    from .common import read

    backend = config["backend"]
    if adapter:
        saved = read(Path(adapter) / "experiment.json")
        if backend == "auto":
            backend = saved["backend"]
        if backend != saved["backend"] or config["system"] != saved["system"]:
            raise ValueError("学習時と同じバックエンドと共通指示を指定してください")
    fast = None
    if backend in ("auto", "unsloth"):
        try:
            from unsloth import FastModel

            fast = FastModel
        except (ImportError, RuntimeError, NotImplementedError):
            if backend == "unsloth":
                raise
    import torch
    from huggingface_hub import model_info
    from peft import (
        LoraConfig,
        PeftModel,
        get_peft_model,
        prepare_model_for_kbit_training,
    )
    from transformers import AutoTokenizer, BitsAndBytesConfig, set_seed

    if adapter:
        if config["model"] != saved["model"]:
            raise ValueError("アダプターのベースモデルが異なります")
        if config["revision"] not in ("main", saved["revision"]):
            raise ValueError("アダプターのリビジョンが異なります")
        config["revision"] = saved["revision"]
    if config["generation"]["enable_thinking"] or not config["load_in_4bit"]:
        raise ValueError("この実験はThinking無効・4bit専用です")
    set_seed(config["seed"])
    name = config["model"]
    revision = model_info(name, revision=config["revision"]).sha
    config["revision"] = revision
    config["backend"] = "unsloth" if fast else "standard"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if fast:
        model, processor = fast.from_pretrained(
            model_name=name,
            revision=revision,
            max_seq_length=config["max_seq_length"],
            load_in_4bit=True,
            dtype=dtype,
            use_exact_model_name=True,
        )
        tokenizer = getattr(processor, "tokenizer", processor)
        if not getattr(tokenizer, "chat_template", None):
            tokenizer.chat_template = processor.chat_template
    else:
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
        )

        model_cfg = AutoConfig.from_pretrained(name, revision=revision)
        loader = (
            AutoModelForImageTextToText
            if hasattr(model_cfg, "text_config")
            else AutoModelForCausalLM
        )
        model = loader.from_pretrained(
            name, revision=revision, quantization_config=quant, device_map={"": 0}, dtype=dtype
        )
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    if not tokenizer.chat_template:
        raise ValueError("モデルのチャットテンプレートが必要です")
    config["template_hash"] = digest(tokenizer.chat_template)
    if adapter and config["template_hash"] != saved["template_hash"]:
        raise ValueError("テンプレートが学習時と異なります")
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter))
    elif fast:
        model = fast.get_peft_model(
            model,
            finetune_vision_layers=False,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=True,
            target_modules=config["target_modules"],
            r=config["r"],
            lora_alpha=config["lora_alpha"],
            lora_dropout=0,
            bias="none",
            random_state=config["seed"],
            use_gradient_checkpointing="unsloth",
        )
    else:
        model = prepare_model_for_kbit_training(model)
        lora = LoraConfig(
            task_type="CAUSAL_LM",
            r=config["r"],
            lora_alpha=config["lora_alpha"],
            target_modules=language_targets(model, config["target_modules"]),
            lora_dropout=0,
            bias="none",
        )
        model = get_peft_model(model, lora)
    return Engine(model, tokenizer, config, fast)


class Engine:
    def __init__(self, model, tokenizer, config, fast):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.fast = fast
        # 学習器による終了IDの変更を避け、ターン終端でも停止
        eos = model.generation_config.eos_token_id
        stops = eos if isinstance(eos, list) else [eos]
        turn_end = tokenizer.get_vocab().get("<turn|>")
        self.stops = sorted({v for v in [*stops, turn_end] if v is not None})

    def answer(self, question, condition, summary, seed=None):
        import torch
        from transformers import set_seed

        cfg = self.config
        messages = prompt(
            cfg["system"],
            question["question"],
            condition,
            summary,
            question.get("history", []),
            question.get("context"),
        )
        tokens = encode(self.tokenizer, render(self.tokenizer, messages))
        gen = dict(cfg["generation"])
        gen.pop("enable_thinking")
        gen["eos_token_id"] = self.stops
        gen["pad_token_id"] = self.tokenizer.pad_token_id
        gen["do_sample"] = seed is not None
        if seed is not None:
            set_seed(seed)
            gen["temperature"] = cfg["variation"]["temperature"]
            gen.update(top_p=1.0, top_k=0)
        if len(tokens) + gen["max_new_tokens"] > cfg["max_seq_length"]:
            raise ValueError("入力と生成枠が系列長を超過。全条件の資料を再確認してください")
        if self.fast:
            self.fast.for_inference(self.model)
        self.model.eval()
        begin = start()
        ids = torch.tensor([tokens], device=self.model.device)
        toggle = self.model.disable_adapter() if condition in "AB" else nullcontext()
        with torch.inference_mode(), toggle:
            output = self.model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True, **gen
            )[0, len(tokens) :].tolist()
        return dict(
            id=question["id"],
            condition=condition,
            text=self.tokenizer.decode(output, skip_special_tokens=True).strip(),
            truncated=len(output) == gen["max_new_tokens"] and output[-1] not in self.stops,
            input_tokens=len(tokens),
            output_tokens=len(output),
            prompt_hash=digest(tokens),
            **({"seed": seed} if seed is not None else {}),
            **elapsed(begin),
        )

    def train(self, rows, out, resume=None, steps=-1):
        import torch
        from datasets import Dataset
        from trl import SFTConfig, SFTTrainer

        cfg = self.config
        out = Path(out)
        samples = [masked(self.tokenizer, row, cfg) for row in rows]
        if not samples:
            raise ValueError("学習データが空です")
        signature = digest([cfg, rows, steps])
        if resume:
            from .common import read

            if read(Path(resume).parent / "training.json")["signature"] != signature:
                raise ValueError("再開元とデータまたは設定が異なります")
        write(out / "training.json", dict(signature=signature, config=cfg, size=len(rows)))
        if self.fast:
            self.fast.for_training(self.model)
        self.model.train()
        self.model.config.use_cache = False
        bf16 = torch.cuda.is_bf16_supported()
        # スケジューラとウォームアップを含む学習設定の引き渡し
        training = training_options(cfg, SFTConfig, len(rows))
        args = SFTConfig(
            output_dir=str(out),
            **training,
            seed=cfg["seed"],
            data_seed=cfg["seed"],
            bf16=bf16,
            fp16=not bf16,
            max_steps=steps,
            logging_steps=1,
            save_strategy="epoch",
            save_total_limit=2,
            save_only_model=False,
            report_to="none",
            gradient_checkpointing=True,
            packing=False,
            max_length=cfg["max_seq_length"],
            dataset_kwargs={"skip_prepare_dataset": True},
            remove_unused_columns=False,
            prediction_loss_only=True,
        )

        def collate(items):
            batch = pad(items, self.tokenizer.pad_token_id)
            return {k: torch.tensor(v, dtype=torch.long) for k, v in batch.items()}

        # 再開時は今回の実行で損失へ渡した分だけ集計
        totals = {"input_tokens": 0, "loss_tokens": 0}

        class CountingTrainer(SFTTrainer):
            def compute_loss(self, model, inputs, **kwargs):
                totals["input_tokens"] += int(inputs["attention_mask"].sum())
                totals["loss_tokens"] += int((inputs["labels"] != -100).sum())
                return super().compute_loss(model, inputs, **kwargs)

        trainer = CountingTrainer(
            model=self.model,
            args=args,
            processing_class=self.tokenizer,
            train_dataset=Dataset.from_list(samples),
            data_collator=collate,
        )
        if cfg.get("keep_epoch"):
            from transformers import TrainerCallback

            class KeepEpoch(TrainerCallback):
                def on_epoch_end(self, args, state, control, **kwargs):
                    if state.is_world_process_zero and abs(state.epoch - cfg["keep_epoch"]) < 1e-6:
                        folder = out / f"epoch-{cfg['keep_epoch']}" / "adapter"
                        kwargs["model"].save_pretrained(folder)
                        write(folder / "experiment.json", cfg)
                        write(folder / "epoch.json", {"epoch": state.epoch, "step": state.global_step})

            trainer.add_callback(KeepEpoch())
        begin = start()
        result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        stats = dict(
            **elapsed(begin),
            **totals,
            steps=result.global_step,
            size=len(rows),
            epoch=trainer.state.epoch,
            resumed=bool(resume),
            loss=[x for x in trainer.state.log_history if "loss" in x],
        )
        self.model.save_pretrained(out / "adapter")
        write(out / "adapter" / "experiment.json", cfg)
        write(out / "metrics.json", stats)
        return stats
