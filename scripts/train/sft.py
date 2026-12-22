import argparse
import json
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, set_seed
from trl.trainer.sft_config import SFTConfig
from trl.trainer.sft_trainer import SFTTrainer

from llm_post_training_lab.experiment_runs import (
    RunLayout,
    base_model_metadata,
    get_git_state,
)
from llm_post_training_lab.metadata import (
    resolve_model_revision_info,
    sha256_file,
)
from llm_post_training_lab.tokenization import load_tokenizer
from llm_post_training_lab.utils.environment import collect_environment


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/sft.yaml")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)

    experiment = config["experiment"]
    model_config = config["model"]
    dataset_config = config["dataset"]
    training_config = config["training"]
    lora_config = config["lora"]
    logging_config = config.get("logging", {})

    run_id = args.run_id or experiment.get("run_id")
    if not run_id:
        raise ValueError(
            "experiment.run_id must be set in the config or provided with --run-id"
        )
    project_root = Path(__file__).resolve().parents[2]
    layout = RunLayout.from_project_root(project_root, run_id)
    if layout.metadata_path.exists() or (
        layout.train_dir.exists() and any(layout.train_dir.iterdir())
    ):
        raise FileExistsError(
            f"Run {run_id!r} already has training outputs or metadata under "
            f"{layout.run_dir}. Create a new run_id instead of overwriting it."
        )
    max_steps = (
        args.max_steps if args.max_steps is not None else training_config["max_steps"]
    )
    max_train_samples = (
        args.max_train_samples
        if args.max_train_samples is not None
        else dataset_config.get("max_train_samples", 0)
    )
    max_eval_samples = (
        args.max_eval_samples
        if args.max_eval_samples is not None
        else dataset_config.get("max_eval_samples", 0)
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training run")

    if not torch.cuda.is_bf16_supported() and training_config["bf16"]:
        raise RuntimeError("The selected GPU does not support BF16")

    train_file = Path(dataset_config["train_file"])
    eval_file = Path(dataset_config["eval_file"])
    if not train_file.exists():
        raise FileNotFoundError(f"Training data not found: {train_file}")
    if not eval_file.exists():
        raise FileNotFoundError(f"Validation data not found: {eval_file}")

    layout.ensure_dirs()
    layout.train_dir.mkdir(parents=True, exist_ok=True)
    config_snapshot = layout.snapshot_config(Path(args.config), "train")
    output_dir = str(layout.train_dir)

    seed = training_config.get("seed", 42)
    set_seed(seed)

    configured_revision = model_config.get("revision")
    revision_info = resolve_model_revision_info(
        model_config["id"], configured_revision, local_files_only=True
    )

    tokenizer = load_tokenizer(model_config["id"], revision=configured_revision)

    model = AutoModelForCausalLM.from_pretrained(
        model_config["id"],
        dtype=getattr(torch, model_config["dtype"]),
        device_map=model_config.get("device_map", "auto"),
        revision=configured_revision,
        local_files_only=True,
    )
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    data = load_dataset(
        "json",
        data_files={
            "train": str(train_file),
            "validation": str(eval_file),
        },
    )

    train_ds = data["train"]
    eval_ds = data["validation"]

    if max_train_samples > 0:
        train_ds = train_ds.select(range(min(max_train_samples, len(train_ds))))
    if max_eval_samples > 0:
        eval_ds = eval_ds.select(range(min(max_eval_samples, len(eval_ds))))

    if len(train_ds) == 0:
        raise ValueError("Training dataset is empty")
    if len(eval_ds) == 0:
        raise ValueError("Validation dataset is empty")

    peft_config = LoraConfig(
        r=lora_config["r"],
        lora_alpha=lora_config["lora_alpha"],
        lora_dropout=lora_config["lora_dropout"],
        bias=lora_config["bias"],
        task_type=lora_config["task_type"],
        target_modules=lora_config["target_modules"],
    )

    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=training_config["num_train_epochs"],
        max_steps=max_steps,
        per_device_train_batch_size=training_config["per_device_train_batch_size"],
        per_device_eval_batch_size=training_config["per_device_eval_batch_size"],
        gradient_accumulation_steps=training_config["gradient_accumulation_steps"],
        learning_rate=training_config["learning_rate"],
        lr_scheduler_type=training_config["lr_scheduler_type"],
        warmup_steps=training_config["warmup_steps"],
        weight_decay=training_config["weight_decay"],
        max_length=training_config["max_length"],
        assistant_only_loss=training_config["assistant_only_loss"],
        packing=training_config["packing"],
        fp16=training_config.get("fp16", False),
        bf16=training_config["bf16"],
        activation_checkpointing=training_config["activation_checkpointing"],
        activation_checkpointing_kwargs=training_config[
            "activation_checkpointing_kwargs"
        ],
        eval_strategy=training_config["eval_strategy"],
        eval_steps=training_config["eval_steps"],
        save_strategy=logging_config["save_strategy"],
        save_steps=logging_config["save_steps"],
        save_total_limit=logging_config["save_total_limit"],
        logging_steps=logging_config["logging_steps"],
        report_to=logging_config["report_to"],
        seed=seed,
        data_seed=training_config.get("data_seed", 42),
    )

    print("\nSFT configuration:")
    print(f"  Config: {args.config}")
    print(f"  Training data: {train_file}")
    print(f"  Validation data: {eval_file}")
    print(f"  Training examples: {len(train_ds)}")
    print(f"  Validation examples: {len(eval_ds)}")
    print(f"  Maximum training steps: {max_steps}")
    print(f"  Output directory: {output_dir}")

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    training_metadata = {
        "experiment_name": experiment["name"],
        "run_id": run_id,
        "model_id": model_config["id"],
        **revision_info.as_metadata(),
        "config_file": str(args.config),
        "dtype": model_config["dtype"],
        "seed": seed,
        "datasets": {
            "train": {
                "path": str(train_file),
                "sha256": sha256_file(train_file),
                "sha256_source": "runtime_training_start",
            },
            "validation": {
                "path": str(eval_file),
                "sha256": sha256_file(eval_file),
                "sha256_source": "runtime_training_start",
            },
        },
        "output_dir": layout.train_dir.relative_to(project_root).as_posix(),
    }
    training_metadata_file = layout.train_dir / "training_metadata.json"
    training_metadata_file.write_text(
        json.dumps(training_metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    adapter_path = layout.train_dir / "adapter_model.safetensors"
    if not adapter_path.is_file():
        raise FileNotFoundError(f"Saved adapter not found: {adapter_path}")

    metadata = layout.create_metadata(
        kind="sft",
        base_model=base_model_metadata(model_config["id"], revision_info),
        environment=collect_environment(),
        git=get_git_state(project_root),
        configs=[config_snapshot],
        adapter={
            "path": adapter_path.relative_to(layout.run_dir).as_posix(),
            "sha256": sha256_file(adapter_path),
        },
        evaluation={"tasks": []},
    )
    layout.collect_artifacts(metadata, layout.train_dir)
    layout.write_metadata(metadata)
    layout.write_summary(metadata)
    layout.ensure_readme_stub(
        kind="sft",
        base_model_id=model_config["id"],
        description=experiment.get("description"),
    )

    print(f"Model saved to: {layout.train_dir}")
    print(f"Run metadata saved to: {layout.metadata_path}")
    print(f"Training metadata saved to: {training_metadata_file}")


if __name__ == "__main__":
    main()
