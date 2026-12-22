"""Train Qwen3 with LoRA GRPO on GSM8K."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, set_seed
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.grpo_trainer import GRPOTrainer

from llm_post_training_lab.experiment_runs import (
    RunLayout,
    base_model_metadata,
    get_git_state,
)
from llm_post_training_lab.metadata import (
    resolve_model_revision_info,
    sha256_file,
)
from llm_post_training_lab.objectives.rewards import gsm8k_grpo_reward
from llm_post_training_lab.tokenization import load_tokenizer
from llm_post_training_lab.utils.environment import collect_environment


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/grpo.yaml")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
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

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training run.")

    if not torch.cuda.is_bf16_supported() and training_config["bf16"]:
        raise RuntimeError("The selected GPU does not support BF16.")

    train_file = Path(dataset_config["train_file"])
    if not train_file.exists():
        raise FileNotFoundError(f"Training data not found: {train_file}")

    layout.ensure_dirs()
    layout.train_dir.mkdir(parents=True, exist_ok=True)
    config_snapshot = layout.snapshot_config(Path(args.config), "train")
    output_dir = str(layout.train_dir)

    set_seed(training_config.get("seed", 42))

    configured_revision = model_config.get("revision")
    revision_info = resolve_model_revision_info(
        model_config["id"], configured_revision, local_files_only=True
    )

    print(f"Loading tokenizer for {model_config['id']}...")
    tokenizer = load_tokenizer(model_config["id"], revision=configured_revision)
    tokenizer.padding_side = "left"

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model {model_config['id']}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_config["id"],
        dtype=getattr(torch, model_config["dtype"]),
        device_map=model_config.get("device_map", "auto"),
        revision=configured_revision,
        local_files_only=True,
    )

    model.config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    print(f"Loading dataset from {train_file}...")
    train_ds = load_dataset(
        "json",
        data_files=str(train_file),
        split="train",
    )

    required_columns = {"prompt", "answer", "source_index"}
    missing_columns = required_columns - set(train_ds.column_names)
    if missing_columns:
        raise ValueError(
            f"Training dataset is missing columns: {sorted(missing_columns)}"
        )

    max_samples = args.max_train_samples
    if max_samples is None:
        max_samples = dataset_config.get("max_samples", 0)

    if max_samples > 0:
        train_ds = train_ds.select(range(min(max_samples, len(train_ds))))

    if len(train_ds) == 0:
        raise ValueError("Training dataset is empty.")

    print(f"Training examples: {len(train_ds)}")

    peft_config = LoraConfig(
        r=lora_config["r"],
        lora_alpha=lora_config["lora_alpha"],
        lora_dropout=lora_config["lora_dropout"],
        bias=lora_config["bias"],
        task_type=lora_config["task_type"],
        target_modules=lora_config["target_modules"],
    )

    batch_size = training_config["per_device_train_batch_size"]
    gradient_accumulation_steps = training_config["gradient_accumulation_steps"]
    num_generations = training_config["num_generations"]

    steps_per_generation = training_config.get(
        "steps_per_generation",
        gradient_accumulation_steps,
    )

    generation_batch_size = batch_size * gradient_accumulation_steps

    if len(train_ds) < generation_batch_size:
        raise ValueError(
            f"Training dataset must contain at least {generation_batch_size} "
            f"examples, but got {len(train_ds)}."
        )

    if steps_per_generation != gradient_accumulation_steps:
        raise ValueError(
            "This experiment expects steps_per_generation to equal "
            "gradient_accumulation_steps."
        )

    if generation_batch_size % num_generations != 0:
        raise ValueError(
            "Generation batch size must be divisible by num_generations: "
            f"{generation_batch_size} % {num_generations} != 0"
        )

    training_args = GRPOConfig(
        output_dir=output_dir,
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        steps_per_generation=steps_per_generation,
        num_generations=num_generations,
        max_completion_length=training_config["max_completion_length"],
        learning_rate=training_config["learning_rate"],
        lr_scheduler_type=training_config["lr_scheduler_type"],
        warmup_steps=training_config["warmup_steps"],
        weight_decay=training_config["weight_decay"],
        max_grad_norm=training_config["max_grad_norm"],
        bf16=training_config["bf16"],
        fp16=training_config.get("fp16", False),
        activation_checkpointing=training_config["activation_checkpointing"],
        activation_checkpointing_kwargs=training_config[
            "activation_checkpointing_kwargs"
        ],
        temperature=training_config["temperature"],
        top_p=training_config["top_p"],
        repetition_penalty=training_config["repetition_penalty"],
        beta=training_config["beta"],
        epsilon=training_config["epsilon"],
        loss_type=training_config["loss_type"],
        scale_rewards=training_config["scale_rewards"],
        num_iterations=training_config["num_iterations"],
        use_vllm=training_config["use_vllm"],
        logging_steps=logging_config.get("logging_steps", 1),
        save_strategy=logging_config.get("save_strategy", "steps"),
        save_steps=logging_config.get("save_steps", 50),
        save_total_limit=logging_config.get("save_total_limit", 2),
        report_to=logging_config.get("report_to", "none"),
        seed=training_config.get("seed", 42),
        data_seed=training_config.get("data_seed", 42),
        remove_unused_columns=False,
        use_cache=False,
    )

    print("\nGRPO configuration:")
    print(f"  Per-device batch size: {batch_size}")
    print(f"  Gradient accumulation: {gradient_accumulation_steps}")
    print(f"  Steps per generation: {steps_per_generation}")
    print(f"  Generation batch size: {generation_batch_size}")
    print(f"  Number of generations: {num_generations}")
    print(f"  Maximum completion length: {training_config['max_completion_length']}")
    print(f"  Maximum training steps: {max_steps}")
    print(f"  Output directory: {output_dir}")

    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        reward_funcs=gsm8k_grpo_reward,
        peft_config=peft_config,
    )

    print("\nStarting GRPO training...")
    trainer.train()

    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    trainer.save_state()

    training_metadata = {
        "experiment_name": experiment["name"],
        "run_id": run_id,
        "model_id": model_config["id"],
        **revision_info.as_metadata(),
        "config_file": str(args.config),
        "dtype": model_config["dtype"],
        "seed": training_config.get("seed", 42),
        "datasets": {
            "train": {
                "path": str(train_file),
                "sha256": sha256_file(train_file),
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
        kind="grpo",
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
        kind="grpo",
        base_model_id=model_config["id"],
        description=experiment.get("description"),
    )

    print(f"\nModel and training state saved to: {layout.train_dir}")
    print(f"Run metadata saved to: {layout.metadata_path}")
    print(f"Training metadata saved to: {training_metadata_file}")


if __name__ == "__main__":
    main()
