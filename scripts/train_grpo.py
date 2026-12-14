"""Train Qwen3 with LoRA GRPO on GSM8K."""

import argparse
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, set_seed
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.grpo_trainer import GRPOTrainer

from llm_post_training_lab.objectives.rewards import gsm8k_grpo_reward
from scripts.sft_template import load_tokenizer


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/grpo.yaml")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    config = load_config(args.config)

    experiment = config["experiment"]
    model_config = config["model"]
    dataset_config = config["dataset"]
    training_config = config["training"]
    lora_config = config["lora"]
    logging_config = config.get("logging", {})

    output_dir = args.output_dir or experiment["output_dir"]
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

    set_seed(training_config.get("seed", 42))

    print(f"Loading tokenizer for {model_config['id']}...")
    tokenizer = load_tokenizer()
    tokenizer.padding_side = "left"

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model {model_config['id']}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_config["id"],
        dtype=getattr(torch, model_config["dtype"]),
        device_map=model_config.get("device_map", "auto"),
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
        activation_checkpointing=training_config["activation_checkpointing"],
        activation_checkpointing_kwargs={"use_reentrant": False},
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

    print(f"\nModel and training state saved to: {output_dir}")


if __name__ == "__main__":
    main()
