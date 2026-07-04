"""Stage 1: Supervised Fine-Tuning on preferred responses from HH-RLHF."""
import argparse
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer, SFTConfig


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def format_preferred(example: dict) -> dict:
    return {"text": example["chosen"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_cfg, data_cfg, sft_cfg = cfg["model"], cfg["data"], cfg["sft"]

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["base_model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["base_model"],
        torch_dtype=torch.bfloat16 if sft_cfg["bf16"] else torch.float32,
    )

    ds = load_dataset(data_cfg["dataset"], data_dir=data_cfg["subset"])
    train_ds = ds["train"].select(range(data_cfg["train_samples"]))
    eval_ds = ds["test"].select(range(data_cfg["eval_samples"]))

    train_ds = train_ds.map(format_preferred, remove_columns=train_ds.column_names)
    eval_ds = eval_ds.map(format_preferred, remove_columns=eval_ds.column_names)

    training_args = SFTConfig(
        output_dir=sft_cfg["output_dir"],
        num_train_epochs=sft_cfg["num_epochs"],
        per_device_train_batch_size=sft_cfg["batch_size"],
        per_device_eval_batch_size=sft_cfg["batch_size"],
        gradient_accumulation_steps=sft_cfg["gradient_accumulation_steps"],
        learning_rate=sft_cfg["learning_rate"],
        warmup_ratio=sft_cfg["warmup_ratio"],
        weight_decay=sft_cfg["weight_decay"],
        logging_steps=sft_cfg["logging_steps"],
        save_steps=sft_cfg["save_steps"],
        bf16=sft_cfg["bf16"],
        eval_strategy="steps",
        eval_steps=sft_cfg["save_steps"],
        max_seq_length=model_cfg["max_length"],
        seed=data_cfg["seed"],
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
    )

    trainer.train()
    trainer.save_model(sft_cfg["output_dir"])
    tokenizer.save_pretrained(sft_cfg["output_dir"])
    print(f"SFT model saved to {sft_cfg['output_dir']}")


if __name__ == "__main__":
    main()
