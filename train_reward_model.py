"""Stage 2: Train a reward model on preference pairs from HH-RLHF."""
import argparse

import torch
import yaml
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from trl import RewardTrainer, RewardConfig


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def preprocess(examples: dict, tokenizer, max_length: int) -> dict:
    tokenized_chosen = tokenizer(
        examples["chosen"], truncation=True, max_length=max_length, padding=False
    )
    tokenized_rejected = tokenizer(
        examples["rejected"], truncation=True, max_length=max_length, padding=False
    )
    return {
        "input_ids_chosen": tokenized_chosen["input_ids"],
        "attention_mask_chosen": tokenized_chosen["attention_mask"],
        "input_ids_rejected": tokenized_rejected["input_ids"],
        "attention_mask_rejected": tokenized_rejected["attention_mask"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_cfg, data_cfg, rm_cfg = cfg["model"], cfg["data"], cfg["reward_model"]

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["base_model"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        model_cfg["base_model"],
        num_labels=1,
        torch_dtype=torch.bfloat16 if rm_cfg["bf16"] else torch.float32,
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    ds = load_dataset(data_cfg["dataset"], data_dir=data_cfg["subset"])
    train_ds = ds["train"].select(range(data_cfg["train_samples"]))
    eval_ds = ds["test"].select(range(data_cfg["eval_samples"]))

    train_ds = train_ds.map(
        preprocess,
        fn_kwargs={"tokenizer": tokenizer, "max_length": model_cfg["max_length"]},
        remove_columns=train_ds.column_names,
        num_proc=4,
    )
    eval_ds = eval_ds.map(
        preprocess,
        fn_kwargs={"tokenizer": tokenizer, "max_length": model_cfg["max_length"]},
        remove_columns=eval_ds.column_names,
        num_proc=4,
    )

    training_args = RewardConfig(
        output_dir=rm_cfg["output_dir"],
        num_train_epochs=rm_cfg["num_epochs"],
        per_device_train_batch_size=rm_cfg["batch_size"],
        per_device_eval_batch_size=rm_cfg["batch_size"],
        gradient_accumulation_steps=rm_cfg["gradient_accumulation_steps"],
        learning_rate=rm_cfg["learning_rate"],
        warmup_ratio=rm_cfg["warmup_ratio"],
        weight_decay=rm_cfg["weight_decay"],
        logging_steps=rm_cfg["logging_steps"],
        save_steps=rm_cfg["save_steps"],
        bf16=rm_cfg["bf16"],
        eval_strategy="steps",
        eval_steps=rm_cfg["save_steps"],
        max_length=model_cfg["max_length"],
        seed=data_cfg["seed"],
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = RewardTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
    )

    trainer.train()
    trainer.save_model(rm_cfg["output_dir"])
    tokenizer.save_pretrained(rm_cfg["output_dir"])
    print(f"Reward model saved to {rm_cfg['output_dir']}")


if __name__ == "__main__":
    main()
