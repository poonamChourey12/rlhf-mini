"""Stage 3: DPO alignment using SFT model + preference data."""
import argparse

import torch
import yaml
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOTrainer, DPOConfig


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def format_dpo(example: dict) -> dict:
    chosen = example["chosen"]
    rejected = example["rejected"]
    prompt = ""
    if "\n\nAssistant:" in chosen:
        prompt_end = chosen.rfind("\n\nAssistant:") + len("\n\nAssistant:")
        prompt = chosen[:prompt_end]
        chosen = chosen[prompt_end:].strip()
        rejected = rejected[prompt_end:].strip()
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_cfg, data_cfg, dpo_cfg = cfg["model"], cfg["data"], cfg["dpo"]

    tokenizer = AutoTokenizer.from_pretrained(dpo_cfg["sft_model_path"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        dpo_cfg["sft_model_path"],
        torch_dtype=torch.bfloat16 if dpo_cfg["bf16"] else torch.float32,
    )
    ref_model = AutoModelForCausalLM.from_pretrained(
        dpo_cfg["sft_model_path"],
        torch_dtype=torch.bfloat16 if dpo_cfg["bf16"] else torch.float32,
    )

    ds = load_dataset(data_cfg["dataset"], data_dir=data_cfg["subset"])
    train_ds = ds["train"].select(range(data_cfg["train_samples"]))
    eval_ds = ds["test"].select(range(data_cfg["eval_samples"]))

    train_ds = train_ds.map(format_dpo, remove_columns=train_ds.column_names)
    eval_ds = eval_ds.map(format_dpo, remove_columns=eval_ds.column_names)

    training_args = DPOConfig(
        output_dir=dpo_cfg["output_dir"],
        num_train_epochs=dpo_cfg["num_epochs"],
        per_device_train_batch_size=dpo_cfg["batch_size"],
        per_device_eval_batch_size=dpo_cfg["batch_size"],
        gradient_accumulation_steps=dpo_cfg["gradient_accumulation_steps"],
        learning_rate=dpo_cfg["learning_rate"],
        beta=dpo_cfg["beta"],
        warmup_ratio=dpo_cfg["warmup_ratio"],
        weight_decay=dpo_cfg["weight_decay"],
        logging_steps=dpo_cfg["logging_steps"],
        save_steps=dpo_cfg["save_steps"],
        bf16=dpo_cfg["bf16"],
        eval_strategy="steps",
        eval_steps=dpo_cfg["save_steps"],
        max_length=model_cfg["max_length"],
        max_prompt_length=model_cfg["max_length"] // 2,
        seed=data_cfg["seed"],
        report_to="none",
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
    )

    trainer.train()
    trainer.save_model(dpo_cfg["output_dir"])
    tokenizer.save_pretrained(dpo_cfg["output_dir"])
    print(f"DPO-aligned model saved to {dpo_cfg['output_dir']}")


if __name__ == "__main__":
    main()
