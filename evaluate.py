"""Stage 4: Win-rate evaluation of base vs SFT vs DPO models."""
import argparse
import json
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForSequenceClassification


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_generator(model_path: str, device: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16
    ).to(device)
    model.eval()
    return model, tokenizer


def load_reward_model(model_path: str, device: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, num_labels=1
    ).to(device)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def generate(model, tokenizer, prompt: str, max_new_tokens: int, temperature: float, device: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=True,
        pad_token_id=tokenizer.pad_token_id,
    )
    generated = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


@torch.no_grad()
def score(reward_model, tokenizer, prompt: str, response: str, device: str) -> float:
    text = prompt + response
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(device)
    outputs = reward_model(**inputs)
    return outputs.logits[0].item()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    eval_cfg = cfg["evaluate"]
    data_cfg = cfg["data"]
    rm_cfg = cfg["reward_model"]

    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds = load_dataset(data_cfg["dataset"], data_dir=data_cfg["subset"])
    eval_ds = ds["test"].select(range(eval_cfg["num_prompts"]))
    prompts = []
    for ex in eval_ds:
        text = ex["chosen"]
        if "\n\nAssistant:" in text:
            prompts.append(text[:text.rfind("\n\nAssistant:") + len("\n\nAssistant:")])

    print("Loading reward model for scoring...")
    reward_model, rm_tokenizer = load_reward_model(rm_cfg["output_dir"], device)

    results = {"base": [], "sft": [], "dpo": []}
    model_paths = {
        "base": eval_cfg["base_model_path"],
        "sft": eval_cfg["sft_model_path"],
        "dpo": eval_cfg["dpo_model_path"],
    }

    for name, path in model_paths.items():
        print(f"\nEvaluating {name} ({path})")
        gen_model, gen_tokenizer = load_generator(path, device)
        for prompt in tqdm(prompts, desc=name):
            response = generate(
                gen_model, gen_tokenizer, prompt,
                eval_cfg["max_new_tokens"], eval_cfg["temperature"], device,
            )
            reward = score(reward_model, rm_tokenizer, prompt, response, device)
            results[name].append({"prompt": prompt, "response": response, "reward": reward})
        del gen_model, gen_tokenizer
        torch.cuda.empty_cache() if device == "cuda" else None

    summary = {}
    for name in ["base", "sft", "dpo"]:
        rewards = [r["reward"] for r in results[name]]
        summary[name] = {
            "mean_reward": sum(rewards) / len(rewards),
            "n": len(rewards),
        }

    base_rewards = [r["reward"] for r in results["base"]]
    for name in ["sft", "dpo"]:
        model_rewards = [r["reward"] for r in results[name]]
        wins = sum(1 for m, b in zip(model_rewards, base_rewards) if m > b)
        summary[name]["win_rate_vs_base"] = wins / len(model_rewards)

    output_path = Path(eval_cfg["output_file"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)

    print("\n=== Summary ===")
    for name, stats in summary.items():
        print(f"{name}: mean_reward={stats['mean_reward']:.3f}"
              + (f", win_rate_vs_base={stats['win_rate_vs_base']:.1%}"
                 if "win_rate_vs_base" in stats else ""))
    print(f"\nFull results saved to {output_path}")


if __name__ == "__main__":
    main()
