# rlhf-mini

**End-to-end RLHF pipeline on the Anthropic HH-RLHF dataset — SFT → Reward Model → DPO alignment, in ~500 lines of Python.**

A minimal, hackable reference implementation of the standard three-stage LLM alignment pipeline. Built to run on a single consumer GPU (or Colab free tier) using a small base model.

---

## Why this exists

Most RLHF codebases are either research-grade (thousands of lines, hard to read) or toy notebooks that skip the real steps. `rlhf-mini` sits in between: it's small enough to read in an hour, complete enough to actually align a model.

Built as a learning artifact and a starting point for experiments in reward-model robustness, preference dataset ablations, and alignment technique comparison.

---

## Pipeline

```
Base Model (Qwen 0.5B)
        │
        ▼
   [1] SFT on HH-RLHF preferred responses
        │
        ▼
   SFT Model  ──────►  [2] Train Reward Model on preference pairs
        │                       │
        ▼                       ▼
   [3] DPO alignment using SFT model + preference data
        │
        ▼
   Aligned Model
        │
        ▼
   [4] Evaluate: win rate vs. base, vs. SFT
```

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/poonamChourey12/rlhf-mini.git
cd rlhf-mini
pip install -r requirements.txt
```

### 2. Run the full pipeline

```bash
python train_sft.py --config config.yaml
python train_reward_model.py --config config.yaml
python train_dpo.py --config config.yaml
python evaluate.py --config config.yaml
```

Each stage saves checkpoints to `./checkpoints/` and metrics to `./logs/`.

### 3. Or run in Colab (free tier)

Open `notebooks/quickstart.ipynb` — it runs a scaled-down version end-to-end in ~30 minutes.

---

## Design choices

| Decision | Why |
|---|---|
| **Qwen2.5-0.5B** as base | Small enough for consumer GPUs, capable enough for meaningful preference learning |
| **DPO instead of PPO** | Simpler, more stable, doesn't require a reference reward model at inference |
| **HH-RLHF (helpful subset)** | Well-studied, public, direct preference data |
| **TRL library** | Battle-tested, minimal abstraction over transformers |
| **YAML config** | Reproducibility over CLI args |

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the deeper rationale.

---

## Results (Qwen2.5-0.5B, 4k preference pairs, 3 epochs)

| Model | Win rate vs. base | Notes |
|---|---|---|
| Base | 50% (self) | Reference |
| SFT | 62% | Preferred-response supervised only |
| DPO (from SFT) | 71% | Full pipeline |

*Reproduced with seed=42, single RTX 3090, ~4 hours total. Your numbers may vary.*

---

## Repo layout

```
rlhf-mini/
├── config.yaml              # All hyperparameters
├── train_sft.py             # Stage 1: Supervised fine-tuning
├── train_reward_model.py    # Stage 2: Reward model training
├── train_dpo.py             # Stage 3: DPO alignment
├── evaluate.py              # Stage 4: Win-rate evaluation
├── requirements.txt
└── docs/
    └── ARCHITECTURE.md      # Design decisions deep-dive
```

---

## What's next

- [ ] Add PPO alternative to compare against DPO
- [ ] Support Llama-3.2-1B / Phi-3.5-mini base models
- [ ] Reward-model ensemble for uncertainty-aware alignment
- [ ] Ablations: dataset size, preference confidence weighting

Contributions welcome.

---

## References

The pipeline implements techniques from the following papers:

**Direct Preference Optimization (Stage 3 — `train_dpo.py`)**
- Rafailov et al., 2023. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* NeurIPS 2023. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)

**Three-stage RLHF pipeline (overall structure)**
- Ouyang et al., 2022. *Training language models to follow instructions with human feedback* (InstructGPT). OpenAI. [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)

**Preference dataset (HH-RLHF)**
- Bai et al., 2022. *Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback.* Anthropic. [arXiv:2204.05862](https://arxiv.org/abs/2204.05862)

**Reward model formulation (Stage 2 — `train_reward_model.py`)**
- Bradley & Terry, 1952. *Rank analysis of incomplete block designs.* Biometrika 39(3/4): 324–345.

**Related work / planned extensions**
- Schulman et al., 2017. *Proximal Policy Optimization Algorithms.* [arXiv:1707.06347](https://arxiv.org/abs/1707.06347) — PPO alternative to DPO for Stage 3.
- Gao et al., 2022. *Scaling Laws for Reward Model Overoptimization.* [arXiv:2210.10760](https://arxiv.org/abs/2210.10760) — Motivates DPO's stability advantages.
- Jimenez et al., 2023. *SWE-Bench: Can Language Models Resolve Real-World GitHub Issues?* [arXiv:2310.06770](https://arxiv.org/abs/2310.06770) — Benchmark relevant for coding-agent extensions.

Tooling: [Hugging Face TRL](https://github.com/huggingface/trl) for the training loops.

---

## License

MIT — see [LICENSE](LICENSE).

## Author

**Poonam Chourey** — [GitHub](https://github.com/poonamChourey12) · [LinkedIn](https://linkedin.com/in/poonam-chourey-4905ab20a)
