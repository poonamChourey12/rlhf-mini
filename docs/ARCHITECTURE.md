# Architecture & Design Decisions

## The three-stage pipeline

Modern LLM alignment breaks into three stages: SFT → Reward Modeling → RL fine-tuning. `rlhf-mini` implements each stage as a standalone script with a shared config, so you can swap components (e.g., replace DPO with PPO) without touching the others.

### Stage 1: Supervised Fine-Tuning (SFT)

**Goal:** Teach the base model the format and style of "good" responses using preferred-response supervision only.

**Why start here:** The base model has no notion of "assistant" behavior. SFT gives it a warm start so RL can focus on preference-level polish, not basic format.

**Data:** For each preference pair `(chosen, rejected)`, we train only on `chosen`. This is standard practice — we use the label ("chosen") as free supervised data.

**Loss:** Standard cross-entropy over the response tokens.

### Stage 2: Reward Model

**Goal:** Learn a scalar reward function that predicts human preferences from `(prompt, response)`.

**Architecture:** The base model with a regression head on the final token (Bradley-Terry model). Given a pair `(chosen, rejected)`, we train `r(chosen) > r(rejected)` via:

```
loss = -log(sigmoid(r(chosen) - r(rejected)))
```

**Why we train it even though DPO doesn't need it at inference:** We use it for evaluation (win-rate scoring). In a PPO variant, this would be the reward signal for the RL loop.

### Stage 3: DPO (Direct Preference Optimization)

**Goal:** Align the SFT model to preferences without training a separate policy against a reward model.

**Key insight (Rafailov et al., 2023):** The optimal policy under RLHF has a closed-form relationship with the reference policy. DPO turns this into a supervised loss over preference pairs:

```
loss = -log(sigmoid(beta * (log_ratio_chosen - log_ratio_rejected)))
```

where `log_ratio = log pi_theta - log pi_ref`.

**Why DPO instead of PPO:**

| Aspect | PPO | DPO |
|---|---|---|
| Compute | 4 models in memory (policy, ref, reward, critic) | 2 models (policy, ref) |
| Stability | Sensitive to reward hacking, KL blowups | Direct optimization, more stable |
| Simplicity | ~500 lines of RL code | ~100 lines, standard trainer |
| Trade-off | Can exceed reward model's coverage | Bounded by preference data quality |

For a learning artifact and a small-compute setup, DPO wins. For production alignment at scale, PPO or hybrid approaches (like Anthropic's Constitutional AI) may still edge out.

### Stage 4: Evaluation

**Method:** Sample responses from base / SFT / DPO models on held-out prompts, score each with the trained reward model, compute:

1. Mean reward per model
2. Win-rate: fraction of prompts where model X's response scores higher than the base model's

**Why win-rate matters more than mean reward:** Mean reward can be gamed by any consistent bias. Win-rate is a paired comparison, which controls for prompt difficulty and reflects what human evaluators would judge.

**Caveat:** Evaluating with our own reward model has bias — the DPO model was optimized against the same preferences. A stronger eval would use a held-out reward model, GPT-4 as judge, or human evaluation.

## Base model choice: Qwen2.5-0.5B

- Small enough to train end-to-end on a single consumer GPU (or Colab T4)
- Capable enough that preference learning shows measurable effects
- Modern architecture (grouped-query attention, SwiGLU) — results transfer to larger models

Alternatives you can swap in via `config.yaml`:
- `Qwen/Qwen2.5-1.5B` — better quality, needs 24GB VRAM
- `microsoft/Phi-3.5-mini-instruct` — different family, useful for ablations
- `meta-llama/Llama-3.2-1B` — needs HF gated access

## Dataset choice: Anthropic HH-RLHF (helpful subset)

- Public, well-studied
- Real human preference data (not synthetic)
- Clean chosen/rejected format
- Helpful subset avoids the harmlessness split, which has more ambiguous preferences

## What this codebase intentionally omits

- **Data curation pipelines** — HH-RLHF is already clean. Real alignment usually involves elaborate data filtering, quality scoring, and deduplication.
- **RLAIF** — Constitutional AI, self-critique, or synthetic preferences. All powerful, none needed for a minimal reference.
- **Reward-model ensembling** — Reduces reward hacking but adds compute. Left as an extension.
- **Distributed training** — Single-GPU only. FSDP / DeepSpeed would be needed for larger models.

## Extensions worth building on top

1. **PPO comparison** — Add a `train_ppo.py` that uses TRL's `PPOTrainer` with the reward model from Stage 2.
2. **Reward-model robustness** — Perturb prompts (typos, paraphrases) and measure reward stability.
3. **Length bias analysis** — Both reward models and DPO tend to favor longer responses. Measure and mitigate.
4. **Multi-objective reward** — Train separate reward heads for helpfulness, harmlessness, honesty; combine with weighted objectives.
5. **Preference confidence weighting** — Use the reward-model margin to weight DPO loss terms.

## References

- Rafailov et al., "Direct Preference Optimization" (NeurIPS 2023)
- Bai et al., "Training a Helpful and Harmless Assistant with RLHF" (Anthropic, 2022)
- Ouyang et al., "InstructGPT" (OpenAI, 2022)
- Hugging Face TRL documentation
