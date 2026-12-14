# When Does Reinforcement Learning Beat Supervised Fine-Tuning for Small Language Models?

**USC CSCI 566: Deep Learning | Fall 2026**

An empirical study of supervised fine-tuning (SFT) and Group Relative Policy Optimization (GRPO) for small language models on verifiable reasoning, mathematics, and code-generation tasks.

## Overview

SFT trains a model to imitate reference solutions, while GRPO learns from its own sampled responses using automatically verifiable rewards. GRPO introduces additional generation cost, raising a practical question: when is reinforcement learning worth the additional expenditure?

We compare frozen, SFT, and GRPO checkpoints of Qwen3.5-4B under both Base and Instruct initializations, and investigate how rollout group size, checkpoint selection, and token expenditure relate to held-out performance. The results are task-dependent rather than evidence that either method universally dominates.

## Key findings

- **Base initialization:** GRPO outscored SFT on five of six tasks in the reported Base experiments, including gains of 28.0 percentage points on Countdown and 22.4 on Shortest Path.
- **Instruct initialization:** GRPO reached **78.0% on Countdown** (+12.2 points over reported SFT) and **99.2% on Shortest Path** (+14.2 points), solving 248 of 250 held-out problems on the latter.
- **SFT remains competitive:** Instruct SFT had higher reported scores on Competition Math, OpenCodeInstruct, and KodCode.
- **Group size is not universally optimal:** G16 led validation on five of six Base tasks, whereas Instruct winners were distributed across G4, G8, and G16. G8 won on Countdown for both initializations.
- **More training is not always better:** Instruct Countdown G8 achieved its highest observed validation accuracy at step 200, after approximately 49% of the completion tokens generated through step 436.

These are descriptive checkpoint comparisons, not matched-compute or statistical significance claims.

## Experimental setup

| Component | Configuration |
| --- | --- |
| Primary model family | Qwen3.5-4B |
| Initializations | Base and Instruct |
| Training conditions | Frozen (no task-specific adaptation), SFT, GRPO |
| GRPO group sizes | 4, 8, 16 completions per prompt |
| GRPO rollout design | 64 completions per optimizer update |
| GRPO maximum completion length | 4,096 tokens |
| Held-out evaluation | 250 problems per reported model–task result |
| Metrics | Verifier accuracy; execution-based pass@1 for coding |

Llama-3.2-3B experiments were exploratory; the main results summarized here focus on Qwen.

### Tasks

| Domain | Environment | Verification target |
| --- | --- | --- |
| Algorithmic reasoning | Countdown | Valid arithmetic expression reaching a target |
| Graph reasoning | Shortest Path | Correct shortest-path solution |
| Mathematics | Competition Math | Correct mathematical answer |
| Mathematics | OpenMathReasoning | Correct mathematical answer |
| Code generation | OpenCodeInstruct | Execution-based correctness |
| Code generation | KodCode | Execution-based correctness |

### Training and evaluation

SFT learns from reference demonstrations. GRPO samples multiple completions for each prompt, scores them with a task-specific verifier, and uses relative rewards within each rollout group to update the model. The rollout design trades off prompt diversity against the number of responses sampled per prompt.

For GRPO, we select the checkpoint with the highest observed validation score, breaking ties in favor of the earlier step for the Instruct sweep. Held-out scores are reported for that selected checkpoint, not the checkpoint that happens to score highest on the test set. Most SFT checkpoints were selected using validation loss, with task-specific exceptions.

## Results

### Qwen3.5-4B Base

Reported held-out differences between validation-selected GRPO and SFT checkpoints:

| Task | GRPO − SFT (pp) |
| --- | ---: |
| Countdown | +28.0 |
| Shortest Path | +22.4 |
| OpenCodeInstruct | −0.4 |
| Competition Math | +8.8 |
| OpenMathReasoning | +37.6 |
| KodCode | +2.4 |

### Qwen3.5-4B Instruct

| Task | Frozen | SFT | GRPO | GRPO − SFT (pp) |
| --- | ---: | ---: | ---: | ---: |
| Countdown | 60.4% | 65.8% | **78.0%** | +12.2 |
| Shortest Path | 50.0% | 85.0% | **99.2%** | +14.2 |
| OpenCodeInstruct | 54.4% | **64.0%** | 59.6% | −4.4 |
| Competition Math | 89.6% | **93.0%** | 91.6% | −1.4 |
| OpenMathReasoning | 40.0% | 34.4% | 54.8%* | N/A |
| KodCode | 56.0% | **60.0%** | 46.0% | −14.0 |

\* OpenMathReasoning Instruct GRPO uses a different test set from Base GRPO. Alignment with the frozen and SFT Instruct tests is unverified; its 54.8% is reported independently and excluded from the Instruct win/loss tally. For the other five tasks, Base and Instruct GRPO test fingerprints match, but full parity with SFT is not established.

### Instruct GRPO checkpoint and token accounting

| Task | Group | Step | Validation | Held-out | Completion tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Countdown | 8 | 200 | 79.0% | 195/250 (78.0%) | 27,196,048 |
| Shortest Path | 16 | 450 | 97.8% | 248/250 (99.2%) | 50,330,195 |
| OpenCodeInstruct | 16 | 450 | 61.6% | 149/250 (59.6%) | 22,017,684 |
| Competition Math | 4 | 150 | 89.8% | 229/250 (91.6%) | 13,288,793 |
| OpenMathReasoning | 8 | 350 | 54.4% | 137/250 (54.8%)* | 55,251,831 |
| KodCode | 8 | 350 | 47.2% | 115/250 (46.0%) | 21,419,194 |

The Instruct sweep contains 60 validation evaluations across six tasks. The analysis includes G4 through step 218, G8 through step 436, and G16 through step 450; later step-874 results are excluded. All six overall validation winners have exact-checkpoint test results, and 16 of 18 per-group winners have matching tests.

## Training expenditure

We distinguish completion tokens generated **through the selected checkpoint** from those generated over the entire run. For example, Instruct Countdown G8 reached 79.0% validation at step 200 after 27.20M tokens, compared with 74.4% at step 436 after 55.95M tokens.

GRPO token counts represent generated completions, whereas SFT counts represent prompts plus reference targets. These quantities are useful for documenting expenditure but are not interchangeable measures of compute. Instruct GRPO GPU-hour measurements are not available in the current analysis.

## Limitations and reproducibility

- Training budgets and some evaluation settings differ across methods; the results do not establish an advantage at equal compute.
- Instruct cutoff steps are supported by capped exports, but first-attempt A100 timing and checkpoint-save logs are still needed to verify the 48-hour boundary.
- OpenMathReasoning requires aligned test splits before a direct Instruct comparison can be made.
- Countdown G16 step 200 and Competition Math G16 step 200 lack exact-checkpoint held-out tests; later step-450 tests are not substitutes.
- Single-run configurations and incomplete training schedules limit causal conclusions about group size. Base experiments also exhibited discontinuities after resumption, motivating separate treatment of original attempts.

To reproduce the reported comparisons, use the original task splits, exact model initialization and training configuration, validation-selected checkpoint, matching evaluation settings, and task-specific verifier. Record cumulative rollout tokens and GPU-hours independently of endpoint totals. Code-generation evaluation should run in an isolated execution environment.

## Related work

- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300). Introduces GRPO.
- [Scalpel vs. Hammer: GRPO Amplifies Existing Capabilities, SFT Replaces Them](https://arxiv.org/abs/2507.10616).
- [A Practical Two-Stage Recipe for Mathematical LLMs: Maximizing Accuracy with SFT and Efficiency with Reinforcement Learning](https://arxiv.org/abs/2507.08267).

## Authors

Harshawn Singh, Jiancheng Li, Advait Keshav Chandorkar, Chun Yin Tsoi, Mehul Sinha, Panyi Wang, and Manasa Vijayaraghavan.

University of Southern California, CSCI 566, Fall 2026.
