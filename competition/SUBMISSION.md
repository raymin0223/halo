# $\mathrm{Gem}^{2}\mathrm{a}$: Cross-Loop Differential Attention with On-Policy Reverse Distillation

## Track

- Track: `ft-gemma` · Model: `google/gemma-4-E4B-it` · Best-use tracks: none
- Team lead: Sangmin Bae ([@raymin0223](https://github.com/raymin0223))
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained Gemma 4 E4B IT in Halo to improve tool use with a small model. The same checkpoint runs layers 7–24 once or twice. It shares feed-forward networks and per-layer embeddings, with pass-specific attention and normalization. Inkling readers carry first-pass messages into Cross-Loop Differential Attention. We adapted On-Policy Reverse Distillation to amplify verifier-supported GRPO updates aligned with a frozen Gemma 4 31B IT teacher.

## Result

[Update 43](https://huggingface.co/raymin0223/Gem2a) reached **49.31%** with two passes, versus **29.92%** for E4B IT and **47.87%** with one pass. We average pass@1 over seeds 42, 43 and 44, then weight the three benchmarks equally.

| Development set | E4B IT | Two passes |
| --- | ---: | ---: |
| AppWorld | 10.34% | 37.36% |
| τ² | 53.33% | 70.30% |
| AgentHop | 26.07% | 40.26% |
| AIME 2026, separate check | 51.11% | 50.00% |
| MMLU-Pro, separate check | 68.89% | 68.89% |

All models used the same tasks and seeds. We reran affected original-model trials after harness fixes and retained the other scores. [Results by seed](gemma12b/evidence/final-results.json) · [Public writeup](https://huggingface.co/spaces/raymin0223/gem2a) · [X post](https://x.com/raymin0223/status/2132383941831373188)

## How to reproduce

Recompute the percentages from the published counts on either checkout in about 0.01 minutes.

```bash
python3 -c 'import json,statistics,urllib.request; d=json.load(urllib.request.urlopen("https://huggingface.co/spaces/raymin0223/gem2a/resolve/b2c3261316bf0954e2979131690bb8f807d9d6cb/results.json",timeout=30)); print({m:100*statistics.mean(sum(r[b]["correct"])/(len(d["seeds"])*r[b]["tasks_per_seed"]) for b in ("app","support","research")) for m,r in d["results"].items()})'
```

For fresh generations, follow the [single-seed evaluation guide](gemma12b/reproduce/EVALUATION.md) on four B200s with BF16, thinking, 131,072 context tokens, 32,768 output tokens per call and up to 32 sequences per replica. We measured scores with distributed workers. Single-node evaluation time remains unmeasured. The [training guide](gemma12b/reproduce/README.md) covers the 43-update run on four to eight B200s with training seed 42 and the [data release](https://huggingface.co/datasets/raymin0223/gem2a-agents-v3).

## What it builds on

- Models and training — [E4B](https://huggingface.co/google/gemma-4-E4B-it), [31B](https://huggingface.co/google/gemma-4-31B-it), [12B](https://huggingface.co/google/gemma-4-12B-it), [GRPO](https://arxiv.org/abs/2402.03300), [OPD](https://thinkingmachines.ai/blog/on-policy-distillation/) and [OPRD](https://arxiv.org/abs/2609.08798).
- Architecture — [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/), [Differential Transformer](https://arxiv.org/abs/2410.05258), [V2](https://huggingface.co/blog/microsoft/diff-attn-v2), [Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672), [Mixture-of-Recursions](https://arxiv.org/abs/2507.10524), [Dory](https://arxiv.org/abs/2611.03998) and [MiMiMo](https://arxiv.org/abs/2612.13385). [Data sources](gemma12b/reproduce/DATA.md).

## Limits

The loop adds 323.55M parameters and costs more per token. AgentHop dropped from 43.56% to 40.26% with the second pass. We used these development tasks while iterating and cannot attribute gains to individual components.

## Acknowledgment

- Rules read and accepted by: @raymin0223, 2026-12-02
