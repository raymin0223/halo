# $\mathrm{Gem}^{2}\mathrm{a}$: Cross-Loop Differential Attention with On-Policy Reverse Distillation

Team lead: Sangmin Bae ([@raymin0223](https://github.com/raymin0223)) · Halo Competition (Gemma Post-Training)

[Interactive article](https://huggingface.co/spaces/raymin0223/gem2a) · [Model](https://huggingface.co/raymin0223/Gem2a) · [Data](https://huggingface.co/datasets/raymin0223/gem2a-agents-v3) · [Code and commands](../reproduce/README.md)

**How can we post-train small open-source models to make them better agents?** Small models are practical for on-device use but often struggle with tasks that require many decisions across tool calls. We studied whether a small model could close some of that gap by spending more compute per token and learning from a larger teacher.

## From Gemma to two depths

We converted Gemma 4 E4B IT into a model that runs layers 7–24 once or twice. Each pass starts from the output of layer 6. We wanted both depths to preserve the original model’s tool-use skills at initialization so that early rollouts could earn rewards. Feeding the last state of the repeated block directly back to its first layer would change the distribution of inputs that layer saw during pretraining.

![The first pass leaves messages for the second pass through the middle layers.](figures/loop.svg)

We explored a gated addition inspired by [Dory](https://arxiv.org/abs/2611.03998). The gate moved little in early runs. We chose [Inkling-style readers](https://thinkingmachines.ai/news/inkling-2-mini/) to inject messages inside the repeated block. The readers initially leave the input unchanged. Full weight sharing gave inconsistent benefits from another pass. Inspired by [Relaxed Recursive Transformers](https://arxiv.org/abs/2410.20672) and [MiMiMo](https://arxiv.org/abs/2612.13385), we kept the FFN and per-layer embeddings shared and gave each pass its own attention projections and normalization weights. We initialized these from identical copies. These choices came from exploratory runs with limited compute.

### Cross-Loop Differential Attention

![Message and reference queries use one set of second-pass keys and values.](figures/attention.svg)

A query reader combines the current state with messages from pass one. The second-pass query weights project this enriched state. A reference query uses the same current state before the local reader and the first-pass query weights. Both queries share the second-pass keys and values, so the reference needs no extra KV cache. It still costs another attention computation.

Inspired by [Differential Transformer](https://arxiv.org/abs/2410.05258), we subtract a gated fraction of the reference output from the message output. We divide by 0.75 so identical paths and an initial gate of 0.25 reproduce the original output. The full checkpoint adds 323.55M parameters (4.05%). Whether subtraction suppresses irrelevant information remains an open question.

## Learning from a teacher and a verifier

After 20 GRPO updates in an earlier pilot the student solved 52 of 214 agent tasks, up from 49. On-policy distillation raised that count to 83 but reduced AIME accuracy from 53.3% to 33.3%. These pilots used a single trial per task and earlier tools. [Pilot evidence](../evidence/e4b-dev-v2-pilots.json)

We adapted [On-Policy Reverse Distillation](https://arxiv.org/abs/2609.08798). The original weak-to-strong formulation estimates what changed when the teacher learned from rewards. Here a frozen Gemma 4 31B IT guides a smaller student. We use the direction of decreasing reverse KL from student to teacher, a variant also examined in [Appendix H](https://arxiv.org/html/2609.08798v1#A8.F16).

For the GRPO logit ascent direction $g_t$ and unit teacher direction $d_t$ at token $t$, our update at optimizer step $k$ is

$$g'_t=g_t+\lambda_+(k)\max(0,\langle g_t,d_t\rangle)d_t.$$

We kept negative-alignment scaling at zero. Positive scaling fell linearly from 0.5 to zero by update 30. Subsequent updates used GRPO alone.

## Training for 43 updates

We removed tasks solved on every valid screening attempt and excluded zero-mean rewards from sampling. The 7,058-task catalog supplied 2,647 eligible tasks initially and 2,547 from round 19. Each round drew 32 tasks with eight attempts each. We assigned the lowest 20 scores under $0.2q+0.7u$ to two passes, with $q$ the within-batch midpoint rank of E4B reward and $u$ a seeded uniform draw. The remaining 12 ran one pass. Random assignment also worked in early runs. We have no controlled evidence that one assignment rule produces better second-pass behavior.

Full-loop backpropagation allowed the second pass to teach the first what messages to write. We used BF16 AdamW, a five-update warmup to 10⁻⁶ and seed 42. Of 1,376 groups covering 1,069 distinct tasks, 725 contributed to optimization. See [update metrics](../evidence/training-updates-01-43.json).

The TaskSync minimum rose to one cumulative screening point at round 19. Round 24 introduced clearer airline payment instructions. The first receipt confirming corrected AppWorld examples and date handling appears in round 28. We broadened the training timeout rule at updates 14 and 36. Evaluation waited for all trials. [Reproduction notes](../reproduce/README.md) distinguish the historical filter schedule from fresh training.

## Final evaluation

Each model attempted the same tasks once per seed at 42, 43 and 44. We averaged pass@1 over seeds and weighted the three agent benchmarks equally. Each τ² task has equal weight. We reran affected original-model trials after tool and prompt fixes and retained the other results. [Counts by seed](../evidence/final-results.json)

| Benchmark | E4B IT | 12B IT | 31B IT | One pass | Two passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| AppWorld (58) | 10.34% | 55.75% | 59.20% | 32.76% | 37.36% |
| τ² (55) | 53.33% | 67.88% | 80.61% | 67.27% | 70.30% |
| AgentHop (101) | 26.07% | 60.73% | 73.93% | 43.56% | 40.26% |
| **Agent mean** | **29.92%** | **61.45%** | **71.24%** | **47.87%** | **49.31%** |
| AIME 2026 (30) | 51.11% | 80.00% | 87.78% | 48.89% | 50.00% |
| MMLU-Pro (120) | 68.89% | 81.11% | 85.56% | 72.22% | 68.89% |

The two-pass model gained 19.39 percentage points over E4B IT on the agent mean. On a τ² booking task the first pass assumed the travelers would use their free baggage allowance. The two-pass agent asked, learned they had no checked bags and made the correct reservation. On AgentHop, two passes hit the 20-turn limit 26 times versus 14 for one pass. Even when both submitted answers, two passes solved six fewer trials. The two-pass model generated longer responses on average across all three domains.

On the additional checks the two-pass model matched E4B on MMLU-Pro and solved one fewer AIME problem across 90 trials. We rescored all MMLU-Pro responses with the requested standalone final answer taking precedence. These checks cannot establish general retention. CPU bottlenecks and unreliable environments kept software engineering tasks out of the submitted training and evaluation. We used the development set during iteration. This comparison does not isolate individual architectural or training choices.

## Platforms used

We thank Korea’s [National AI Research Hub](https://nairl.kr/) for compute support. Training used four to eight B200s. Vast.ai supported earlier H200 pilots and evaluation. Halo 1.3.0 handled training, vLLM served rollouts and Hugging Face hosts the model, data and article. We used OpenAI Codex for code, analysis, tests and writing. [Third-party materials and data preparation](../reproduce/DATA.md)
