# Gemma 4 12B experiment journal

Track `ft-gemma`. Record each change of method and each completed or interrupted run here in English. Raw predictions, checkpoints, and training logs live under `private_record/phase1/`. The [recipe](../README.md) contains the commands.

## 2026-12-03 · Training and evaluation smoke test

Completed on the NHN B200 node. Halo ran one full-parameter BF16 update across four GPUs on eight training rows with warm-up disabled. The reported training loss was 2.265. The base and one-step checkpoints then ran on one B200 each. Each generated one MMLU-Pro answer and one ScreenSpot-v2 answer with greedy decoding and an eight-token output limit. Neither checkpoint produced a correct final answer on either item. Both scored all 16 held-out demonstrations. This run verified training, checkpoint loading, multimodal generation, and scoring.

Local evidence under `private_record/phase1/` includes `b200-setup/sft-smoke.log`, `runs/setup-base-smoke.json`, `runs/setup-sft-smoke.json`, and `b200-setup/comparison.json`.

| Held-out domain | Examples | Scored assistant tokens | Base NLL | One-update NLL |
| --- | ---: | ---: | ---: | ---: |
| Software engineering | 4 | 382 | 2.1496 | 1.6830 |
| Customer support | 4 | 1,585 | 1.2494 | 1.0723 |
| Research | 4 | 25 | 13.5465 | 8.9889 |
| App | 4 | 643 | 1.0889 | 0.7971 |

Each value is the mean negative log-probability of the reference assistant tokens in that domain, weighted by token count. The research estimate covers only 25 target tokens. The full-epoch checkpoint will require its own measurement.

## 2026-12-03 · Extended baseline and SFT comparison

**Status:** Inputs validated. Baseline generation, the 128-row SFT run, and post-SFT evaluation are pending. The comparison will test whether one epoch of mixed-domain SFT improves held-out assistant likelihood and how it affects math, subject knowledge, and mobile UI grounding.

**Model and decoding.** Both evaluations use the base processor and native thinking template from `google/gemma-4-12B-it` at `43c9d014b231474fa7212dbb48a762566c2b255d`. Generate one sampled answer per item on one B200 with BF16 and SDPA. Use `temperature=1.0`, `top_p=0.95`, `top_k=64`, and `do_sample=True`. Derive each item’s seed from the first 64 bits of SHA-256 over `42:<item_id>` so both checkpoints start that item with the same seed.

| Default panel | Items | Longest processed input | Max new tokens | Longest input + output allowance |
| --- | ---: | ---: | ---: | ---: |
| AIME 2026, all questions | 30 | 369 | 32,768 | 33,137 |
| MMLU-Pro test, 8 per subject across 14 subjects | 112 | 1,205 | 32,768 | 33,973 |
| ScreenSpot-v2 mobile, 32 text and 32 icon targets | 64 | 327 | 1,024 | 1,351 |

Input lengths were measured with the actual processor over all 206 prompts, including the MMLU-Pro example and ScreenSpot image tokens. The native context window is 262,144 tokens. Each request keeps the entire input and can generate up to its dataset allowance, counting reasoning and final-answer tokens together. The last column describes this panel and grows with longer inputs. Alongside generation, score token-weighted assistant negative log-likelihood on 16 held-out demonstrations, four per domain. Their longest complete sequence is 6,610 tokens.

**ScreenSpot reference.** Liquid AI reports 93.0 on ScreenSpot-v2 Mobile for Gemma 4 12B with reasoning enabled. Google's release benchmark table does not list ScreenSpot-v2. Our paired score uses 64 distinct mobile screenshots and checks whether the predicted point lies inside the labeled box. The Liquid AI figure is an external reference. [Liquid AI benchmark table](https://huggingface.co/LiquidAI/LFM3-VL-2B#evaluation) · [Google model card](https://gemma.ai/models/gemma-4/model-card/#benchmark-results)

**Planned training.** Run [the SFT configuration](../sft.yaml) on 128 examples from software engineering, customer support, research, and app tasks. Use four B200s, BF16 FSDP2, an effective batch of eight, learning rate `1e-5`, and one epoch (16 optimizer steps). The 8,192-token collator limit applies to training and teacher-forced scoring. Evaluate the saved checkpoint on exactly the same panel as the base.

**Results to record.** When the two runs finish, record each benchmark’s before/after correct counts and denominator, change in percentage points, and count of outputs cut off at the token limit. Record per-domain held-out NLL with target token counts. Cite both run filenames and the saved paired report under `private_record/phase1/runs/`.

### Four-domain evaluation coverage

The pilot measures how much probability the model assigns to a recorded assistant response given the preceding context. It applies teacher forcing to one held-out turn per example. The end-to-end development panel in the original plan would measure what the model achieves by taking its own actions.

| Domain | Held-out examples scored by the current evaluator | Planned end-to-end development benchmark and metric |
| --- | --- | --- |
| Software engineering | Three SWE-smith and one SWE-Gym resolved trajectory. Score the first assistant action given the issue. | SWE-bench Verified, 48 test issues. Measure the fraction resolved by the generated patch under the test harness. |
| Customer support | Four AReaL τ² turns across airline (2), retail (1), and telecom (1). Score the next response or tool call given the dialogue. | τ²-bench text, 48 test tasks across airline (10), retail (19), and telecom (19). Average the three domain success rates with equal weight. |
| Research | Four SimpleDeepSearcher reference answers. Provide the question and retrieved summaries. | AgentHop, 64 questions split equally between single- and multi-target. Measure answer accuracy after tool use and record submission rate and token use. |
| App | Two ToolACE responses after tool results and two AndroidControl next actions from screenshots and prior steps. | AppWorld, 48 dev tasks. Measure Task Goal Completion (TGC) in the environment. |

The four end-to-end benchmarks account for 208 planned tasks. Their harnesses are pending. SWE-bench Verified source data and the AgentHop corpus, graph, and questions are available locally. The original 462-item development plan also includes the 206 active generation questions and 48 planned LiveCodeBench v6 problems. The 16 held-out demonstrations are an additional pilot diagnostic.

## Adding an entry

Use a dated heading and a distinct run name for each new method or protocol. Record the question being tested, what changed from the preceding run, the checkpoint and data revision, decoding and training settings that changed, and the raw artifact paths. When a run stops early, record its coverage and the reason. When it finishes, add measured results and the decision they informed.
