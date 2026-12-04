# Gemma 4 12B experiment journal

Track `ft-gemma`. Record each change of method and each completed or interrupted run here in English. Raw predictions, checkpoints, and training logs live under `private_record/phase1/`. The [recipe](../README.md) contains the commands.

## Selected pre-SFT development baseline

On December 3 the participant retained the OpenHands limit of 50 turns for SWE checkpoint comparisons. The table uses one sampled answer or trajectory per task from Gemma 4 12B IT, across 414 development tasks. The reserved blind final panel is pending checkpoint selection.

| Benchmark and selected protocol | Successful / evaluated | Primary metric |
| --- | ---: | ---: |
| AIME 2026, no tools | 24/30 | 80.00% exact answers |
| MMLU-Pro, five examples per subject | 88/112 | 78.57% accuracy |
| ScreenSpot-v2 Mobile, 32K output | 57/64 | 89.06% point-in-box accuracy |
| τ²-bench, revised customer confirmation | 25/48 | 51.75% mean success across the three domains |
| AgentHop | 34/64 | 53.13% answer accuracy |
| SWE-bench Verified, OpenHands, up to 50 turns | 16/48 | 33.33% resolved |
| AppWorld dev, Python ReAct, up to 50 steps | 28/48 | 58.33% task goal completion |

The τ² domain counts were 5/10 airline, 12/19 retail and 8/19 telecom. Pooling the tasks gives 52.08%. The SWE count includes the verified Sphinx-9711 pass. The AppWorld count was independently reproduced from all 48 saved final worlds. [SWE verification](SWE.md#why-the-openhands-scores-can-differ) · [AppWorld verification](APPWORLD.md#full-development-results-on-december-3)

### How the baseline changed

The Gemma weights and evaluation IDs stayed fixed across the comparisons below. Candidate decoding used native thinking, temperature 1.0, top-p 0.95 and top-k 64. The selected configuration uses a 262,144-token context and a 32,768-token output allowance per call.

| Benchmark | Observed change | Decision for the SFT comparison |
| --- | --- | --- |
| ScreenSpot-v2 Mobile | 49/64 at 1,024 output tokens, 53/64 at 4,096, and 57/64 at 32,768. The shortest run hit the cap on 13 items. | Use 32,768 output tokens on the same 64 targets. |
| τ²-bench | After the simulated customer was instructed to wait for the agent after approving a change, pooled successes rose from 17/48 to 25/48. The domain mean rose from 32.98% to 51.75%. | Retain the revised instructions and the frozen greedy customer. |
| SWE-bench Verified | Single-response patches solved 4/48. Correcting diff headers in those same outputs raised the count to 11/48. OpenHands scored 15/48 on the first grading pass and 16/48 after verifying Sphinx-9711. | Use one OpenHands trajectory of up to 50 turns. In the separate 11-issue rerun, the same two issues passed at turn 50 and at the end of the 100-turn allowance. |
| AppWorld | The 100-call JSON agent solved 1/48. The 50-step Python ReAct agent solved 28/48, retaining the original win and gaining 27. | Use the worked prompt and persistent Python interpreter. This run changed the prompt, action format and step limit together. |

To trace the table back to individual outcomes, start in `private_record/phase1/runs/`. The standalone scores are in `base-5shot-b200-32k-confirmation-extended.summary.json`. The sibling `.agents/` directory holds the τ² and AgentHop scores in `support/scores.json` and `research/scores.json`. The selected SWE results are in `base-openhands50-extended.agents/swe/adjudicated-scores.json` and the selected AppWorld results in `base-appworld-react50/scores.json`.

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

The initial pilot paired the standalone generation panel with a held-out likelihood diagnostic. The later protocol entry below adds task outcomes. The base run, 128-row SFT run and post-SFT run are pending.

**Model and decoding.** Both evaluations use the base processor and native thinking template from `google/gemma-4-12B-it` at `43c9d014b231474fa7212dbb48a762566c2b255d`. Generate one sampled answer per item on one B200 with BF16 and SDPA. Use `temperature=1.0`, `top_p=0.95`, `top_k=64`, and `do_sample=True`. Derive each item’s seed from the first 64 bits of SHA-256 over `42:<item_id>` so both checkpoints start that item with the same seed.

| Default panel | Items | Longest processed input | Max new tokens | Longest input + output allowance |
| --- | ---: | ---: | ---: | ---: |
| AIME 2026, all questions | 30 | 369 | 32,768 | 33,137 |
| MMLU-Pro test, 8 per subject across 14 subjects | 112 | 1,205 | 32,768 | 33,973 |
| ScreenSpot-v2 mobile, 32 text and 32 icon targets | 64 | 327 | 1,024 | 1,351 |

Input lengths were measured with the actual processor over all 206 prompts, including the MMLU-Pro example and ScreenSpot image tokens. The native context window is 262,144 tokens. Each request keeps the entire input and can generate up to its dataset allowance, counting reasoning and final-answer tokens together. The last column describes this panel and grows with longer inputs. The optional likelihood diagnostic scores 16 held-out demonstrations, four per domain. Their longest complete sequence is 6,610 tokens.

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

At this point in the pilot the task harnesses were still pending. The following entry records their implementation.

## 2026-12-03 · Environment-scored baseline protocol

The default `eval` command now covers 414 tasks per checkpoint. The 208 agent tasks use the metrics in the table above. The three other benchmarks contribute 206 single-sample questions. NLL is opt-in. Base and post-SFT runs use the same task IDs, serving protocol and frozen τ² user. A paired result requires complete coverage from both checkpoints. The extra 48 LiveCodeBench items would bring the original plan to 462.

Development and blind panels are fixed at SWE 48/48, support 48/48, research 64/64, and app 48/168. The AppWorld counts cover 16/56 whole scenario triplets. The AgentHop panels share no seed, bridge, or target paper. The 208 development tasks provide repeated checkpoint comparisons. The 328 final tasks stay reserved until checkpoint selection finishes. A separate 64-item quick-development split from training sources is still planned.

Two independent preparations produced the same SHA-256 digests for the saved ID manifests. The development digest is `477961ec4999bd9f2a78907cefd352131097e395399e1debd22cfba811d7a727`. The blind digest is `b937fc2573d6faf2f85ad3208cf2251dd329363528efa9cf15afb86efd5bc188`.

Before training, apply the reservations to the final RL manifest. The current checks cover pinned source pools. SWE checked 59,136 SWE-smith candidates, research checked HotpotQA and ChartQA questions, and app checked 10,000 AgentWorldModel tasks. For support, four of 1,982 AReaL RL tasks share a reserved telecom fault configuration; preparation writes the 1,978 eligible IDs to `private_record/phase1/tau2-rl-reservation.json`. Source-pool audits cannot certify the contents of future generated trajectories. [SWE audit](SWE.md) · [τ² audit](../agents/SUPPORT.md) · [AgentHop audit](AGENTHOP.md) · [AppWorld audit](APPWORLD.md)

Candidate decoding uses the Gemma native thinking and tool parsers, a 131,072-token serving window, and 32,768 new tokens per call. Sampling uses temperature 1.0, top-p 0.95 and top-k 64. The episode budgets and setup commands are in the [recipe](../README.md#agent-tasks-in-the-default-extended-run).

Validation used the official AppWorld task evaluator, the τ² simulator and scorer, and the AgentHop tools and scorer. Controlled local responses exercised the adapters. All 48 SWE inputs fit the serving window with the full output allowance. Native SWE patch-test execution requires a Docker daemon, which this node does not expose. The pinned base and one-update checkpoint both served on B200s with the native reasoning and tool parsers. The checkpoint accepted a 32,768-token allowance. A three-turn base-model AppWorld diagnostic exercised two valid app actions and the official evaluator. Evidence is under `private_record/phase1/b200-setup/`. Formal Gemma baseline and post-SFT task scores are pending.

### External reference scores for Gemma 4 12B IT

Google reports three benchmarks from our active panel. Table 5 evaluates the 12B model with thinking enabled. Its AIME 2026 score is 77.5% without tools, MMLU-Pro is 77.2%, and τ² scores are 75.0% airline, 77.6% retail and 54.4% telecom (69.0% macro average). The same table reports 72.0% on LiveCodeBench v6, which belongs to the larger plan. Google's release tables contain no 12B result for our SWE-bench Verified, ScreenSpot-v2 Mobile, AgentHop or AppWorld panels. Liquid AI separately reports 93.0 for Gemma 4 12B on ScreenSpot-v2 Mobile. [Google technical report, Table 5](https://arxiv.org/html/2607.02770v2#S2.T5) · [Google model card](https://gemma.ai/models/gemma-4/model-card/#benchmark-results) · [Liquid AI evaluation](https://huggingface.co/LiquidAI/LFM3-VL-2B#evaluation)

Google recommends temperature 1.0, top-p 0.95 and top-k 64. The released checkpoint enables sampling and supports a total context of 262,144 tokens. The release documents do not specify the per-benchmark generation caps, observed output lengths, exact sampling settings, trial counts, MMLU-Pro demonstrations or τ² simulator behind those scores. [Model guidance](https://gemma.ai/models/gemma-4/model-card/) · [Pinned generation configuration](https://huggingface.co/google/gemma-4-12B-it/blob/43c9d014b231474fa7212dbb48a762566c2b255d/generation_config.json)

The later public gbench recipes give reproducible comparison protocols. AIME defaults to four attempts per question and averages their correctness. MMLU-Pro defaults to five worked examples per subject; its upstream API runner specifies temperature 0.1, top-p 0.95 and 32,768 output tokens, while gbench's thinking mode defaults to temperature 1.0 and can request a larger cap. The gbench τ² recipe defaults to four trials per task, with temperature 1.0 for a thinking agent and 0.0 for its user. The initial pilot specified one trial per item, one MMLU-Pro example per subject and the same frozen Gemma user for both checkpoints. The five-shot run below supersedes its prompt. Record local scores separately from published references. [AIME recipe](https://github.com/google-deepmind/gbench/blob/56b6a388cdc9b1e49fb4712252426aaca90818ef/docs/evals/aime.md) · [MMLU-Pro recipe](https://github.com/google-deepmind/gbench/blob/56b6a388cdc9b1e49fb4712252426aaca90818ef/docs/evals/mmlu_pro.md) · [τ² recipe](https://github.com/google-deepmind/gbench/blob/56b6a388cdc9b1e49fb4712252426aaca90818ef/docs/evals/tau2.md)

## 2026-12-03 · Five-shot base evaluation on four B200s

Run `base-5shot-b200` uses the pinned original Gemma 4 12B IT, BF16, with one rollout per development item. There are 414 tasks: AIME 2026 (30), MMLU-Pro (112), ScreenSpot-v2 Mobile (64), SWE-bench Verified (48), τ² (48), AgentHop (64), and AppWorld (48). The reserved final splits are excluded. The local server uses vLLM 0.26.0 with four independent single-GPU replicas, 32 active sequences per replica, prefix caching, and the native 262,144-token context. The frozen τ² user shares the base checkpoint at temperature zero. Candidate requests use thinking, temperature 1.0, top-p 0.95 and top-k 64. ScreenSpot allows 1,024 output tokens. The other datasets allow 32,768 per call.

MMLU-Pro now uses all five official worked validation examples per subject in dataset order. The selected test IDs and references are identical to the preceding protocol. The pinned processor measures 67–369 prompt tokens on AIME, 870–2,550 on five-shot MMLU-Pro and 315–327 on ScreenSpot including screenshot tokens. The longest input plus its full output allowance is 33,137, 35,318 and 1,351 respectively. The panel hash is `8a5f8a73738ffaec9ba3bb299619dd31331a814a25c2b4d2b21a0f5cc81c6b95`. Standalone replies and token counts are saved in `private_record/phase1/runs/base-5shot-b200-extended.json`. Domain trajectories and scores are stored in the sibling `.agents/` directory. SWE patch generation and official test grading have separate records.

SWE generation used the single-patch prompt requesting a fenced unified diff with repository-relative paths. Its first extractor recognized Git-prefixed file headers only. Grading now extracts both standard relative and Git-prefixed headers directly from the same archived final text. The selection, prompt, generation worker and seeds are identical. Every issue and checkpoint uses the same extractor, and the official harness determines whether the original paths and hunks apply. The initial aggregate manifest and per-domain generation identity are retained alongside the final grading provenance. No candidate answer was regenerated for this correction.

### Measured base results

| Dataset | Completed tasks | Primary score | Output-limit hits |
| --- | ---: | ---: | ---: |
| AIME 2026 | 30 | 24/30 exact matches (80.00%) | 3/30 |
| MMLU-Pro five-shot | 112 | 88/112 exact matches (78.57%) | 0/112 |
| ScreenSpot-v2 Mobile, 1,024-token cap | 64 | 49/64 in-box points (76.56%) | 13/64 |
| τ²-bench | 48 | 32.98% mean domain success; airline 2/10, retail 7/19, telecom 8/19 | — |

**ScreenSpot-v2 Mobile comparison.** Liquid AI reports 93.0 for Gemma 4 12B and 92.2 for its own LFM3-VL-2B. They enabled reasoning, used vLLM 0.27.1 and specified the recommended sampling policy for each model. The report and card give no Gemma-specific output allowance, prompt, target list, trial count or image token budget for this row. Our run used vLLM 0.26.0, temperature 1.0, top-p 0.95, top-k 64, one sample per item and 1,024 output tokens shared by thinking and the final coordinate. We selected 32 text and 32 icon targets from 501 mobile annotations (290 text, 211 icon), each with a distinct screenshot. The prompt requests the center on a 0–1000 grid, and the point must fall inside the annotated box. [Liquid AI benchmark table](https://huggingface.co/LiquidAI/LFM3-VL-2B#evaluation) · [LFM3 technical report, vision evaluation setup and Table 43](https://arxiv.org/html/2612.00514v1)

Of 51 naturally stopped replies, 49 clicked inside the box and two outside (96.08% conditional accuracy). All 13 length-limited replies failed: 12 had an empty final channel and one ended partway through the first coordinate. Text accuracy was 26/32 and icon accuracy 23/32. The recorded full-panel score remains 49/64. This run does not measure how many cutoffs a larger budget would resolve. As a separate public reference, DeepMind’s text-pointing recipe uses 1.0 with thinking and omits a per-request output cap; the server's own budget still applies. [DeepMind gbench pointing protocol](https://github.com/google-deepmind/gbench/blob/main/docs/evals/screenspot_pointing.md)

## 2026-12-03 · ScreenSpot output budget raised to 4,096

The participant selected a new default of 4,096 output tokens for ScreenSpot-v2 Mobile after the 1,024-token base evaluation recorded 13 truncated replies. Apply the new budget to every one of the 64 fixed targets for the base and SFT evaluations. Each target receives one fresh generation at its original seed. Keep the original 1,024-token run and compare paired outcomes per target. Both protocols use thinking, temperature 1.0, top-p 0.95, top-k 64, the same checkpoint, prompt, images and scorer. AIME, MMLU-Pro and the 208 environment tasks retain their existing data and output allowances. A budget comparison on the base model measures an inference setting; SFT gains require both checkpoints at the 4,096-token budget.

The canonical 206-item report is `private_record/phase1/runs/base-5shot-b200-4k-extended.summary.json`. It retains the 30 AIME and 112 MMLU-Pro responses and links the same 208 environment tasks. All 64 fresh 4,096-token rollouts completed. Accuracy increased from 49/64 (76.56%) to 53/64 (82.81%), a gain of 6.25 percentage points. Seven previous errors became correct and three previous correct answers became errors. All seven gains occurred among the 13 replies that reached the original budget. The new run had zero length-limited replies; the longest used 3,887 tokens. The remaining eleven misses comprised ten out-of-box points and one answer that reported the target could not be located. Text targets scored 29/32 and icon targets 24/32. The per-target comparison records the same image prompt lengths and seeds and both outcomes in `private_record/phase1/runs/base-5shot-b200-screenspot-1024-vs-4096.json`.

## 2026-12-03 · Common 32,768-token output budget

The default candidate output allowance is 32,768 tokens per call for all seven development benchmarks. Thinking and the final answer share the allowance. The served context window is 262,144 tokens. The 4,096-token ScreenSpot run had zero capped responses and a maximum observed generation of 3,887 tokens. The new run samples each of the same 64 ScreenSpot targets once at its original seed and uses the same images, prompts, sampling and scoring. The other six benchmarks already used 32,768 tokens per call. Their existing responses and environment runs carry forward. The new standalone run is `base-5shot-b200-screen32k`; its combined three-benchmark baseline is `base-5shot-b200-32k`.

| Benchmark | Google Gemma 4 12B, thinking | Local base | Local minus Google (percentage points) |
| --- | ---: | ---: | ---: |
| AIME 2026, no tools | 77.50% | 24/30 (80.00%) | +2.50 |
| MMLU-Pro | 77.20% | 88/112 (78.57%) | +1.37 |
| τ², unweighted domain mean | 69.00% | 32.98% | −36.02 |
| τ² airline | 75.00% | 2/10 (20.00%) | −55.00 |
| τ² retail | 77.60% | 7/19 (36.84%) | −40.76 |
| τ² telecom | 54.40% | 8/19 (42.11%) | −12.29 |

Google publishes individual τ² domain scores. The Google mean above is calculated from the three published values. Local τ² also produced 17 successes across 48 tasks (35.42% pooled). Our comparison uses one rollout per task, eight MMLU-Pro test questions per subject with five worked examples, and a frozen greedy Gemma user on τ². The release table does not identify matching task IDs, sample counts or user simulator settings. [Google Gemma 4 technical report, Table 5](https://arxiv.org/html/2607.02770v2#S2.T5)

All 64 fresh ScreenSpot rollouts completed. The 32,768-token run scored 57/64 (89.06%) and the 4,096-token run scored 53/64 (82.81%). Both had zero capped responses. With the higher allowance, two replies exceeded 4,096 tokens and the longest reached 7,908 tokens. The same 64 target IDs, per-item seeds and prompt token counts were verified. 5 previous errors became correct and 1 previous correct answers became errors across these single sampled runs. The full report is `private_record/phase1/runs/base-5shot-b200-32k-extended.summary.json`.

## 2026-12-03 · Customer confirmation in the τ² development baseline

Run `base-5shot-b200-32k-confirmation` uses a frozen local Gemma 4 12B IT customer that waits after approving a change. All 48 τ² development tasks ran again from the initial state, including airline 30. The checkpoint, task IDs, harness revision, 16 workers, seed, sampling and token limits match the preceding run. One independently scored trial per task yielded 5/10 airline, 12/19 retail and 8/19 telecom. The equal-weight mean rose from 32.98% to **51.75%**, and pooled success rose from 17/48 to **25/48**. Replaying the archived conversations offline reproduced all 48 native rewards and their component scores.

Use this customer protocol for paired base and SFT evaluations. The original 48-task results and the one-task pilot remain in their own run directories. Per-task scores and paired changes are under `private_record/phase1/runs/base-5shot-b200-32k-confirmation-extended.agents/support/`. [Customer settings and paired results](../agents/SUPPORT.md#full-development-rerun-with-the-default-customer-instructions)

### Extended base checkpoint results

The frozen Gemma 4 12B IT completed all 414 development tasks at 06:51 UTC on December 3. Each task contributes one rollout under the recorded protocol. The selected checkpoint will be evaluated separately on the reserved final panel.

| Benchmark | Scored / planned | Successful | Benchmark metric |
| --- | ---: | ---: | --- |
| AIME 2026 | 30/30 | 24 | 80.00% exact answer |
| MMLU-Pro, five worked examples per subject | 112/112 | 88 | 78.57% accuracy |
| ScreenSpot-v2 mobile | 64/64 | 57 | 89.06% point-in-box accuracy |
| τ² customer support | 48/48 | 25 | 51.75% equal-weight domain mean |
| AgentHop | 64/64 | 34 | 53.13% answer accuracy |
| SWE-bench Verified | 48/48 | 4 | 8.33% resolved |
| AppWorld | 48/48 | 1 | 2.08% task goal completion |

The SWE format-only replay uses these archived answers to measure the effect of correcting patch headers. The SWE record also breaks down results by whether retrieval supplied a file later modified by the reference patch. [SWE replay and retrieval analysis](SWE.md#replaying-the-rejected-patches-with-corrected-diff-headers)

#### Elapsed time on the local four-B200 server

The first logged model-server launch was at 13:19:47 KST on December 3. The combined scores for all 414 tasks were saved at 15:51:53, after 2 h 32 min. Model serving, simulation and CPU grading overlapped. These are wall-clock intervals and include queueing and any recovery within an interval.

| Scored configuration | Interval (KST) | Elapsed |
| --- | --- | ---: |
| AIME 2026 | 13:22:02–14:04:59 | 42 min 57 s |
| MMLU-Pro, five-shot | 13:22:02–14:04:05 | 42 min 03 s |
| ScreenSpot-v2 Mobile, 32K output | 14:11:16–14:18:56 | 7 min 40 s |
| τ², revised customer instructions | 15:09:27–15:19:17 | 9 min 50 s |
| AgentHop, including a resume | 13:21:45–14:12:37 | 50 min 52 s |
| AppWorld, JSON actions | 13:21:46–15:51:41 | 2 h 29 min 55 s |
| SWE, single diff through official grading | 13:21:47–14:50:52 | 1 h 29 min 05 s |

AIME and MMLU-Pro share a batch. Both elapsed times start at the shared batch lock and end at each dataset's last saved response. ScreenSpot uses its separate 32K run, and τ² uses the revised 48-task run. The SWE header-only replay took a further 40 min 41 s for the 33 previously rejected submissions. The subsequent OpenHands run took 1 h 26 min 07 s from its 17:29:05 launch to the last model-generated patch at 18:55:12. Both recovered Sphinx exports were included in the 48 predictions sealed at 18:55:46. Official grading ran from 18:57:13 to 20:19:10 (1 h 21 min 57 s). The elapsed time from launch through final scores was 2 h 50 min 05 s.

### Published references for AgentHop, SWE-bench Verified and AppWorld

As of December 3, 2026, Google's Gemma 4 release table and 12B IT model card give no scores for these three benchmarks. [Gemma technical report, Table 5](https://arxiv.org/html/2607.02770v2#S2.T5) · [Google model card](https://huggingface.co/google/gemma-4-12B-it)

| Benchmark | Published reference | Comparison with our development panel |
| --- | --- | --- |
| AgentHop | The authors report 64.8% for Gemma 4 31B and 23.6% for Gemma 4 26B-A4B across 1,011 questions. Their results table omits the 12B checkpoint. [AgentHop, Table 2](https://arxiv.org/html/2609.34428v1#S4.T2) | Our 12B run uses 32 single-target and 32 multi-target questions. The published family results use different model sizes and the full set. |
| SWE-bench Verified | Independent Gemma 4 12B references include 30.6% in the K2-Horizon report, 44.2% in the Nanbeige OpenHands evaluation and 47.3% in NVIDIA's Dory report using Harbor sandboxes. [K2-Horizon, Table 34](https://arxiv.org/html/2611.21003v1#S7.T34) · [Nanbeige model card](https://huggingface.co/Nanbeige/Nanbeige4.2-3B#2-benchmark-results) · [NVIDIA, Table 2](https://arxiv.org/html/2611.03998v1#S4.T2) | Our model gets a BM25-retrieved context and one attempt to output a patch for each of 48 issues. It has no shell or test feedback. The native grader rejected 33 submitted patches during application. |
| AppWorld | The official leaderboard snapshot contains 26 entries and no Gemma entry. The original ReAct + GPT-4o baseline reports 48.8% Test-Normal and 30.2% Test-Challenge task goal completion. [Leaderboard records](https://github.com/StonyBrookNLP/appworld-leaderboard/blob/e903f4aa1c0d34856219a042cb7990b556410373/experiments/outputs/_leaderboard.json) · [AppWorld, Table 3](https://aclanthology.org/2024.acl-long.850.pdf#page=8) | We score 48 dev tasks with one JSON API action per turn. LIBRA also evaluated a Gemma 4 12B on AppWorld, measuring tool retrieval with Recall and NDCG. [LIBRA evaluation metrics](https://arxiv.org/html/2611.05445v1#S4.SS1) |

CoEvoke provides a controlled SWE-bench Verified comparison on all 500 issues with Gemma 4 12B IT and explicit thinking disabled. The single agent solved 11.8% and the multi-agent system solved 17.8%. Both received the same aggregate tool, model-call and token budgets. [CoEvoke, Figure 4a and evaluation design](https://arxiv.org/pdf/2610.14021#page=9)

## 2026-12-03 · Multi-turn SWE evaluation and AppWorld comparison

The pre-SFT Gemma 4 12B IT checkpoint resolved **16/48 SWE issues (33.33%)** with one OpenHands trajectory of up to 50 iterations per issue in `base-openhands50`. The initial grading pass recorded 15/48 (31.25%). A one-issue official regrade with named pytest output confirmed the Sphinx-9711 pass on the same patch. The same 48 issues yielded 4/48 for a single verbatim diff and 11/48 after correcting its diff headers. OpenHands kept nine baseline wins, gained seven and lost two. All 41 nonempty patches applied. The adjudicated pre-SFT score includes this named-test verification. [Results and paired file-retrieval analysis](SWE.md#december-3-baseline-on-the-48-development-issues)

The 11 issues that reached the original 50-turn cap received one fresh trial each with up to 100 turns. The original run solved 1/11. On the fresh trajectories the official grader recorded the same 2/11 wins at their 50-turn boundary and at their final state. Neither win required a step beyond 50. Carrying forward the other 37 verified outcomes gives 17/48 (35.42%) for this mixed evaluation. [Turn-budget comparison](SWE.md#100-turn-follow-up-on-issues-that-reached-50-turns)

On the same 48 AppWorld dev tasks, `base-appworld-react50` scored **28/48 (58.33% TGC)** versus **1/48 (2.08%)** for the JSON agent. One trajectory per method and task used the same pre-SFT weights, simulator and decoding settings. Python ReAct gained 27 tasks, retained the original pass and had zero paired losses. Both agents failed 20 tasks. The revised agent used a worked prompt, a persistent Python interpreter and a 50-step cap. It passed 200/246 official requirements versus 107/246 and used 620 model replies versus 3,272. Independent grading from the 48 saved final worlds reproduced the recorded results. Active dev evaluation took approximately 34 min 4 s across the pilot and continuation, or 99 min 40 s including the interval between stages. [Paired results, timing and artifact paths](APPWORLD.md#full-development-results-on-december-3) · [Four-task trace audit](APPWORLD.md#four-scenario-pilot-on-december-3)

For future multi-turn RL, the independent SWE-smith and AgentWorldModel training pools need executable, resettable fixtures and a grader. Each episode should start from a clean state with the same model-facing action conventions used for evaluation. In Halo environmental GRPO, `max_turns` limits one episode and `num_generations` sets the number of independent training episodes per prompt. The trainer compares terminal rewards within each group and updates the sampled assistant turns. A separate per-episode token budget can bound training cost. The held-out SWE and AppWorld development and final tasks are reserved for evaluation. The current SFT recipe trains on its own demonstrations. [Multi-turn GRPO](../../../agent-docs/training-methods/async-grpo/README.md) · [Episode budgets](../../../agent-docs/training-methods/async-grpo/episodes.md)

## Adding an entry

Use a dated heading and a distinct run name for each new method or protocol. Record the question being tested, what changed from the preceding run, the checkpoint and data revision, decoding and training settings that changed, and the raw artifact paths. When a run stops early, record its coverage and the reason. When it finishes, add measured results and the decision they informed.

## First common SFT on four B200s

The December 4 run uses the original Gemma 4 12B IT, full-parameter BF16 Halo FSDP2 and one sequence per GPU with eight accumulation microsteps. Each of the 125 optimizer updates sees 32 training sequences. AdamW warms up for five updates at a peak LR of `1e-5`, holds the plateau to update 112, and linearly decays to zero over the last 13 updates. Checkpoints 32, 64 and 96 rotate. The last retained pair is 112 (before the cooldown) and 125. Only checkpoint 125 is passed to the seven-benchmark evaluation on the same 414 development tasks.

| Domain | Sequences | Rendered tokens | Supervised tokens | Longest sequence |
| --- | ---: | ---: | ---: | ---: |
| Software | 1,000 | 19,052,833 | 3,646,245 | 32,735 |
| Support | 1,000 | 10,877,677 | 288,839 | 32,638 |
| Research | 800 | 4,840,099 | 1,314,903 | 26,674 |
| App | 1,200 | 5,666,324 | 2,935,271 | 22,468 |
| **Total** | **4,000** | **40,436,933** | **8,185,258** | **32,735** |

SWE uses 850 SWE-smith and 150 SWE-Gym successful issue trajectories in their published action formats. Support uses 334 airline, 333 retail and 333 telecom correct target turns with prior dialogue as context. Research mixes 250 OpenSeeker, 200 OpenResearcher, 150 SimpleDeepSearcher and 200 SPIQA examples. App and screen use mixes 400 EnvScaler, 200 ALFWorld, 200 WikiTableQuestions and 400 AndroidControl. The EnvScaler success evidence comes from recorded successful mutations and the source agent’s termination signal. The source selection manifests and RL ID reservations are under `private_record/phase1/sft-main-parts/`.

The native output head projects the preceding hidden state for each scored token. The complete prompt remains available to every decoder layer. On real base weights a text and an image sample reproduced the dense projection’s loss within 0.000001 and passed the sampled gradient check. Both the dense and gathered-head four-GPU preflights completed an optimizer update with real training sequences up to 34,013 tokens. The primary run and preflight logs live in `private_record/phase1/jobs/main-sft-dec04/`. [Configuration](../sft-main.yaml) · [Training entry point](../run_main_sft.sh)

The participant stopped the 125-update run after update 55, before its planned evaluation. Its rolling step-32 checkpoint was removed. The original logs and frozen data remain available for comparison.

## Three-epoch SFT on four B200s

The December 4 run restarts from the original Gemma 4 12B IT. Each epoch covers 6,400 sequences, comprising 1,600 software, 1,600 support, 1,280 research and 1,920 app sequences. Each optimizer update uses 32 sequences over four data-parallel ranks and eight accumulation microsteps. The trainer shuffles once per epoch, then groups nearby lengths across the four ranks within each update.

| Domain | Sequences per epoch | Rendered tokens | Supervised tokens | Longest sequence |
| --- | ---: | ---: | ---: | ---: |
| Software | 1,600 | 31,512,204 | 6,047,110 | 32,735 |
| Support | 1,600 | 17,268,420 | 460,564 | 32,638 |
| Research | 1,280 | 9,200,336 | 2,446,799 | 27,195 |
| App | 1,920 | 9,414,747 | 5,021,928 | 24,549 |
| **Total** | **6,400** | **67,395,707** | **13,976,401** | **32,735** |

The software mix contains 1,360 SWE-smith and 240 SWE-Gym issues. Two earlier software rows were replaced during review. The final mix retains 998 of the original 1,000 software rows and the other three domains retain all earlier rows. Four pairs of distinct inherited SWE issues share a canonical reference edit within SFT. None of the added issues introduces another such duplicate. The fixed software and support RL reservations match the originals byte for byte.

AdamW uses a peak learning rate of `1e-5`, a 20-update linear warmup, a plateau through update 540 and a final 60-update linear decay to zero. The model is saved at updates 200, 400, 540 and 600. Checkpoints 540 and 600 also include optimizer, scheduler and random-generator state for exact continuation. Each assistant target retains the existing native Gemma thinking and tool-call format and the 32,768-token per-call limit.

The evaluation launcher uses only checkpoint 600 and the same 414 paired development tasks, with one sampled trajectory per task. The seven scores, paired changes and artifact digests are written to `private_record/phase1/runs/sft-6400-3ep-step600.selected/seven-scores.json`. Training logs live in `private_record/phase1/jobs/sft-6400-3ep/`, and the selected row IDs and measured token counts live in `private_record/phase1/sft-6400/`. [Training configuration](../sft-main.yaml) · [Workflow](../run_main_sft.sh)

At 02:54 KST the run had reached update 190/600. Mean training loss was 0.8353 on updates 1–20, 0.6150 on 21–50, 0.5894 on 51–100, 0.5308 on 101–150, and 0.5821 on 171–190. These are unweighted means of the logged update losses. Development scores are measured after checkpoint 600.

### December 4 · Evaluation scheduling for checkpoint 600

The launcher starts the following generation pools together. Three B200s each serve up to 48 active candidate sequences. The fourth serves the frozen τ² customer with up to 32 active sequences. The candidate uses the selected sampling, thinking, per-call length and seed settings. Each of the 414 fixed development tasks receives one trial.

| Benchmark | Tasks | Generation workers | Independent verification |
| --- | ---: | --- | --- |
| AIME | 30 | Shared pool of 64 across the first three rows | Score the final answer |
| MMLU-Pro | 112 | Same shared pool, five examples per subject | Score the selected option |
| ScreenSpot-v2 Mobile | 64 | Same shared pool | Check the point against the target |
| AgentHop | 64 | 24 | Use the native task scorer |
| τ²-bench | 48 | 24, with a separate frozen customer | Use the native reward and equal-weight domain mean |
| SWE-bench Verified | 48 | 16 OpenHands workspaces, up to 50 iterations each | 8 CPU workers in the grading guest |
| AppWorld | 48 | 16 Python ReAct processes, up to 50 steps each | 4 CPU processes replay the native checks on saved final worlds |

SWE grading starts as soon as the SWE generation process exits successfully and seals its predictions. AppWorld verification starts when its producer finishes and saves all scores. Both can overlap the remaining generation stages. The launcher releases the GPU servers when the final generation stage exits. A CPU-only resume can reuse sealed predictions. Stage start and end times, dependencies and exit codes are in `stages.json`.

On the selected 48 baseline AppWorld worlds, verification took 20.360 seconds with the earlier serial verifier and 5.171 seconds with four processes. The two result files matched byte for byte, including per-task check counts. The timings and both outputs are under `private_record/phase1/jobs/appworld-verify-workers-20261204/`. The paired eight-patch SWE replay measured only native grading. Total wall time for the new seven-benchmark evaluation will be measured on checkpoint 600. [SWE grader measurements](SWE.md#native-grader-throughput)

## December 4 · Three-epoch SFT results on the selected development panel

The full-parameter run completed 600 updates on 6,400 sequences over three epochs. Trainer runtime was 5 h 14 min 41 s. The first 20 updates averaged 0.8353 training loss and the last 20 averaged 0.4041. Overall training loss was 0.4978. The paired evaluation ran from 06:30:31 to 08:06:42 KST on December 4 (1 h 36 min 11 s). All 414 task scores are present. The τ² worker resumed after an empty assistant message and completed its missing outputs.

| Benchmark | Base | Checkpoint 600 | Change (pp) |
| --- | ---: | ---: | ---: |
| AIME 2026 | 24/30 (80.00%) | 6/30 (20.00%) | -60.00 |
| MMLU-Pro | 88/112 (78.57%) | 52/112 (46.43%) | -32.14 |
| ScreenSpot-v2 Mobile | 57/64 (89.06%) | 0/64 (0.00%) | -89.06 |
| τ²-bench | 25/48 (51.75%) | 11/48 (22.46%) | -29.30 |
| AgentHop | 34/64 (53.12%) | 9/64 (14.06%) | -39.06 |
| SWE-bench Verified | 16/48 (33.33%) | 2/48 (4.17%) | -29.17 |
| AppWorld dev | 28/48 (58.33%) | 2/48 (4.17%) | -54.17 |

For τ² the fractions count pooled successes and the percentages give the equal-weight mean across the three domains. The other percentages are the fractions shown. Scores declined in every benchmark. The checkpoint selection panel used the original prompts, candidate decoding policy, task IDs and native scoring rules.

The saved standalone responses contain a nonempty parsed reasoning field for 206/206 base replies and 26/206 checkpoint replies. For ScreenSpot, reasoning appeared in 64/64 base replies and 1/64 checkpoint replies. Median generated length fell from 385 to 13 tokens. The scorer accepted the coordinate format in 27 checkpoint answers and none of those points fell inside the target. In a separate diagnostic, 48 replies contained exactly one parenthesized integer coordinate pair anywhere in the visible answer. Only two of these pairs lay inside the target. The paired score uses the original extraction rule. This evidence shows changes in output format and localization. The underlying training or checkpoint cause has yet to be isolated.

The paired scores, per-task gains and losses, and source artifact digests are in `private_record/phase1/runs/sft-6400-3ep-step600.selected/seven-scores.json`. Standalone raw responses are in the sibling `sft-6400-3ep-step600-extended.responses/` directory. Training checkpoints were retained at updates 200, 400, 540 and 600.

## December 4 · Diagnosis of the checkpoint 600 regression

The checkpoint changed the first token the model selects on the native thinking prompt. The original Gemma template sets a thinking instruction and ends an initial user prompt at the model-turn header. The model must generate the opening channel token itself. In direct Hugging Face inference, seven fixed prompts had identical input token hashes at all five checkpoints. The prompts covered two ordinary text requests, two AIME questions, one MMLU-Pro question and two screenshots. The first optimizer checkpoint was saved after one epoch, so the precise onset within the first 200 updates is unknown.

| Checkpoint | Median model probability of the thinking-channel opener | Greedy opener |
| --- | ---: | ---: |
| Base | 99.999964% | 7/7 |
| 200 | 0.265539% | 0/7 |
| 400 | 1.122493% | 0/7 |
| 540 | 0.136036% | 0/7 |
| 600 | 0.006361% | 0/7 |

The production training renderer marked all rows as thinking-enabled. Across 6,400 training examples, its 53,379 supervised assistant calls included 38,909 calls where the model had to choose its first channel. Only 2,355 of those targets (6.05%) opened a nonempty native thought. The other 36,554 started with visible text or an action. Of the 14,470 calls following a prefilled post-tool reasoning header, 14,443 supplied a rationale and 27 immediately closed it. Applying the training collator to real rows in all 18 source and message-type combinations reproduced these conventions. The all-turn fraction of calls with recorded reasoning (31.47%) masks the much lower frequency at the particular token decision that failed. Native thought spans occupied 6,775,477 of the 13,976,401 supervised tokens (48.48%). The initiation imbalance persists even though many loss-bearing tokens were reasoning.

All 33,311 SWE assistant targets followed a user-role message. All used visible output and 32,933 included a literal `<function=...>` action. The selected OpenHands evaluation uses structured tool calls and tool observations. After SFT the number of nonempty final patches fell from 41 to 24 of 48, and the median trajectory length fell from 30 to 17.5 turns. All 640 Android demonstrations targeted pixel-coordinate JSON or scroll actions. ScreenSpot requests a point on a 0–1000 scale. Of 48 checkpoint responses containing exactly one coordinate pair, two hit the target using its requested scale, and four hit it under a retrospective pixel interpretation. The original score remains 0/64. These comparisons establish a data-format mismatch and changes in model behavior. They do not apportion the seven score drops among causes.

The model loaded all 677 saved BF16 tensors with matching shapes. All 11,959,730,224 parameters were finite. The tokenizer vocabulary, original Jinja template, and processor configuration were byte-identical between the base and final export. The 206 paired standalone requests used the same seed and prompt-token length. A real preflight had matched dense and gathered-head training loss within 0.000001 on text and image controls. The trainer's per-step attended-token counts matched a replay of all 600 scheduled updates. These checks support the diagnosis that training changed the learned response convention. They do not establish how much changing the learning rate, epoch count, or any single data source would recover.

A controlled ScreenSpot check used the first eight fixed items and checkpoint 600. With single-item greedy decoding and a 2,048-token total budget, the ordinary and forced-thinking arms each scored 0/8. Forcing only the native thought header increased strict visible coordinate-format matches from one to six. Seven of eight forced replies finished. In a separate batched run, the ordinary arm also scored 0/8 and all eight replies finished. Extending only the four capped forced continuations from their exact token prefixes up to 8,192 total tokens gave 1/8 for the forced arm, with one reply still capped. The original paired benchmark used sampling and the full 32,768-token budget. This diagnostic isolates the effect of the prefix on these eight items.

The private audit files are in `private_record/phase1/jobs/sft-target-distribution-6400/` and `private_record/phase1/jobs/checkpoint-thinking-probe-20261204/`. The first contains row-level distribution and collator checks. The second contains the matched inputs, token probabilities and decoded outputs. The scores above remain those from the original one-trial, 414-task evaluation.

For the next thinking-enabled pilot, use real rationale-bearing targets to teach native channel initiation. Give direct-answer examples their matching thinking-off prompt, or omit those turns from the thinking-on objective. Map SWE textual actions and simulated feedback to the same tool schema and observation roles used in evaluation, retaining only examples that can be replayed with those semantics. Use a held-out grounding check with the same coordinate convention. Compare base and early updates on matched development inputs before budgeting another full run.

## December 4 · Thinking-channel supervision and recovery checks

All 6,400 training conversations received the thinking instruction. The implemented training renderer set it unconditionally. The collator excluded the prompt and tool observations from the loss. The source provided a rationale for only some responses. Every direct target therefore trained the model to prefer an immediate visible answer or action in a context that requested thinking.

| Supervised target when rendering a response | Responses per epoch | Channel opener in loss | Channel closer in loss |
| --- | ---: | --- | --- |
| Starts a thought after a model header | 2,355 | Yes | Yes |
| Continues a thought header supplied after a tool | 14,470 | In prompt | Yes, including 27 empty thoughts |
| Direct text or action after the model header | 36,554 | Absent | Absent |

The native opening token received 2,355 positive labels per epoch and the closer received 16,825. Long SWE trajectories contributed 33,311 direct targets from 1,600 rows. Thinking occupied 48.48% of loss-bearing tokens, but the model was taught to initiate it on only 6.05% of responses that started at the model-turn header. At the first supervised assistant position of conversations whose initial reply was selected, 1,600 of 4,800 targets opened a thought. The aggregate 6.05% includes later turns. The separate conditions matter when interpreting a first-token probe. The production renderer also retained 10,697 context-only reasoning occurrences across AReaL prefixes before their final user turn, where stock rendering normally drops that history.

We compared checkpoint 600 on the original fixed standalone prompts with an ordinary generation and a continuation after the exact three-token native thought header. Both arms used the same per-question seed, one sample, temperature 1.0, top-p 0.95, top-k 64, and a 32,768-token answer budget including the prefix. Scoring used only the visible answer. The original development scores remain in the preceding section.

On the 112 five-shot MMLU-Pro items, the archived base scored 88, the archived checkpoint and new ordinary checkpoint both scored 52, and the forced checkpoint scored 55. Across the two new arms, 16 answers became correct and 13 became incorrect. Eleven forced responses ended inside a thought and six attempted a tool call on this tool-free task. Only 95 yielded a final letter. With matched seeds and prompt IDs, the ordinary rerun and archived checkpoint agreed on 80 extracted answers, illustrating the sampling variability of comparisons across serving runs. Raw outputs, protocol and paired scores are in `private_record/phase1/jobs/forced-mmlu-step600-20261204/`.

On all 30 AIME questions, the archived base scored 24 and the archived checkpoint scored six. The new ordinary arm scored five and the forced arm scored nine. Four questions became correct and none became incorrect. The median answer length rose from 1,286.5 to 11,546.5 tokens. The ordinary arm emitted zero native openers. The native parser recovered a nonempty reasoning field in five ordinary samples that emitted a closing delimiter without an opener. The forced arm had 30 nonempty reasoning fields. Five ordinary and four forced responses reached the token limit. The installed vLLM Gemma parser was replayed on all 60 AIME and all 224 MMLU-Pro outputs. Evidence for AIME is in `private_record/phase1/jobs/aime-prefix-step600-20261204/`.

An exploratory CPU check averaged all 677 saved tensors at equal weight between the base and checkpoint 600, computing the average in FP32 before storing BF16. On four simple text prompts, the greedy first token opened a thought 4/4 for the base, 0/4 for step 600 and 1/4 for the midpoint. On the four shortest original pilot holdouts (56 supervised tokens), token-weighted NLL was 3.316, 0.757 and 0.508, respectively. These measure different behaviors. Neither probe measures downstream task accuracy for the midpoint. The exact inputs and results are in `private_record/phase1/jobs/sft-midpoint-rescue-20261204/`.

### Implications for the next pilot

Gemma's SFT guide pairs the thinking instruction with a reasoning target. The 12B direct-answer inference prompt uses thinking off and supplies an empty, closed channel. The guide describes declining reasoning use when fine-tuning on direct answers alone and suggests generating rationale-bearing examples and checking their final answers. Amazon independently measured a large math retention loss on Nova 2 Lite when reasoning-bearing training coverage fell. Their LLaVA-CoT ablation measured 66.6%, 21.7%, 3.3% and 2.5% on the math control at 75%, 50%, 25% and 0% reasoning coverage. Those are example-level rates in a different model and dataset. [Gemma dataset formatting](https://gemma.ai/tuning/datasets-formatting/#3-training-with-thinking-tokens) · [Amazon Nova study](https://aws.amazon.com/blogs/machine-learning/exploring-self-distilled-reasoning-for-supervised-fine-tuning-with-amazon-nova/)

Halo's standard SFT guide recommends matching training and serving templates and suggests 2.5e-6 to 5e-6 for a large full-parameter run. Our run used 1e-5, three epochs and final-only benchmark evaluation. Training loss fell from 0.835 to 0.404 across the first and last 20-update windows. Halo also provides teacher and self-distillation as separate trainers, including an optional frozen-reference KL term for self-distillation. Our configuration used plain assistant-token NLL. The contribution of the learning rate and epoch count requires controlled comparisons. [Halo SFT guide](../../../human-docs/training-methods/sft.md) · [Halo distillation](../../../human-docs/training-methods/distillation.md)

For a new pilot, start with the original IT weights. Align each prompt mode, target and history with the served token sequence. Retain verified reasoning and native tool actions in the thinking-on pool. Use the native non-thinking prompt for direct answers and opaque trajectories, or omit them when their actions cannot be replayed. Count the training signal by response and source as well as by row and token. Use training-only prompts for any new demonstrations. Test a fixed, disjoint development panel at early updates and compare against the base on task accuracy, valid tool outputs, and channel use before extending training.

## December 4 · Serving-aligned thinking data

The local dataset at `private_record/phase1/sft-native-served` contains 3,931 distinct source conversations or issue prefixes. Each of its 21,792 training rows ends at one selected assistant decision. The input contains the available history for that decision. Only the generated response receives labels. The separate test split retains the 16 historical pilot examples. This entry records data preparation. Downstream benchmark scores for this selection are pending.

| Domain | Sources (source conversations) | Source conversations | Supervised decisions | Supervised tokens |
| --- | --- | ---: | ---: | ---: |
| Software engineering | NVIDIA Open-SWE-Traces (400) | 400 | 4,594 | 2,687,130 |
| Customer support | AReaL τ² SFT (1,531) | 1,531 | 1,531 | 452,176 |
| Research | OpenSeeker (400), OpenResearcher (320), SimpleDeepSearcher (240) | 960 | 6,465 | 2,439,806 |
| App use and grounding | EnvScaler (640), CLEAR AppWorld (80), AiTZ (320) | 1,040 | 9,202 | 4,787,799 |
| Total | | 3,931 | 21,792 | 10,366,911 |

**Serving and loss.** All 16,798 selected decisions from the parent thought-only dataset passed. The three additions contributed 4,994 decisions. Every target has a nonempty source rationale. Each measured prompt uses the stock pinned Gemma processor with thinking enabled and the history fields sent by that domain's evaluation client. The checks compare prompt token IDs before the first generated token and verify the response through its native stop. At a tool continuation the server can supply the thought opener, even after an earlier action that included visible commentary. The labels begin after the supplied tokens. The maximum measured input plus target was 33,959 tokens, including expanded image tokens where applicable. The longest individual generated target was 15,382 tokens. The admission ceilings were 262,144 and 32,768 respectively. Exact row deduplication removed zero rows. The full stored-data check reloaded and collated all 21,792 rows. In 3,155 responses the model generates the native thought opener, including all 3,155 opportunities where the prompt leaves that choice to the model. In 18,637 the serving prompt already contains the opener. All 21,792 targets supervise a nonempty rationale and its closer.

**Software.** The 400 distinct issues cover 64 repositories. The upstream source marked the full runs solved. The selector retained only the initial sequence with supported actions and corresponding observed results. It mapped those actions to the local OpenHands tool definitions and checked argument types and result binding for 6,393 calls. Among the selected issues, 139 include a supervised successful write to a file in the upstream model patch, 107 include a supervised test invocation, and 77 include an explicit passing test summary. In 18, an observed diff already matches the final patch's changed files and lines. Zero prefixes reach the evaluation agent's finish action. These are examples of exploration, editing and testing. The source check covered all 500 Verified issues, 3,000 reserved SWE-smith issues, all 2,438 SWE-Gym issues and prior SFT groups using identifiers, edit signatures and text similarity. The selector uses 18 DeepSeek OpenHands and 382 Qwen mini-SWE-agent records. Derived examples use a filtered prefix, adapted tool schema and mapped workspace paths. [NVIDIA Open-SWE-Traces, Ahmad et al.](https://huggingface.co/datasets/nvidia/Open-SWE-Traces/tree/4fa4c2ae9afc6b397bc50391d43450c79993c138) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

**Apps.** The 80 CLEAR AppWorld train tasks passed all 424 official checks on each of two independent local replays. Only the first real Python action has recorded private reasoning, so each task contributes one supervised decision. The ten assistant turns in the evaluation prompt's demonstrations remain context. Task and scenario checks cover all official held-out splits and 10,000 reserved RL instructions. One included train task also serves as an unscored wiring check. The 320 AiTZ train episodes each supply one distinct pre-action screenshot, its annotated rationale and a ScreenSpot-format point in the 0–1000 coordinate system. Source image, tap and box geometry were independently checked for all 320. Fifteen were also visually inspected. EnvScaler supplies the other 8,802 app decisions using its original tools. Counts for research and EnvScaler reflect transfer data and their original task interfaces. [CLEAR replay records](https://github.com/awslabs/CLEAR/tree/27babb5d1de72c8a679f5d9bb938b16fa4665e17/training_data/appworld/replay) · [AiTZ snapshot](https://huggingface.co/datasets/leosltl/Android-in-the-Zoo-mirror/tree/fc980b44955942da3a1fa69f659e1ae1a4c35d46)

The dataset directory includes `selection.json` for source and domain totals, `provenance.jsonl` for the source ID, selected turn, token lengths and row digest, and `validation.json` for the storage checks. The source manifests and replay evidence are in the sibling `sft-native-parts` directory. The selection retains eligible turns without equalizing domain or trajectory weights.

## December 4 · App and GUI mix at 6,000 decisions

The selected dataset is `private_record/phase1/sft-native-app6k`. It contains 18,590 training rows from 3,931 source conversations and 16 separate pilot holdouts. The software domain contributes 4,594 rows (24.7%), customer support 1,531 (8.2%), research 6,465 (34.8%) and app use plus GUI grounding 6,000 (32.3%). All 80 CLEAR AppWorld decisions and all 320 AiTZ screenshots remain. EnvScaler contributes 5,600 decisions from the same 640 tasks. Each task has four to nine selected decisions. The sampler retains both endpoints and spreads the intermediate decisions over the trajectory. Each decision retains its original history. All 3,202 removed rows came from EnvScaler. All retained row hashes matched the original selection. The serving-prefix and response-label checks passed on all 18,590 stored rows covering 8,949,953 supervised tokens. This is a dataset selection, with downstream scores pending.

The cross-domain text audit compares the actual stored training messages against the 414 scored development cases and the 328 reserved agent cases. It reads bare problem statements, questions, task instructions, customer reasons for calling and screenshot target descriptions. It checks normalized equality, word-five-gram Jaccard similarity of at least 0.8, and containment of a longer complete reference within a training field. Short GUI labels require the image to identify a task. The recorded candidate was the label “continue” in ScreenSpot and an assistant reasoning field “Continue.” in a text-only OpenResearcher trajectory about environment diagrams. These represent distinct tasks. Existing source checks also cover screenshot identity and similarity, SWE issue and edit signatures, and AppWorld splits and scenarios. These checks concern the frozen local panels and their available source evidence. Semantic paraphrases and undisclosed competition items are outside the text audit's coverage.

Run `python competition/gemma12b/check_native_panel_overlap.py` in the prepared B200 environment to regenerate `panel-overlap.json` in the selected dataset directory. Selection totals and row-level validation are in `selection.json` and `validation.json`.

## December 4 · One-epoch thinking-aligned SFT and final quick panel

The run starts from the original Gemma 4 12B IT weights and uses 18,590 decisions from `sft-native-app6k`. The full-parameter BF16 recipe uses a random sampler, four B200 ranks, one sample per rank per microbatch, and eight accumulation steps. The learning rate warms up linearly for 20 optimizer updates and then stays at 2.5e-6 through the end of the epoch. The final checkpoint is designated for one evaluation of the frozen quick panel using local vLLM, native thinking, the original item seeds and the 32,768-token response budget. The panel contains four AIME items, 14 five-shot MMLU-Pro items and eight ScreenSpot tasks. Archived base scores on those items were 4/4, 11/14 and 7/8. The run configuration is in `sft-native-app6k.yaml`, with logs under `private_record/phase1/jobs/sft-native-app6k-1ep`.

### Resumable checkpoints and the step-200 decision

The participant stopped the original final-only run after 44 completed updates and restarted from the original IT weights. The replacement uses the same data, sampler, seed, four B200s, batch size, 20-step warmup and constant 2.5e-6 learning rate. The first training process has a hard cap of 200 optimizer updates. It writes the policy weights, all four optimizer shards, scheduler, trainer state and rank RNG states to `checkpoints-native-app6k-resumable/checkpoint-200` under the phase directory. After the process exits, `quick_checkpoint_eval.py 200` checks checkpoint completeness and scores the fixed 26 items. The workflow holds at that point for the continuation decision. Resumed training uses `--resume_from_checkpoint` with the full checkpoint. Logs and paired evaluation scores are under `private_record/phase1/jobs/sft-native-app6k-resumable/`.

The restarted run stopped at optimizer update 200 after 1 h 48 min 39 s of training including the step-200 save. Mean training loss was 1.286 across updates 1–10 and 0.638 across updates 191–200. The checkpoint integrity check found the weights, four optimizer shards, optimizer metadata, scheduler, trainer state and four RNG states. The quick evaluation finished at 16:47 KST on December 4. Each of the 26 candidate responses included nonempty parsed reasoning and a nonempty visible answer, with a normal stop and no output cap.

| Frozen quick panel | Original IT | Previous SFT (step 600) | Thinking-aligned SFT (step 200) |
| --- | ---: | ---: | ---: |
| AIME | 4/4 | 0/4 | 4/4 |
| MMLU-Pro | 11/14 | 5/14 | 12/14 |
| ScreenSpot | 7/8 | 0/8 | 4/8 |
| Total | 22/26 | 5/26 | 20/26 |

Training remains stopped at step 200 under the participant's performance gate. The two-answer deficit on this sampled panel comprises three fewer ScreenSpot hits and one additional MMLU-Pro answer relative to the base. All four GPUs were released after evaluation. The paired counts are in `private_record/phase1/jobs/sft-native-app6k-resumable/quick-comparison-200.json`. Item-level predictions and reasoning are archived under `private_record/phase1/runs/sft-native-app6k-resumable-step200-quick.responses/`.

### Step-200 quick agent evaluation

The held step-200 checkpoint completed one trial on each of 18 frozen development tasks. Task IDs were selected before reading paired outcomes. SWE uses the first case in panel order from each of SymPy, Matplotlib, scikit-learn and xarray. Support uses the first two cases from each domain. AgentHop uses the first two single-target and first two multi-target cases. AppWorld reuses the previous four-scenario pilot. Each paired baseline and previous-SFT count below uses these exact IDs.

| Agent benchmark | Cases | Original IT | Previous SFT (step 600) | Current SFT (step 200) |
| --- | ---: | ---: | ---: | ---: |
| SWE-bench Verified, OpenHands 50, resolved | 4 | 2 | 0 | 0 |
| τ², frozen greedy base customer, official success | 6 | 4 | 2 | 5 |
| AgentHop, native accuracy | 4 | 2 | 0 | 0 |
| AppWorld dev, Python ReAct 50, task goal completion | 4 | 1 | 0 | 0 |

All four SWE trajectories reached the 50-iteration limit. Three produced an empty patch. The nonempty SymPy patch failed the official resolution criteria. The upstream grader reported zero infrastructure errors. The τ² candidate scored 2/2 airline, 2/2 retail and 1/2 telecom. In AgentHop, two episodes submitted answers, one ended at the token limit and one exhausted the tool budget. The AppWorld agent reported completion on all four tasks. An independent check of the persisted worlds reproduced 15/21 passing requirements, with at least one unmet requirement on every task. These small panels support paired diagnostic comparisons. The full 208-task agent panel has not been scored for this checkpoint.

The exact subset, paired item scores, transcripts, patches and official reports are under `private_record/phase1/jobs/quick-agents-step200/`. The checkpoint remains at update 200.

### December 4 — Gemma 4 31B IT on customer support and app use

The unmodified `google/gemma-4-31B-it` checkpoint (Hub revision `842da3794eaa0b77d5f08bae87a17459d91ff475`) ran once per task on the same development IDs as the 12B IT baseline. The candidate used its own tokenizer, chat template and generation config, with thinking enabled, temperature 1.0, top-p 0.95, top-k 64, a 262,144-token context and up to 32,768 output tokens per call. Three B200s served 31B replicas. The fourth served the same greedy 12B IT customer with the confirmation instructions in τ². Both benchmarks ran concurrently.

| Benchmark | Original 12B IT | Original 31B IT | Paired gains / losses | 31B elapsed from evaluation launch |
| --- | ---: | ---: | ---: | ---: |
| τ²-bench, domain macro success | 25/48 · 51.75% | 30/48 · 63.68% | 9 / 4 | 38 min 5 s |
| AppWorld dev, Python ReAct 50, task goal completion | 28/48 · 58.33% | 43/48 · 89.58% | 16 / 1 | 8 min 58 s including independent verification |

The 31B support agent completed 7/10 airline, 13/19 retail and 10/19 telecom tasks. The last telecom conversation finished after the other 47 had been scored. All 48 AppWorld final states reproduced their original per-requirement grades under independent verification. Elapsed times exclude model download and server initialization. The serving command, model identity, stage timings, task evidence and paired scores are under `private_record/phase1/runs/base31b-it-tau-app/`.

### December 4 — Gemma 4 E4B IT on customer support and app use

The unmodified `google/gemma-4-E4B-it` checkpoint at revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` completed the same 48 τ² and 48 AppWorld development tasks as 12B IT and 31B IT. E4B used its own tokenizer and chat template, its native 131,072-token context, thinking enabled, temperature 1.0, top-p 0.95, top-k 64 and a 32,768-token output limit per call. E4B generated all evaluated actions. The frozen 12B IT customer generated the other side of the τ² conversation at temperature zero.

| Benchmark | E4B IT | 12B IT | 31B IT |
| --- | ---: | ---: | ---: |
| τ², domain macro success | 20/48 · 39.82% | 25/48 · 51.75% | 30/48 · 63.68% |
| AppWorld dev, Python ReAct 50, task goal completion | 7/48 · 14.58% | 28/48 · 58.33% | 43/48 · 89.58% |

E4B completed 3/10 airline, 12/19 retail and 5/19 telecom tasks. The customer simulator hit its output limit and returned an empty message on the first attempt at retail/86. The harness produced no score for that attempt. The runner preserved the other 47 completed trials and restarted retail/86 with the same settings; its scored trial failed. Independent AppWorld grading reproduced all 48 scores. The run artifacts are under `private_record/phase1/runs/base-e4b-it-tau-app/`.

### December 4 — Looped Gemma 4 12B IT at initialization

The converted model reuses the original 48 physical layers. Layers 1–12 produce the common anchor, layers 13–36 run one, two or three times, and layers 37–48 produce the final representation. Each subsequent pass can read two residual-update messages from the preceding pass. All 48 new readers start with zero gain and forget heads. The base weight shard is byte-identical to the pinned Google release. The conversion and evaluation implementation is in commit `7d5666f4`. [Architecture and reproduction instructions](../looped/README.md)

On a B200 in BF16, all three depths matched the stock checkpoint exactly across the whole vocabulary on the text and image probes. This covered a full forward without caching, the cached prefill and three incremental decode positions. The observed decoder-layer visits and independent KV slots were 48, 72 and 96. The native vLLM endpoints also matched the stock endpoint on all 16 greedy output tokens and all top-five log probabilities over two text requests, including a reused prefix. A separate backward probe produced nonzero first-step gradients on the gain and forget weights of every reader. All scored runs used the original step-zero checkpoint.

Each depth ran once per task on the frozen 48-task τ² panel, with its own B200 and a fourth B200 serving the shared greedy original Gemma 4 12B IT customer. Candidate sampling and customer confirmation instructions matched the previous baseline. Domain macro success weights airline, retail and telecom equally. Per-task success and macro success therefore have different denominators.

| Candidate | Airline | Retail | Telecom | Total | Domain macro |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original 12B IT, previous run | 5/10 | 12/19 | 8/19 | 25/48 | 51.75% |
| Looped, 1 pass | 5/10 | 14/19 | 9/19 | 28/48 | 57.02% |
| Looped, 3 passes | 6/10 | 15/19 | 6/19 | 27/48 | 56.84% |

The two-pass run had 26 successes among 47 officially graded tasks when this record was written. One telecom task resumed with the same models and sampling settings after an HTTP timeout, with a 3,600-second transport deadline. The one- and three-pass runs each recovered ungraded tasks after the customer simulator returned an empty response. Completed official rewards were preserved. The runner writes verified per-depth scores and the final comparison to `private_record/phase1/runs/looped-gemma12b-step0-tau/paired-scores.json` on completion.

At step zero, one pass gained seven tasks and lost four against the original baseline, while three passes gained eight and lost six. All runs used one sampled conversation per task with agent temperature 1.0. These score differences cannot establish a benefit from extra depth before training.
