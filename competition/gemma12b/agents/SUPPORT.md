# Customer support evaluation

The comparison uses 48 official τ² text test tasks across airline (10), retail (19), and telecom (19). A second, disjoint set of 48 test tasks with the same counts is reserved for final evaluation. Both draw from Sierra's public task split at commit `0ed2fd8d830a20657d89ae9c2efcc94838aa7129`. The upstream test pools contain 20, 40, and 40 tasks respectively. [Official data and scoring code](https://github.com/sierra-research/tau2-bench/tree/0ed2fd8d830a20657d89ae9c2efcc94838aa7129)

Run from the Halo checkout after preparing the pilot SFT provenance. The setup script installs the pinned harness and evaluator dependencies into a separate environment under `private_record/phase1/agent-envs/`. It also downloads the revision-pinned public AReaL RL task list and runs the reservation check.

```bash
bash competition/gemma12b/agents/setup_support.sh
```

The candidate and user simulator each require a local OpenAI-compatible chat endpoint with native Gemma thinking and tool calls. The base run used the native 262,144-token context for both participants. The runner verifies the served models and records their context windows. Serve the frozen original Gemma 4 12B IT (revision `43c9d014b231474fa7212dbb48a762566c2b255d`) for the user in both evaluations. On the base run both participants used `gemma-base` at `http://127.0.0.1:18760/v1`. On a fine-tuned run the user continues to use the frozen base endpoint. The local simulator choice affects absolute scores. The upstream release defaults to GPT-4.1 for the user. Select a new run directory whenever changing participants, runtime, or decoding.

The default for all three domains appends the two sentences from the [airline 30 experiment](#airline-30-with-revised-customer-instructions) to the frozen customer's system guidelines, ahead of the task-specific scenario. This applies to both the base and fine-tuned evaluations, including telecom's tool-enabled customer. Each run records the added text in `support-protocol.json`. Use a separate output directory for the original and revised customer protocols.

```bash
export HALO_TAU2_USER_MODEL=gemma-base
export HALO_TAU2_USER_BASE_URL=http://127.0.0.1:18760/v1
# The suite launcher sets HALO_EVAL_CHECKPOINT_SHA256 to the evaluated weights digest.
private_record/phase1/agent-envs/tau2-venv/bin/python competition/gemma12b/agents/support.py run \
  --model gemma-base --workers 16 --base-url http://127.0.0.1:18760/v1 --output private_record/phase1/agent-runs/base/support
```

Sierra's `run_task` constructs a new environment and uses its regular tool-calling agent, user simulator, and official evaluator. Sixteen separate environments can proceed concurrently. One full trial per task uses seed 42, up to 200 orchestration steps and 10 errors. Each agent generation permits 32,768 output tokens with thinking, temperature 1.0, top-p 0.95, and top-k 64. The frozen user uses thinking, temperature 0, and the same output allowance. The context window applies to each participant's rendered history for a request. Long-context endpoint failure interrupts the run and preserves its completed trajectories.

Airline and retail reward correct database state and required information communicated to the user. Telecom rewards environment assertions and, on designated tasks, required actions. The completed report contains one binary reward per task, the mean in each domain, and the equal-weight mean of the three domain success rates. Trials and their native reward breakdowns are saved as each finishes. Model-server and evaluator exceptions interrupt the run. The aggregate requires all 48 task IDs.

## Training exclusions

The preparation step checks selected AReaL SFT and held-out records against the confirmed official test cases, using available source metadata. Airline and retail checks include exact normalized requests and 5-word shingle similarity of at least 0.8 on requests of ten words or more. Telecom checks the original task ID up to the persona suffix. The two evaluation partitions keep linked operational scenarios together, including equivalent action sequences, identical state-changing operations, and telecom initialization fault combinations. These checks use the hidden operational data only while preparing the partition.

The pinned AReaL RL source contains 1,982 tasks. Preparation checks each candidate against **both** reservations using normalized task text and operational fingerprints. Telecom tickets can share a generic description across different faults, so the filter matches initialization function combinations independent of customer-specific arguments. Use the explicit eligible ID list from `private_record/phase1/tau2-rl-reservation.json` when constructing RL data. Additional SFT, RL, and mining sources require their own overlap check. Paraphrases and unobserved upstream training data remain uncertain. [Pinned AReaL release](https://huggingface.co/datasets/inclusionAI/AReaL-tau2-data/tree/86971dc03da6e7c1a7933295e05b84aab8215386)

## 2026-12-03 base run

The frozen Gemma 4 12B IT candidate and user simulator completed one trial on all 48 tasks. The native binary reward was positive on 2/10 airline, 7/19 retail, and 8/19 telecom tasks, for a macro success rate of 32.98%. The pooled count was 17/48. The simulator ended 47 trials, and one trial reached the official tool-error limit. The run used 16 concurrent environments and a verified 262,144-token context for both participants. The native reward evidence is in `private_record/phase1/runs/base-5shot-b200-extended.agents/support/`.

### Why the local result differs from the release

Google reports 75.0% airline, 77.6% retail and 54.4% telecom for Gemma 4 12B with thinking enabled. These average to 69.0% with equal domain weights. The release report does not identify the user model, evaluation revision, task IDs, trial count or per-turn output budget for these rows. Sierra's original paper specifies a GPT-4.1-2025-04-14 user, temperature zero and four trials. The subsequently published DeepMind gbench recipe uses a Gemini user, the 278-task `base` split, four trials per task, seed 300, and a later Sierra revision. Its pass¹ averages single-trial successes across trials. [Gemma release, Table 5](https://arxiv.org/html/2607.02770v2#S2.T5) · [Sierra, §4.1](https://arxiv.org/html/2506.07982#S4.SS1) · [Pinned gbench protocol](https://github.com/google-deepmind/gbench/blob/56b6a388cdc9b1e49fb4712252426aaca90818ef/docs/evals/tau2.md#protocol)

Replaying the 48 saved conversations through the original Sierra `EvaluationType.ALL` evaluator with networking disabled reproduced every reward and component score. Of 20 airline and retail failures, 19 missed the expected database state and one airline trial missed a communication requirement. The clearest simulator failure occurred when the customer approved a pending action and appended `###STOP###` in the same message. Sierra ended the episode before the agent could act. This happened on **3 airline tasks** (8, 22, 30) and **10 retail tasks** (9, 17, 18, 27, 40, 45, 60, 61, 97, 108). Retail task 18, for example, ended with “yes” and the stop marker immediately after the agent requested authorization for an exchange. Each of the 13 episodes received zero. The outcome if the conversation had continued is unobserved. Sierra documents this exact simulator failure in its own analysis. [Sierra simulator error analysis, Appendix E.4](https://arxiv.org/html/2506.07982#A5.SS4) · [Pinned termination check](https://github.com/sierra-research/tau2-bench/blob/0ed2fd8d830a20657d89ae9c2efcc94838aa7129/src/tau2/user/user_simulator.py#L120-L131)

Telecom had a separate failure pattern. The assistant made 68 calls to tools unavailable to the assistant, including handset tools assigned to the customer. Ten of the eleven failed trials missed a required environment state, and one exhausted the tool-error allowance. Across all domains, all 537 tool requests had matching replies, and none of the 1,233 generated turns had a length termination. The longest assistant reply was 2,873 tokens and the longest customer reply was 1,360, against a limit of 32,768 per turn.

### Independent comparison on the development task IDs

A separate study published complete trajectories for a reference agent with the original Gemma 4 12B IT weights, thinking enabled, temperature 1.0, top-p 0.95, top-k 64 and 32,768 output tokens, matching our agent's decoding settings. Its customer was DeepSeek-V4.1-Flash with temperature zero and thinking disabled. It used Sierra revision `4ce7c039`, seed 300 and four trials per task. We filtered its published results to the IDs on our development panel. [Study, Table 2 and Appendix D](https://arxiv.org/html/2611.15268v1#S5.T2) · [Published reference trajectories](https://github.com/Brightendata/knowledge-in-the-harness/tree/afa23729961997764325aafb7e8bc080d50a7667/results/official_setting)

| Domain | Our development run | Published reference, matching IDs | Published reference, full domain |
| --- | ---: | ---: | ---: |
| Airline | 2/10 (20.0%) | 26/40 (65.0%) | 135/200 (67.5%) |
| Retail | 7/19 (36.8%) | 64/76 (84.2%) | 334/456 (73.2%) |

The 13 IDs with premature confirmations locally yielded 10/12 successful airline and 33/40 successful retail trials in the published run. Versions matter even on matching IDs. User instructions differ on 5/10 airline and 2/19 retail IDs. An offline replay of those archived transcripts using our older tasks and scorer yielded 22/40 airline and 61 successes across 74 replayable retail transcripts. Two archived retail transcripts used a tool absent from our revision. These are cross-version diagnostics. A controlled comparison would hold the development tasks, candidate, harness, decoding and trial count fixed and change only the customer model.

### Airline 30 with revised customer instructions

We reran development task `airline/30` once from the initial state. The only prompt change was the addition of the following two sentences to the customer system guidelines. Both roles used the original local Gemma 4 12B IT with thinking enabled. The customer used greedy decoding at temperature 0. The agent used temperature 1.0, top-p 0.95 and top-k 64. The harness seed was 42 and the output limit was 32,768 per turn. A separate study describes a similar change to the customer instructions. [Formal Policy Enforcement for Agentic Systems, Appendix E.6](https://arxiv.org/html/2602.16708#A5.SS6)

> When the agent asks you to approve a change, give your decision and wait for the agent’s next message. End the conversation only after the agent tells you what happened and your request has been resolved.

| Measured outcome | Original customer | Revised customer |
| --- | --- | --- |
| Customer's stop signal | In the approval message | After the agent reported the completed change |
| Reservation update | No call | Successful call, outbound flight HAT266 and return HAT112 |
| Final database match / official reward | 0 / 0 | 1 / 1 |

The agent told the customer the refund was $207. The simulator credited $414 for two passengers, or $207 per person. This task has no required communication checks and its official score does not capture that discrepancy. Sierra's separate action diagnostic also recorded an argument mismatch because the agent included extra fields in each flight object. The tool accepted the call and produced the expected database state. This one-task result is recorded separately from the 48-task baseline. The run script, protocol and full transcript are in `private_record/phase1/runs/tau2-airline-30-confirmation/`.

### Full development rerun with the default customer instructions

On December 3, 2026, all 48 original development IDs ran from fresh environments with the revised customer instructions. Each task contributed one new trial, including airline 30. The tasks, both checkpoints, sampling settings, harness revision, seed 42, output budget and worker count matched the original run. Both models ran locally on the four B200s.

| Domain | Original customer | Revised customer | Failure to success | Success to failure |
| --- | ---: | ---: | ---: | ---: |
| Airline | 2/10 (20.00%) | 5/10 (50.00%) | 3 | 0 |
| Retail | 7/19 (36.84%) | 12/19 (63.16%) | 6 | 1 |
| Telecom | 8/19 (42.11%) | 8/19 (42.11%) | 2 | 2 |
| All tasks pooled | 17/48 (35.42%) | 25/48 (52.08%) | 11 | 3 |
| Equal-weight domain mean | 32.98% | 51.75% | | |

Of the 13 tasks previously cut short at approval, 12 revised conversations ended with a farewell and one with a transfer. Eight of those tasks passed (2/3 airline and 6/10 retail). The remaining five missed the expected database state. For example, the retail 18 agent processed a return when the task required an exchange. All 48 revised trials ended on a customer message. The assistant sampled one trajectory per task, so the measured effect includes variation in its actions.

The new baseline for comparisons with fine-tuned checkpoints is `base-5shot-b200-32k-confirmation`. Full transcripts, the customer instructions, native scores and paired task outcomes are under `private_record/phase1/runs/base-5shot-b200-32k-confirmation-extended.agents/support/`.
