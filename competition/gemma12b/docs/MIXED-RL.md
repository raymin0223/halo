# Four-domain RL data and rewards

One shared policy draws four distinct problems from each domain per optimizer round. Each problem receives eight independent trajectories on the same policy revision. A 100-round experiment plans 1,600 problem draws and 12,800 trajectories across the three assigned depths. The sampler retains the full eligible catalog, gives every task within a domain equal probability, and permits repeats across rounds. Problem selection is uniform within each domain. The controller assigns depths by difficulty before the first rollout. Each rollout seed is bound to the catalog, policy, step and group. This release covers data, tools and rewards. GRPO optimization and 31B-to-student distillation are separate training steps.

| Domain | Eligible local tasks | Environment and terminal reward |
|---|---:|---|
| Software | 2,110 SWE-smith + 647 SWE-Gym | Apply the final patch, including the patch present at the 50-turn cap. Award 1 for all required F2P and P2P tests passing. The worker validates each issue's clean negative and positive controls before scoring policy code. |
| Support | 1,977 AReaL-τ² | Restore the issue's original airline, retail or telecom DB. Replay the trusted native transcript. Multiply the applicable checks for DB state, required communication, tool actions and telecom state assertions. |
| Research | 516 extractive SimScholar questions + 821 paper-ID tasks | Search and read a local index of 17,511 public titles and abstracts. Award 1 for the normalized short answer or the correct paper ID. Each task passed source lookup, positive, incorrect and empty-answer controls. |
| App | 3,032 AWM + 167 TaskSync | Execute Python cells against per-episode APIs. AWM uses a binary database verifier. TaskSync uses its native fractional rubric. All 3,199 empty episodes scored zero and all 167 TaskSync oracle solutions scored one. |

The combined build compares normalized task text against 414 development and 328 reserved items across the frozen panels using equality, word-five-gram Jaccard of at least 0.8, and embedded full stems. It records the panel hash and the IDs of any removed matches. Domain preparation adds identifier, environment and provenance checks. Software checks all 500 Verified issues and prior SFT groups. Support compares requests, state-changing operations and telecom fault signatures. The research index excludes known AgentHop paper IDs, arXiv IDs and titles and checks all 1,011 public questions. App checks the 216 reserved AppWorld and 64 ScreenSpot instructions. Unobserved semantic paraphrases can still pass these tests.

## Reward details

Every domain uses the same length-adjusted training reward. For student output counts `n_i` per call, deduct `0.5 * min(1, sum(max(0, n_i - 28672)) / 4096)` from the native reward. Counts include sampled reasoning and final output tokens. Exclude customer responses, tool results, teacher output and prompt tokens. The serving cap is 32,768 per call. A single 30,720-token call costs 0.25, two such calls cost 0.5, and fifty 10,000-token calls cost zero. A missing token count invalidates the trajectory. Evaluation keeps its native task score.

* **Software.** The pool builder read the existing pinned 5,112-issue inventory. It set aside 967 SWE-Gym rows with published evidence of task or grading defects. The sampler retains eligible candidates while native images and controls are prepared on demand. On the validated pytest fast path, required bug-fix tests run first and a confirmed required failure can end the trial. Other harnesses fall back to their native test lists. A bootstrap timeout, invalid report or missing control invalidates the group. Completed identical patches can share a receipt if the task, fixture and patch still validate.
* **Support.** The customer gets the private instructions and the same approval/confirmation instructions as evaluation. The student sees the customer dialogue, policy and tools. Training adds native required-action matching for read-only tasks with an otherwise trivial end-state reward. Missing telecom reward bases use the provided state assertions. One empty-criteria task and four eval matches were excluded. Predicted DB states are replayed once against the cached gold result. Read-only state, broken transcript and customer-backend errors have distinct handling.
* **Research.** These are single-hop proxy tasks. Every paper-ID task deliberately has its target as the first result for the unmodified query in this local index. This teaches the tool interface and provides limited evidence for multi-hop AgentHop transfer. The extractive reward and local index differ from the upstream QA judge and corpus. PaSa is excluded because the official train shard requires additional access.
* **App.** Use a fresh episode directory for every rollout. The Python broker supports multiple API calls per cell, with 32 API calls and 90 seconds per cell by default. Files and DB state persist across cells. AWM passed a positive state-changing API control and all-task empty controls. Positive reachability of every generated AWM verifier has not been established.

Six SWE tasks passed independent positive and negative controls on this server: five SWE-smith PrettyTable issues and one SWE-Gym Hydra issue. The Hydra fix passed its required F2P test and all 18 P2P tests. A warm same-issue batch returned 0, 1 and 1 for an empty patch and two copies of a fixing patch. Other eligible tasks require their own controls when drawn. One additional Textdistance issue reproduced the bug, but its fixing patch lacked complete test evidence under the existing limits and remains uncalibrated. These controls used known patches and CPU tests.

## Difficulty

The private sidecar at `private_record/phase1/mixed-rl/labels/difficulty.jsonl` joins to the catalog by `id`. It stores the origin of each annotation. Native AReaL levels cover 201 retained tasks. SWE-Gym measurements cover 201 original same-test issues evaluated by Qwen3.5-9B with eight attempts and an 80-tool-call budget. The 1,572 SWE-smith matches are SWE-adapted Qwen3.6-35B-A3B outcomes for retained graded patches. The Smith denominator excludes discarded and ungraded trajectories. The two sources measure different policies and budgets.

For the remaining 7,296 tasks, a local Gemma 4 31B IT classifier saw the task description, with private customer objectives and initial simulated faults where the public ticket was generic. It emitted a single constrained difficulty level at temperature zero with thinking disabled. These labels reflect a prompt-based estimate. No problem-solving rollout was needed to produce them. The source, model revision, rubric, coverage and file digests are in `labels/summary.json`. Public records take priority over an estimate, including cases where the record was discovered after the first labeling batch.

Public sources include [AReaL](https://huggingface.co/datasets/inclusionAI/AReaL-tau2-data), the [SWE-Gym audit](https://huggingface.co/datasets/Arist12/SWE-Gym-Verified), the [NanoSWE grading metadata](https://huggingface.co/datasets/nanoswe/swesmith-qwen3.6-35b-a3b) and the [SimScholar release](https://huggingface.co/datasets/trillionlabs/SimScholar-RL).

## Student depth and filtering

The primary student is Inkling-style Gemma 4 12B IT. The Dory-style Gemma checkpoint supplies an alternative recurrence on the same backbone. All eight trajectories for a problem use the same policy revision and forward depth. The scorer validates the served depth in the controller receipt. For the loss forward, batch trajectories with the same depth and pass that integer as `loop_num_passes` on the student. Full backpropagation is the default for Inkling and last-pass backpropagation is the default for Dory. [Model implementation and training modes](../looped/README.md)

Rank the 16 drawn problems across domains by their existing hard, medium and easy labels. Resolve equal labels with a reproducible random tie break keyed to the seed, step and task ID. Assign the top two problems to three passes, the next two to two passes and the remaining twelve to one pass. Each of the eight samples for a given problem uses its assigned depth, for 96 one-pass, 16 two-pass and 16 three-pass trajectories. Each trajectory is generated and graded once. Published measurements map to hard at success fractions up to 1/3 and easy at fractions of at least 2/3.

Admit only complete groups with mixed raw grades and a nonzero spread of length-adjusted grades. All-zero-advantage groups drop out at their original depth without replacement. Record the resulting counts in `by_depth` and skip the update when no groups survive. The intended GRPO step uses one update on the same policy's rollouts, asymmetric clipping 0.20/0.28, mean-centered advantages without standard-deviation normalization, and reference KL coefficient zero. The teacher objective is independent of the reference KL.

NVIDIA profiled eight one-pass responses per candidate before RLVR and retained intermediate mean rewards. It used four depths with 4:1:1:1 prompt quotas, a mix of difficulty and random routing (difficulty weight 0.3), and a common depth for the 16 responses in a prompt group. The paper does not specify a per-update refill policy for newly uniform groups. Our fixed 12/2/2 split, tier ranking and no-refill rule are experiment choices. [Dory §4.2](https://arxiv.org/html/2611.03998v1#S4.SS2)

## Using a round

Run from the private repository root. The existing B200 environment can read the local pinned source datasets. A build writes a content-addressed JSONL release and atomically publishes the manifest. Each domain has a preparation script and private audit in the matching directory. Catalogs, receipts, papers, databases and all grading answers stay under gitignored `private_record/`.

```bash
base=private_record/phase1/mixed-rl
py=private_record/.venv-b200/bin/python
"$py" -m competition.gemma12b.mixed_rl.pool build
"$py" -m competition.gemma12b.mixed_rl.pool draw --step 0 --policy "$POLICY_REVISION" --output "$base/round-0.json" --actor-rows "$base/actor-0.jsonl"
"$py" -m competition.gemma12b.mixed_rl.prepare_round "$base/round-0.json"
```

The actor file has 16 rows with a text `prompt` and controller routing columns `id`, `domain`, `group`, `release` and `loop_num_passes`. These match Halo’s `prompt_field` and `context_fields` convention. The episode environment owns the tool schema and system message. Supply the actual immutable policy revision when collecting training data. Fixture preparation is CPU-only and can pull sizable SWE images on first use. Prepare the selected four issues before dispatching any of the 128 rollouts. A failing control stops that preflight and preserves the selected IDs. The unprepared catalog and the live calibrated fixture set are distinct. Every model rollout receives only its public prompt and tool interface. The trainer's controller retains task records, answers, reference patches and local filesystem paths.

* Support exposes `support.orchestrator(row, student, customer, seed)` and the native simulator. Pass local served model names and URLs as pairs. App provides `start_app`, `app_program` and `grade_app`. Research provides `PaperSearch.search/read` and `score`. Software workers take the final diff from the OpenHands workspace and support same-issue batches.
* Each controller receipt carries `release`, `policy`, `step`, `id`, `group`, `index`, `seed`, the actual student worker’s `loop_num_passes`, and `evidence`. Each valid trajectory supplies server-recorded `assistant_output_tokens` in its evidence. Software also supplies the `patch`. An already verified native receipt can also supply `report` and `patch_sha256`. Support uses a native `simulation`, research uses `final_answer`, and app uses the dedicated `episode_dir` and `final_answer`. Controller failures may set `infrastructure_error` instead.
* The grader defaults to eight CPU workers. It can consume receipts while rollouts finish and batch a software group into one warm guest, retaining separate containers for distinct patches. Outages and incomplete groups are excluded. Groups with equal raw rewards are dropped without refill. For each mixed group the output contains raw rewards, training rewards and mean-centered advantages without standard-deviation division. A teacher's distillation target remains a separate signal.

```bash
tau=private_record/phase1/agent-envs/tau2-venv/bin/python
"$tau" -m competition.gemma12b.mixed_rl.rewards "$base/round-0.json" "$base/receipts.jsonl" "$base/graded-0.json" --workers 8
```
