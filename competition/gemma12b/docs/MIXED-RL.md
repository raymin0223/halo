# Four-domain RL data and rewards

One shared policy draws four distinct problems from each domain per optimizer round. Each problem receives eight independent trajectories on the same policy revision. A 100-round experiment plans 1,600 problem draws and 12,800 trajectories across the three assigned depths. The sampler retains the full eligible catalog, gives every task within a domain equal probability, and permits repeats across rounds. Problem selection is uniform within each domain. The controller assigns depths by difficulty before the first rollout. Each rollout seed is bound to the catalog, policy, step and group. The OPRD round updater consumes local graded student receipts and applies one GRPO optimizer step to the routed Inkling student.

| Domain | Active catalog | Environment and terminal reward |
|---|---:|---|
| Software | 1,976 SWE-smith + 647 SWE-Gym | Apply the final patch, including the patch present at the 50-turn cap. Award 1 for a native resolved patch with complete required F2P and P2P coverage. For SWE-smith, a required P2P that pytest explicitly skips in both the gold control and candidate on the same pinned fixture counts as an environment skip. The worker validates each issue's clean negative and positive controls before scoring policy code. |
| Support | 1,977 AReaL-τ² | Restore the issue's original airline, retail or telecom DB. Replay the trusted native transcript. Multiply the applicable checks for DB state, required communication, tool actions and telecom state assertions. |
| Research | 32 SimScholar-RL extractive questions + 944 SimScholar-SFT citation questions | Extractive questions use the local title and abstract index and a normalized short-answer score. Citation questions require the accepted short answer and a recorded read of the corresponding evidence section. |
| App | 3,032 AWM + 167 TaskSync | Execute Python cells against per-episode APIs. AWM uses a binary database verifier. TaskSync uses its native fractional rubric. All 3,199 empty episodes scored zero and all 167 TaskSync oracle solutions scored one. |

The combined build compares normalized task text against 414 development and 328 reserved items across the frozen panels using equality, word-five-gram Jaccard of at least 0.8, and embedded full stems. It records the panel hash and the IDs of any removed matches. Domain preparation adds identifier, environment and provenance checks. Software checks all 500 Verified issues and prior SFT groups. Support compares requests, state-changing operations and telecom fault signatures. The research index excludes known AgentHop paper IDs, arXiv IDs and titles and checks all 1,011 public questions. App checks the 216 reserved AppWorld and 64 ScreenSpot instructions. Unobserved semantic paraphrases can still pass these tests.

## Reward details

All four domains use the native task score as the training reward. Each student call allows up to 32,768 sampled tokens including reasoning and final output. A response at the cap receives its full native score. The grader validates the per-call token counts for rollout replay. Missing counts or counts outside the permitted range invalidate the trajectory.

* **Software.** The pool builder read the existing pinned 5,112-issue inventory. It set aside 967 SWE-Gym rows with published evidence of task or grading defects. The sampler retains eligible candidates while native images and controls are prepared on demand. On the validated pytest fast path, required bug-fix tests run first and a confirmed required failure can end the trial. Other harnesses fall back to their native test lists. When both required test lists refer to the same pytest file, the command passes that file once and the verifier checks both lists of test IDs. In the emulated training VM, SWE-smith profiles with a 90-second upstream test timeout receive 240 seconds for both controls and policy patches. The default whole-case watchdog is 300 seconds. The pinned Faker Thai-date fixture (`joke2k__faker.8b401a7d.func_pm_remove_cond__b3tw1s4y`) ran out of time after 1,753 passes, including both F2P tests, with 350 required P2P tests still pending. Its test and whole-case budgets are 360 and 420 seconds respectively for the empty control, gold control and every policy patch. The empty control took 247.99 seconds and failed both F2P tests. The gold control took 250.40 seconds and passed both F2P tests and all 2,101 P2P tests. Containers have two CPUs, 4 GiB of memory and no external network access. A bootstrap timeout, invalid report or missing control invalidates the group. Completed identical patches can share a receipt if the task, fixture and patch still validate.
* **Support.** The customer gets the private instructions and the same approval/confirmation instructions as evaluation. The student sees the customer dialogue, policy and tools. Training adds native required-action matching for read-only tasks with an otherwise trivial end-state reward. Missing telecom reward bases use the provided state assertions. One empty-criteria task and four eval matches were excluded. Predicted DB states are replayed once against the cached gold result. Read-only state, broken transcript and customer-backend errors have distinct handling.
* **Research.** The active release uses native extractive questions and offline citation tasks with a binary terminal reward. PaSa is excluded because the official train shard requires additional access.
* **App.** Use a fresh episode directory for every rollout. The Python broker supports multiple API calls per cell, with 32 API calls and 90 seconds per cell by default. Files and DB state persist across cells. AWM passed a positive state-changing API control and all-task empty controls. Positive reachability of every generated AWM verifier has not been established.

When a rollout guest is warm and at least four distinct patches remain uncached for its issue, alternate patches go to a second isolated VM. The machine-wide slot lock caps active VMs at eight. If the second VM cannot obtain a slot, the first VM grades its share after its own queue. Every patch retains the same native controls, per-container limits and completion criteria.

The pinned pandas SQL fixture (`pandas-dev__pandas.95280573.func_pm_ctrl_shuffle__bvaujk44`) collects 1,522 native pytest items. Its grader selects every declared test, comprising 17 F2P and 606 P2P IDs, only after a paired comparison reproduces all 623 full-suite verdicts and their setup, call and teardown outcomes. The empty control failed 17 and passed 606 in 88.11 seconds. Gold passed all 623 in 78.00 seconds. A missing or ambiguous ID preserves full collection. Previously validated full-suite patch receipts remain usable. The pandas Gym fixture can also reuse its in-tree native extensions for newly added standalone diagnostic scripts when the source commit and imported binary match its pinned image.

The pinned pydicom grader serves 79 upstream test-data files offline after verifying their SHA-256 digests. In round zero, the downloader issue's original manifest required both the missing-file ID and the resolved filename for eleven parameterized tests. The gold patch passed pytest but matched only 48 of 59 F2P IDs. The issue was excluded from that update. For this exact training fixture, subsequent grading requires the concrete file variant of every pair, for a total of 48 F2P and 2,260 P2P tests. The effective list is shared by the pytest gate and the native scorer, and its digest binds both calibration and candidate receipts.

Six SWE tasks passed independent positive and negative controls on this server: five SWE-smith PrettyTable issues and one SWE-Gym Hydra issue. The Hydra fix passed its required F2P test and all 18 P2P tests. A warm same-issue batch returned 0, 1 and 1 for an empty patch and two copies of a fixing patch. Other eligible tasks require their own controls when drawn. One additional Textdistance issue reproduced the bug, but its fixing patch lacked complete test evidence under the existing limits and remains uncalibrated. These controls used known patches and CPU tests.

## Difficulty

The private sidecar at `private_record/phase1/mixed-rl/labels/difficulty.jsonl` joins to the catalog by `id`. It stores the origin of each annotation. Native AReaL levels cover 201 retained tasks. SWE-Gym measurements cover 201 original same-test issues evaluated by Qwen3.5-9B with eight attempts and an 80-tool-call budget. The 1,572 SWE-smith matches are SWE-adapted Qwen3.6-35B-A3B outcomes for retained graded patches. The Smith denominator excludes discarded and ungraded trajectories. The two sources measure different policies and budgets.

For the remaining 7,296 tasks, a local Gemma 4 31B IT classifier saw the task description, with private customer objectives and initial simulated faults where the public ticket was generic. It emitted a single constrained difficulty level at temperature zero with thinking disabled. These labels reflect a prompt-based estimate. No problem-solving rollout was needed to produce them. The source, model revision, rubric, coverage and file digests are in `labels/summary.json`. Public records take priority over an estimate, including cases where the record was discovered after the first labeling batch.

Public sources include [AReaL](https://huggingface.co/datasets/inclusionAI/AReaL-tau2-data), the [SWE-Gym audit](https://huggingface.co/datasets/Arist12/SWE-Gym-Verified), the [NanoSWE grading metadata](https://huggingface.co/datasets/nanoswe/swesmith-qwen3.6-35b-a3b) and the [SimScholar release](https://huggingface.co/datasets/trillionlabs/SimScholar-RL).

## Student depth and filtering

The primary student is Inkling-style Gemma 4 12B IT. The Dory-style Gemma checkpoint supplies an alternative recurrence on the same backbone. All eight trajectories for a problem use the same policy revision and forward depth. The scorer validates the served depth in the controller receipt. For the loss forward, batch trajectories with the same depth and pass that integer as `loop_num_passes` on the student. Full backpropagation is the default for Inkling and last-pass backpropagation is the default for Dory. [Model implementation and training modes](../looped/README.md)

Rank the 16 drawn problems across domains by their existing hard, medium and easy labels. Resolve equal labels with a reproducible random tie break keyed to the seed, step and task ID. Assign the top two problems to three passes, the next two to two passes and the remaining twelve to one pass. Each of the eight samples for a given problem uses its assigned depth, for 96 one-pass, 16 two-pass and 16 three-pass trajectories. Each trajectory is generated and graded once. Published measurements map to hard at success fractions up to 1/3 and easy at fractions of at least 2/3.

Admit only complete groups with differing native task scores. All-zero-advantage groups drop out at their original depth without replacement. Record the resulting counts in `by_depth` and skip the update when no groups survive. The intended GRPO step uses one update on the same policy's rollouts, asymmetric clipping 0.20/0.28, mean-centered advantages without standard-deviation normalization, and reference KL coefficient zero. The OPRD teacher reference defines a gradient direction independently of the GRPO KL coefficient.

NVIDIA profiled eight one-pass responses per candidate before RLVR and retained intermediate mean rewards. It used four depths with 4:1:1:1 prompt quotas, a mix of difficulty and random routing (difficulty weight 0.3), and a common depth for the 16 responses in a prompt group. The paper does not specify a per-update refill policy for newly uniform groups. Our fixed 12/2/2 split, tier ranking and no-refill rule are experiment choices. [Dory §4.2](https://arxiv.org/html/2611.03998v1#S4.SS2)

## Using a round

Run from the private repository root. The existing B200 environment can read the local pinned source datasets. On an installation without an active catalog, run `python -m competition.gemma12b.mixed_rl.pool build` with that interpreter to write a content-addressed JSONL release and publish its manifest. Each domain has a preparation script and private audit in the matching directory. Catalogs, receipts, papers, databases and all grading answers stay under gitignored `private_record/`.

```bash
base=private_record/phase1/mixed-rl
py=private_record/.venv-b200/bin/python
"$py" -m competition.gemma12b.mixed_rl.pool draw --step 0 --policy "$POLICY_REVISION" --output "$base/round-0.json" --actor-rows "$base/actor-0.jsonl"
"$py" -m competition.gemma12b.mixed_rl.prepare_round "$base/round-0.json"
```

To activate the 31B-labeled research selection, run the following command with the merged JSONL and its input audits staged under the gitignored dataset directory.

```bash
research="$base/research/proposed-31b-difficulty"
"$py" -m competition.gemma12b.mixed_rl.pool replace-research "$research/selected-research.jsonl" \
    --labels-directory "$research" --source-release a6458aa637b484ac562480e1283833938a6ffb2ff58e99c804b627831b32f4dd
```

The importer verifies the archive checksums, binds each label to the original task statement and source, validates its reward inputs, and checks the frozen evaluation panels again. It carries forward the other domain rows and their routing labels. Historical draws load their recorded release. The older calibration workflow accepts E4B success and attempt counts when no difficulty archive is supplied.

### Research dataset calibration

The citation tasks start from a paper and use a compact corpus reconstructed from public SimScholar-SFT observations and pinned paper metadata. Search ranks titles and abstracts. The student can follow references, list sections, read an excerpt, and submit one short answer. The verifier requires an accepted short answer and a recorded read of a gold section for each required paper. The controller owns the answers and evidence labels. Candidate questions and papers undergo overlap checks against the full AgentHop release. The source builders retain real cited distractors and gold sections. Calibration uses these reconstructed fixtures, whose section coverage varies by paper.

Run `research_calibrate prepare` on the frozen fixture JSONL. Profile on each stock checkpoint with its native tokenizer and chat template over a local Gemma-compatible vLLM endpoint. The citation protocol uses thinking, temperature 1 with the full sampling vocabulary, and up to 20 calls of 6,144 generated tokens within a 12,288-token episode budget. E4B screenings use seeds 42–45, and shortlisted tasks get a second block with seeds 142–145. The same four initial seeds on 12B provide a reachability check. `research_calibrate select` saves calibration examples and decisions for inspection.

The retired E4B run drew four questions per round from eight calibration fixtures, six citation questions and two single-hop bridge questions. All eight carried a medium label from stock E4B success counts. E4B earned 33/64 grounded rewards and 12B earned 27/32 on that slice. The original general catalog contained 1,337 single-hop extractive and paper-ID questions.

### Research release with archived 31B difficulty labels

The active catalog and fresh E4B runs use release `5b0bf9737c75442ead13e308a71d883637484456c9d7d61cc28dc7c89506793d`. It uses the existing Gemma 4 31B IT labels for all 976 admitted Research questions.

| Source | Easy | Medium | Hard | Total |
|---|---:|---:|---:|---:|
| SimScholar-RL extractive | 20 | 12 | 0 | 32 |
| SimScholar-SFT two-hop citation | 31 | 376 | 537 | 944 |
| Total | 51 | 388 | 537 | 976 |

The upstream archive contains 3,604 labeled candidates. The citation sources supply questions, gold answers and observed public tool results. `research_citation_import` rebuilds compact corpora from observed references and answer-bearing target passages or abstracts. Forty-three earlier reviewed fixtures take precedence on duplicate IDs. The importer adds 901 distinct reconstructed fixtures. Source availability, held-out overlap, known ambiguity and unsupported answers limit admission. The current scorer handles extractive answers, so the 571 long-answer candidates stay in the labeled archive. CPU checks validate the citation path and reward controls. The labels estimate prompt difficulty and no new policy rollout was used. Counts and hashes are in `selected-research.audit.json`.

The new release retains the 134 SWE-smith exclusions for test-path collisions and apparent implementation files targeted by test removal. Historical releases retain their rows for reading recorded rounds.

The actor file has 16 rows with a text `prompt` and controller routing columns `id`, `domain`, `group`, `release` and `loop_num_passes`. These match Halo’s `prompt_field` and `context_fields` convention. The episode environment owns the tool schema and system message. Supply the actual immutable policy revision when collecting training data. Fixture preparation is CPU-only and can pull sizable SWE images on first use. Prepare the selected four issues before dispatching any of the 128 rollouts. A failing control stops that preflight and preserves the selected IDs. The unprepared catalog and the live calibrated fixture set are distinct. Every model rollout receives only its public prompt and tool interface. The trainer's controller retains task records, answers, reference patches and local filesystem paths.

* Support exposes `support.orchestrator(row, student, customer, seed)` and the native simulator. Pass local served model names and URLs as pairs. App provides `start_app`, `app_program` and `grade_app`. Research uses `PaperSearch` for original rows and `CitationSearch` for calibrated rows. Software workers take the final diff from the OpenHands workspace and support same-issue batches.
* Each controller receipt carries `release`, `policy`, `step`, `id`, `group`, `index`, `seed`, the actual student worker’s `loop_num_passes`, and `evidence`. Each valid trajectory supplies server-recorded `assistant_output_tokens` in its evidence. Software also supplies the `patch`. An already verified native receipt can also supply `report` and `patch_sha256`. Support uses a native `simulation`, research uses `final_answer` with `section_reads` on calibrated rows, and app uses the dedicated `episode_dir` and `final_answer`. Controller failures may set `infrastructure_error` instead.
* The grader defaults to eight CPU workers. It can consume receipts while rollouts finish. For a software issue, collection keeps the actor VM running through final patch grading. Each distinct patch is tested in a clean container inside that VM. On a resume with only saved trajectories, uncached patches share a newly started guest. Outages and incomplete groups are excluded. Groups with equal raw rewards are dropped without refill. For each mixed group the output contains raw rewards, training rewards and mean-centered advantages without standard-deviation division. The OPRD updater reads these verifier advantages.

```bash
tau=private_record/phase1/agent-envs/tau2-venv/bin/python
"$tau" -m competition.gemma12b.mixed_rl.rewards "$base/round-0.json" "$base/receipts.jsonl" "$base/graded-0.json" --workers 8
```

## One on-policy GRPO update with OPRD

The selected 100-update recipe uses top-100 support, a decaying positive branch and a fixed zero negative branch. The general updater defaults below remain available for other experiments. [OPRD100 experiment](OPRD100.md)

Each student call replays its exact prompt and sampled token IDs at the assigned 1/2/3-pass depth. Each frozen scorer processes that exact token sequence once per call. At each student action, select the union of the sampled vocabulary ID and the student's top ten. Subtract reference logits from teacher logits on this support, mean-center over the unique IDs and divide by the L2 norm (floor 1e-8). Given the GRPO **ascent** gradient `g` on student logits, backpropagate the negative of `g + lambda * (g · d) * d` for minimization. Positive alignment receives the full configured strength. Opposing alignment ramps linearly from zero to that strength over the configured optimizer updates. Centering and branch signs follow the authors' released implementation. Equal teacher/reference scores give the ordinary GRPO gradient. [OPRD paper](https://arxiv.org/html/2609.08798v2#S2.SS2) · [Authors’ reference implementation](https://github.com/raymin0223/on_policy_reverse_distillation/blob/5351073/oprd/geometry.py)

Pass a local teacher checkpoint and its reference from before the training stage being distilled through `--teacher` and `--reference`. For an RL-trained teacher the paired reference is normally its pre-RL checkpoint. Replacing it with another reference changes the measured direction. Both scorers must name the same token IDs as the student. The local Gemma 4 12B and 31B IT vocabularies passed the 262,144-column mapping check. Choosing these two sizes alone does not identify a teacher's pre-RL policy. One pair applies to the selected round. Set `--strength 0` for a verifier-only control without loading either frozen scorer.

For a fresh round, compute the policy identifier before drawing it:

```bash
student=private_record/models/looped-gemma-4-12B-it
py=private_record/.venv-b200/bin/python
module=competition.gemma12b.mixed_rl.oprd_update
export POLICY_REVISION=$("$py" -m "$module" revision "$student")
```

Use the round commands above. Start each student endpoint with its assigned depth and `HALO_OPRD_ROLLOUT=1` on the local `competition/gemma12b/looped/vllm_serve.sh` launcher. In each training request use the model name `${POLICY_REVISION}-p1`, `${POLICY_REVISION}-p2`, or `${POLICY_REVISION}-p3` for the assigned depth. The launcher derives that alias from its actual checkpoint and pass count and the replay reader checks the name returned by the engine. This mode selects vLLM's processed log probabilities and explicit request-time sampling parameters. For the 100-update recipe, enable thinking and send temperature 1.0, top-k -1 and top-p 1.0 explicitly, with no other logit processors, penalties or constrained decoding. On the student chat request set `logprobs=true`, `top_logprobs=0`, `return_token_ids=true` and `return_tokens_as_token_ids=true`. Keep the existing per-call generation cap. `support.run_support(..., logprobs_mode="processed_logprobs")` collects native evidence inside the support simulator. For other domain controllers, call `capture_student_turn(response, logprobs_mode="processed_logprobs", top_k=-1, top_p=1.0)` on each raw **student** response and include the resulting list in `evidence.student_turns` alongside its token counts and native verifier evidence. Teacher, customer and tool messages enter the prompt only. Scored evidence binds those turns by digest. Content-only historical receipts cannot reconstruct this training signal.

After grading, run the updater from the repository root with all three models accessible locally:

```bash
"$py" -m "$module" update --student "$student" --teacher "$TEACHER" --reference "$TEACHER_REFERENCE" \
    --round "$base/round-0.json" --graded "$base/graded-0.json" --receipts "$base/receipts.jsonl" \
    --output "$base/checkpoints/update-1" --lr "$LR" --strength 0.5 --warmup 45
```

The defaults put the student, teacher and reference on `cuda:0`, `cuda:1` and `cuda:2`. Reassign or stop resident rollout replicas to make room for the update. The student uses full loop backpropagation by default and activation checkpointing. The frozen heads project only selected columns and transfer up to eleven scores per position per model. The student projects at most `--chunk-tokens` active positions at once (default 128) and runs one backbone backward per student call. This local single-student update supports text-token trajectories. Maximum feasible prefix length depends on the attention backend and available GPU memory; there is no 256K throughput claim.

The loss uses the sampled behavior log probabilities, reproduces its temperature-one top-k/top-p normalization, clips the importance ratio at 0.80 and 1.28, and divides by all admitted assistant tokens. A token outside the replayed sampling support has ratio zero. Monitor `outside_sampling_support` and `clip_fraction` in the update report for engine/replay drift, particularly on truncated samplers. Zero-advantage calls within an admitted group count in the denominator and skip the model forwards. Grading excludes uniform/invalid groups before any scoring by the teacher. There is one Halo AdamWBF16 step per admitted round, with gradient norm clipped to 1. Each completed output contains the reloadable student, optimizer state and `oprd_update.json`; use that directory as the student for the next draw/serve/update cycle. An empty round produces no optimizer step or new checkpoint. Replace serving replicas with the saved student before generating the next round.

B200 controls matched the authors' gradient transform in BF16 and FP32 with maximum absolute error zero. On three measured positions per depth, sparse scores matched native full-head gathers exactly on the 12B Inkling (1/2/3 passes) and 31B IT. One real 3-pass thinking response provided eight sampled tokens; all eight were in the HF replay support, with a maximum absolute log-probability gap of 0.0265. A tiny 48-layer Inkling completed two CLI updates with distinct frozen teacher and reference models and restored all 914 optimizer step counters. These controls measure numerical and integration behavior. See `private_record/phase1/jobs/looped-gemma12b/oprd-behavior-replay.json` and `private_record/phase1/jobs/oprd-cli-bound-actor/results.json`.
