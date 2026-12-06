# Inkling 12B mixed-domain OPRD, 100 updates

## Models and objective

| Role | Local checkpoint under `private_record/models/` | Use |
|---|---|---|
| Student | `looped-gemma-4-12B-it-split-qkv` | Full-parameter fine-tuning from the zero-initialized Inkling conversion of Gemma 4 12B IT. Each trajectory uses the same 1/2/3-pass depth for generation and loss replay. |
| Teacher | `gemma-4-31B-it` | Frozen scores on the student's exact token prefixes. |
| Teacher reference | `gemma-4-12B-it` | Frozen stock 12B IT throughout training. |

The direction measures the difference between the 31B IT and stock 12B IT distributions. This difference includes the effects of model capacity and training. Compute the centered, normalized teacher-minus-reference direction over the union of the sampled action and the student's top **100** vocabulary IDs, at most 101 distinct IDs per position. All three checkpoints have the same 262,144-token ID mapping. During training the student samples the full vocabulary with thinking enabled, temperature 1.0, top-p 1.0 and top-k disabled (vLLM `-1`). During development evaluation the candidate generates with thinking enabled, temperature 1.0, top-p 0.95 and top-k 64. The frozen τ² customer uses greedy decoding. Each student call allows up to 32,768 generated tokens. Training uses the native task reward at every permitted length, as specified in the [mixed RL protocol](MIXED-RL.md).

The student tracks all executed recurrent passes (`loop_backprop_passes=0`). The prefix, shared core, suffix and active readers receive gradients through the executed path. One-pass groups bypass the message readers. Trainable parameters only receive a task gradient when used, and these rollout prefixes are text tokens.

There are 92 readers. Each of the 20 sliding layers has Q, K, V and MLP readers. Each of the four global layers has Q, shared KV and MLP readers. Global K and V share their original pre-normalization projection. The zero query gives equal weight to the B and C messages. The rank-64 down projection uses Xavier uniform initialization. Both gain and forget projections start with zero weights and biases, so each reader initially returns its input. A three-pass gradient probe on the converted 12B showed that the gain and forget projections receive gradients on the first backward, followed by the down projection and query after the gates have been updated.

## Schedule

All indices below count **completed optimizer updates plus one** for the current update. If a round has no admitted groups it consumes a new draw index while leaving the optimizer, schedule and checkpoint count unchanged.

| Update | Learning rate | Aligned coefficient | Opposing coefficient |
|---:|---:|---:|---:|
| 1 | 1e-6 | 0.5000 | 0 |
| 5 | 5e-6 | 0.4545 | 0 |
| 20 | 5e-6 | 0.2841 | 0 |
| 44 | 5e-6 | 0.0114 | 0 |
| 45–100 | 5e-6 | 0 | 0 |

Linear LR warmup reaches its peak on update 5. The aligned coefficient is `0.5 * max(45 - update, 0) / 44`. From update 45 onward the updater skips both frozen model loads and performs ordinary verifier-driven GRPO. Halo AdamWBF16 uses zero weight decay and gradient norm clipping at 1.0. GRPO uses one update per admitted round, asymmetric ratio clipping at 0.80 and 1.28, mean-centered group advantages without standard-deviation normalization, a token-weighted loss, and no reference KL.

## Data and depth allocation

| Domain | Eligible problems | Drawn each round |
|---|---:|---:|
| Software (SWE-smith and SWE-Gym) | 2,757 | 4 |
| Support (AReaL-τ²) | 1,977 | 4 |
| Research (active SimScholar slice) | Recorded in the active catalog | 4 |
| App (AWM and TaskSync) | 3,199 | 4 |

Draw uniformly within domain. Across the 16 drawn problems, assign the two hardest to three passes, the next two to two passes and the remaining twelve to one pass. Break equal difficulties with a seeded shuffle. Generate eight independent trajectories per problem at its assigned depth. Drop invalid or uniform groups without replacement. This gives 128 planned trajectories per round and 12,800 over 100 rounds. A fully skipped round requires another draw to reach 100 updates.

## Checkpoints and evaluation

Each round uses a distinct student checkpoint for serving and policy verification. The updater publishes a complete HF model and optimizer atomically. The latest working checkpoint remains available to the next round. Keep the latest even-numbered update as the rolling recovery checkpoint until the next even update is complete. Permanently retain **updates 20, 40, 60, 80 and 100** with optimizer state. Keep a per-round JSON history of metrics after pruning. For example, at update 27 retain 20, 26 and 27. At update 40 retain 20 and 40. Budget approximately 67 GiB per complete checkpoint on this backbone, plus transient space during publication.

Resume with the same `--run-dir` and student model. Keep the run's `rounds/` and `checkpoints/history/` alongside the model and optimizer, as well as the catalog, labels and score snapshots referenced by those rounds. Keep episode workspaces on the shared path for native regrading. A pending round uses its stored release and seeds. When options are omitted, the next draw inherits the recorded batch size, score filter and verified SWE mode. The training launcher retries unfinished evaluations for completed milestones before drawing another round or exiting at the update limit.

The grader appends each ungraded rollout to `<run-dir>/grading-errors.jsonl` with its timestamp, attempt, task ID, domain, round, rollout index, seed, depth and source artifact paths. The journal includes the error reason and available Python stack frames. A standalone grading invocation writes the journal next to its round manifest. Each invocation starts a fresh grader process, so local grader fixes take effect the next time the same run grades a round. A domain-wide outage archives the grade as `graded.outage-*.json`. Resuming the same run grades the stored receipts again. Published updates are bound to their original round.

At updates 20, 40, 60, 80 and 100, evaluate the trained checkpoint at depths 1, 2 and 3. Each depth evaluates 24 τ², 32 AgentHop, 24 AppWorld, 15 AIME 2026 and 56 MMLU-Pro items at pass@1. The runner ranks each benchmark's original development IDs by a seeded hash and takes half. Every milestone and depth uses the same IDs, recorded in `plan.json`. AIME and MMLU-Pro keep the regular panel's per-item seeds and scorers. The candidate uses thinking, temperature 1.0, top-p 0.95, top-k 64 and up to 32,768 output tokens. The τ² customer uses the fixed original weights and greedy decoding.

Each milestone scores 453 episodes plus AppWorld wiring checks. The three depths run in parallel with the τ² customer on the fourth GPU. A milestone waits for any evaluation holding the shared GPU lease before it starts.

At each evaluation milestone, inspect the accepted group counts at each depth alongside the paired task scores. A deep group with uniform reward contributes no verifier gradient. One additional successful trial moves a four-task binary benchmark by 25 percentage points at that depth.

## Four-GPU online run

From the repository root, use the local controller environment:

```bash
private_record/phase1/agent-envs/tau2-venv/bin/python -u -m competition.gemma12b.mixed_rl.online
```

Each rollout wave allocates one BF16 student replica per pending depth and assigns extra GPUs according to the pending episode counts and depth. GPU 3 initially serves the frozen greedy customer when support episodes are pending. The vLLM limits are 32 concurrent sequences for depth one, 16 each for depths two and three, and 32 for the customer. All endpoints use prefix caching and a 262,144-token context. Each completed episode is written atomically with its policy revision, depth, seed, native verifier evidence and per-call token IDs and log probabilities. Re-running the command recovers completed episodes. Local App and Research tool controllers, the native support simulator and isolated OpenHands workspaces share this receipt format. SWE control checks and patch-cache warming run on CPU.

SWE episodes enter the rollout worker pool as soon as their issue's fixture checks finish. The collector keeps one server for each unfinished depth, including issues waiting for fixture checks. A GPU whose depth is complete, an idle surplus replica or the customer's GPU after the final support episode can serve another depth. Each new model call goes to the least busy live replica of its assigned depth. A call already generating tokens finishes on its current GPU. On resume, completed episodes and recorded customer length failures are excluded from the capacity calculation. Five pending three-pass episodes with no remaining customer work start four three-pass servers in parallel.

The updater releases the serving replicas and distributes complete student calls over GPUs 0 and 3, with the frozen teacher and reference on GPUs 1 and 2. From update 45 it can use all four GPUs for student replay. Gradients from disjoint calls use the same admitted-token denominator and are summed before one clipped AdamW step. The number of sampled problems determines round work, while the longest individual prompt plus response largely determines replay peak memory.

Update 1 replayed 1,335 calls and 821,606 sampled actions in 2 h 17 min. GPU 0 finished its partition 44 min 48 s before GPU 3. The scheduler assigns calls over 32,768 input tokens to secondary replicas before adding shorter calls. With the detached student reference, the two secondary replicas share these long calls. The scheduling estimate accounts for context length, loop depth and sampled actions. The context estimate includes a quadratic term for global attention. These are scheduling weights. Each receipt keeps its original input, actions and loop depth. Changing the assignment can affect floating-point gradient summation order.

A full-weight three-pass BF16 probe on B200 with a 32,768-token total sequence and 32 supervised actions completed a guided AdamW step in 35.50 seconds. Peaks were 137.32 GiB (student), 66.09 GiB (31B teacher) and 26.44 GiB (12B reference). This measures single-call replay with warmed optimizer state. A whole 128-episode round and a 32,768-action response have different head-projection and backbone costs. Measurements are in `private_record/phase1/jobs/oprd-b200-preflight/`.

## Detached student reference

Use `--reference-source student` on the online launcher or before any `oprd100` subcommand. The default path for this mode is `private_record/phase1/mixed-rl/inkling-oprd100-split-qkv-student-ref`. Its checkpoint ledger records a distinct recipe. Each guided update also records its reference source in `oprd_update.json`.

The updater reuses the active student forward at the trajectory's sampled depth. For the sampled action and the student top 100, it gathers the final student logits with gradients detached. It projects the GRPO gradient along the centered and normalized teacher-minus-student logit difference. The reverse-KL OPD gradient adds student-probability weighting to this difference. See [OPRD §2.1 and Appendix I](https://arxiv.org/html/2609.08798v2#A9).

Guided replay uses the 31B on one GPU and up to three student replicas. The two secondary student replicas divide host-offloaded calls beyond 32,768 input tokens. The primary holds the optimizer. From update 45 the zero guidance coefficient skips the teacher as well.

```bash
python -m competition.gemma12b.mixed_rl.oprd100 --reference-source student plan
private_record/phase1/agent-envs/tau2-venv/bin/python -u -m competition.gemma12b.mixed_rl.online --reference-source student
```

Use `--reference-source student --guidance-direction reverse-kl` to set the projection direction to the exact reverse-KL descent on the selected support. Both policies are defined over the unique union of the sampled action and the student top 100. The descent vector is `p_student * (delta - sum(p_student * delta))`, where `delta = teacher_logits - student_logits`. The updater L2-normalizes this vector and uses the same signed GRPO gradient projection and schedule. It takes the probability weights from the student replay at the recorded loop depth, using the same teacher logits as logit-delta guidance.

The reverse-KL recipe defaults to `private_record/phase1/mixed-rl/inkling-oprd100-split-qkv-student-ref-reverse-kl` and records the guidance direction in each optimizer checkpoint.

```bash
python -m competition.gemma12b.mixed_rl.oprd100 --reference-source student --guidance-direction reverse-kl plan
```

## Replay prefix reuse

Online updates default to `--prefix-reuse all`. The planner compares recorded token IDs across trajectories and domains. When one predictor sequence is an exact prefix of another at the same student loop depth, the student runs the longest sequence and backpropagates once. The planner bounds a merged unit to 32,768 scored actions. Each action keeps its original predictor, behavior log-probability, advantage and sampling policy. Contributions at repeated predictor positions accumulate in FP32 before the backbone backward.

Frozen scorers also reuse immutable K/V at the start of diverging histories. Each worker caches one exact anchor of 1,025 to 8,192 tokens per frozen model and evaluates each suffix at its original position. Sliding layers retain their native window. This runs in addition to nested scoring. The regression tests compare branched output against independent causal forwards.

Use `--prefix-reuse nested` to share longest inputs across student and frozen forwards without reusing branch K/V, `frozen` to reuse prefixes only on frozen scorers, or `off` to replay each call separately. Pass the option to the online launcher or before the `oprd100` subcommand. The update report gives processed model input tokens and call counts by model. Saved checkpoints can continue with any of these replay settings.

Replanning the 1,335 admitted calls from update 1 reduces student forwards to 622 and student input tokens from 16.33M to 8.78M. With three student workers, the combined frozen plan feeds 5.96M input tokens per frozen model. These are workload counts on the recorded rollouts. Three separate B200 probes compared original and merged replay with the actual BF16 12B at 1, 2 and 3 passes. The student replay was 2.93–3.09× faster on those short batches. All 164 sampled log probabilities matched and the minimum measured gradient cosine was 0.99927. In real SWE, Support and App branch probes, BF16 cached scoring changed one of 288 alignment signs under reverse-KL guidance. A separate integrated B200 run of seven recorded calls across SWE, Support and App used the actual 12B student, 31B teacher and reverse-KL guidance. The same zero-LR replay and optimizer step took 6.78 seconds without reuse and 5.30 seconds with reuse. Loss, clip fraction and reported gradient norm matched on that sample. Full-round elapsed time depends on the mix of nested turns, branches and rollout lengths.

## Adaptive replay offload

The online launcher defaults to `--replay-offload adaptive`. An optimizer-free, dedicated B200 student replica can retain activation checkpoints in VRAM through 45,056 input tokens at 1 pass, 40,960 at 2 passes or 36,864 at 3 passes. These ceilings cover the BF16 12B split-QKV Inkling configuration with activation checkpointing. The runtime also checks driver free memory and reclaimable allocator memory after existing allocations, including accumulated gradients. The optimizer GPU and any replica without sufficient headroom continue to offload calls above 32,768 input tokens. Use `--replay-offload host` to select that policy for every replica.

A resident forward OOM retries the call with CPU offload before it has changed gradients. If an OOM happens during the loss or backward of a resident call, the affected replica clears its partial gradients and replays its partition once with host offload. Replica gradients merge only after the partitions succeed, followed by one optimizer step. The update report records counts for each long-call path, recoveries and peak reserved GPU memory.

In paired B200 student-only runs with gradients already accumulated from a short saved call, a 36,666-token 2-pass replay went from 32.90 to 26.33 seconds and peak reserved VRAM from 101.98 to 113.83 GiB. A 36,537-token 3-pass replay went from 45.31 to 36.91 seconds and peak reserved VRAM from 102.83 to 116.62 GiB. Loss and clipping count matched on both pairs. Sampled BF16 gradients differed slightly with residency. These timings cover student replay, with one real long call per trial. A paired three-GPU update probe with the 31B teacher, a 33,180-token 1-pass call and a zero-learning-rate AdamW step took 21.88 seconds with host offload and 17.79 seconds with adaptive residency. Loss, clipping fraction and reported gradient norm matched. The probe uses three captured calls.

## Run a round manually

Run these commands from the repository root.

```bash
py=private_record/.venv-b200/bin/python
recipe=competition.gemma12b.mixed_rl.oprd100
run=private_record/phase1/mixed-rl/inkling-oprd100-split-qkv
"$py" -m "$recipe" plan
"$py" -m "$recipe" draw
```

The draw writes `$run/rounds/round-N/{round.json,actor.jsonl}`. Collect one round of depth-bound student receipts into the same directory as `receipts.jsonl`, then grade and update. The following commands use round zero.

```bash
r="$run/rounds/round-0"
tau=private_record/phase1/agent-envs/tau2-venv/bin/python
"$py" -m competition.gemma12b.mixed_rl.prepare_round "$r/round.json"
# Collect the four domains' actor rows and native evidence here.
"$tau" -m competition.gemma12b.mixed_rl.rewards "$r/round.json" "$r/receipts.jsonl" "$r/graded.json" --workers 8
"$py" -m "$recipe" update 0
```

The online command collects and grades receipts from all four domains. For a manual run, use the same depth-bound endpoints and preserve the raw engine token evidence for every assistant action. Use the [rollout capture settings](MIXED-RL.md#one-on-policy-grpo-update-with-oprd) on each student worker. The next draw reports its current checkpoint and planned optimizer update. The milestone hook runs evaluation after the checkpoint and update history are published. To retry a milestone explicitly run `"$py" -m "$recipe" evaluate 20` with the original run settings. Results live under `$run/eval-20-pass1-half-five/`, with the update number in the directory name.

The first draw and schedule checks use the real local pool and checkpoint metadata. They generate no trajectories. A short test of the optimizer flags with synthetic 48-layer Inkling weights covers the top-100 support, fixed negative coefficient and full-loop backward. Production wall-clock time and development scores must be measured when the run executes.

## Inkling E4B run

The new run starts from `looped-gemma-4-E4B-it` and uses the frozen `gemma-4-31B-it` teacher. Replay gathers detached student logits at the trajectory's assigned depth for the restricted reverse-KL OPD descent direction. As in the 12B run, the support is the student's top 100 token IDs plus its sampled action. Backpropagation follows all executed passes. The student uses the original E4B context limit of 131,072 tokens and the existing length and turn limits of each environment.

The default E4B run targets 100 optimizer updates. Linear warmup takes five updates and reaches `1e-6`, which stays constant through update 100. AdamWBF16 is configured with weight decay `0.01`. The aligned coefficient starts at 0.5 and reaches zero at update 45. The opposing coefficient stays at zero. The verifier uses task rewards with length and turn penalties disabled. Thirty-two problems with eight samples each give 256 planned rollouts per round.

| Domain | Retired run pool | Problems per round |
|---|---:|---:|
| Software | 2,623 | 4 |
| Support | 1,977 | 4 |
| Research | 8 | 4 |
| App | 3,199 | 4 |

The initial release `dbcfa50ccee6d95684054703a65c3093304288a8147f3aa97810c0c48caa1771` supplies the six citation tasks and two search tasks described in the [Research calibration notes](MIXED-RL.md#research-dataset-calibration). The four Research problems in a round are distinct. Each new draw can reuse problems from earlier rounds.

The first filtered release `65eea3de2022fa4a2e45d15ebfcda4bf1cfd1090ce6658b404dd44179da2cbcf` excludes 122 SWE-smith tasks whose patch paths overlap a declared test path. Of these, 91 overlap an F2P path and 31 overlap P2P paths only. The derived release `ab3280336ed3bc44fcff531da06893c307d4f675931ddf03d7e6b46376264700` also excludes 12 additional tasks where the F2P tests point to apparent Python implementation modules that test removal can delete. Its software pool retains 1,976 SWE-smith tasks and 647 SWE-Gym tasks. Support, Research, App, and the difficulty labels for retained tasks carried over from the initial release. Existing round manifests keep their recorded release.

Fresh E4B draws use the [five-domain release](MIXED-RL.md#dataset-snapshot) and its [sampling and depth quotas](MIXED-RL.md#student-depth-and-filtering). Set `--problems-per-round 16` on the online launcher or the OPRD `plan` and `draw` commands to use 16 problems with eight rollouts each. The default run uses `private_record/phase1/mixed-rl/inkling-e4b-oprd100-exclude-zero-of-eight/`. Use `--no-exclude-zero-of-eight` for the full candidate pool and the original unsuffixed directory. The 16-problem mode adds a `-16x8` suffix before any filter suffix. Saved round manifests preserve their recorded sample and depth assignments.

The filter uses the pinned source patches and test paths as a conservative check before sampling. It preserves the excluded task records under the original release. Restoring a specific excluded task would require keeping its editable implementation in the actor checkout, separating protected tests, and confirming the empty and gold controls in the resulting environment.

The first draw for update 4 stopped before the optimizer because all four software fixtures failed preflight. The draw and its 94 successful episode receipts and 34 error receipts were archived under the run's `aborted-draws/` directory. Update 4 was redrawn on the first filtered release using the published update-3 checkpoint. One newly drawn Patsy task revealed that test removal can delete a required implementation file outside the paths touched by the repair. Preparation now also checks the actual pinned actor diff for these deletions before starting an unprepared software fixture.

The scheduler can reassign an unused rollout GPU to an outstanding depth after its current calls finish. The stock 12B support customer uses a dedicated endpoint until no support episodes need it. Guided replay uses up to three student devices and one teacher. From update 45 all four can replay student calls. The run keeps optimizer checkpoints at updates 20, 40, 60, 80 and 100, the latest even-numbered recovery checkpoint, and the latest checkpoint. Each twentieth update runs the five-benchmark pass@1 evaluation.

A 49,152-token depth-three replay probe on a secondary B200 took 20.29 seconds with resident checkpoints and 32.64 seconds with host offload. Both trials reported the same replay loss and clipping count. Resident replay reserved 147.65 GiB at peak. The adaptive policy keeps a call resident only within the measured length and available-memory limits. This probe measures student replay and excludes rollout, grading, optimizer, and checkpoint time.

During the first SWE preparation, the pinned Patsy fixture's runner applied the gold patch and then restored `patsy/design_info.py`, which contains the required inline test. Both controls failed that test. Preparation recognizes this fixture failure when the reverted file matches the bound gold diff and the first required failure. It excludes the issue from the update without changing the native tests or assigning zero reward to the model.

The Patsy and RoaringBitmap reference diffs reverse SWE-smith's injected bug commits. Reconstructing them from the pinned branches reproduced both stored control hashes. The pinned Patsy actor checkout also removes `patsy/design_info.py`, including its implementation. The Patsy fixture remains ineligible until its actor source and native test protection are repaired. The RoaringBitmap reference patch applied cleanly and the native Go command hit the 240-second production deadline. A separate CPU probe with test and case limits of 480 and 540 seconds also timed out, with the `roaring64` test binary still running at the last check. Production limits and the unscorable disposition stay as recorded for the run.

The first production update admitted seven mixed-reward groups, all at one pass. Four groups had uniform zero reward and five were invalid. Replay processed 172,987 sampled tokens in 123.65 seconds, with 276 student forwards for 437 sampled calls and no OOM retries. Collection took 1,293 seconds. A single support episode made two 32,768-token customer calls and drove the tail. The retired run capped each frozen customer call at 4,096 output tokens from the second round. The current E4B launcher allows 32,768 output tokens per call for both the student and the frozen customer. A customer response that hits the generation limit is inconclusive. The first round's longest uncapped customer response was 3,790 tokens among 210 recorded turns.

The vLLM adapter treats the skipped K-normalization scales in E4B's 18 shared-KV decoder layers as buffers. The suffix receives already normalized keys from its producer layers. The adapter accepts both the original conversion, which includes these unused scales, and the HF-saved optimizer checkpoint, which omits them.

A separate audit of the first round recovered results for 15 of the 16 software patches from the two calibrated issues. One passed and 14 failed. Twelve failures were verified after the grader learned to recognize repeated reports of one broken import or syntax error in the patched source. The remaining patch has ambiguous collection evidence. This audit does not change the published optimizer update, which used no software groups.

Second-round checks found a native mypy test that reports its internal assertion as `SystemExit: 2`. For that pinned issue the verifier now checks the exact assertion and required node. The empty control scored 0 and an isolated gold run scored 1. An AWM inventory endpoint also raised a SQLite integrity error on a model-requested write. The App worker now returns the native HTTP 500 response to the agent on such a failure so it can continue the episode.

### SWE grading after the retired run

The grader observes collection errors in Python 3.8 guests and recognizes a candidate syntax error in SWE-Gym when an official test cannot load the exact source postimage in the candidate diff. SWE-smith can also score a candidate-created scratch test that raises a Trio deprecation exception during collection. This requires a native exception witness and an exact added-file match against the pinned baseline. An ambiguous collection error or timeout still leaves the group unscored. A native CPU replay scored the two missing MONAI and three missing Trio patches as zero. With the existing valid receipts, each historical group has two successes and six failures.

Each four-vCPU training guest now has 12 GiB of RAM and runs two distinct final-patch tests concurrently in isolated containers and working directories. A test container retains its two-CPU, four-GiB limit. The eight guest slots cap the configured guest CPUs at 32, which matches the current NHN container's CPU quota. This change increases batch concurrency. The deadline for an individual test suite stays at its configured value. Set `HALO_SWE_PATCH_WORKERS=1` for a serial comparison within one guest.

One CPU benchmark used a fresh guest for each arm and graded the same six distinct sqlparse patches, including its reference patch. Elapsed time including guest startup was 261.92 seconds with one patch worker and 155.60 seconds with two, a 1.68× throughput increase for this batch. All six verdicts agreed. The replay receipts and timing summary are in `private_record/phase1/jobs/mixed-swe-archive-replay-591m9zrt/`.

```bash
private_record/phase1/agent-envs/tau2-venv/bin/python -u -m competition.gemma12b.mixed_rl.online \
  --student-model e4b --reference-source student --guidance-direction reverse-kl \
  --prefix-reuse all --replay-offload adaptive --until-update 75
```

The participant stopped this experiment during the redrawn fourth rollout round. Three optimizer updates had completed. The scheduled restart was canceled and the remaining update-3 model and optimizer checkpoint was removed, freeing 47,870,888,256 bytes. The base model, episode receipts, and logs remain available. Logs and the completed update history for this retired run are stored under `private_record/phase1/mixed-rl/inkling-e4b-oprd75/`.

## Dory E4B run

Run each E4B variant on its own four-GPU server. Both launchers enable verified SWE sampling. They share the five-domain pool, rollout limits, full-loop backpropagation, reverse-KL guidance and optimizer schedule. [Dory uses a gated anchor recurrence](../looped/README.md#dory-style-e4b-checkpoint).

```bash
./competition/gemma12b/mixed_rl/run_inkling_e4b.sh
./competition/gemma12b/mixed_rl/run_dory_e4b.sh
```

Default run directories under `private_record/phase1/mixed-rl/` are `inkling-e4b-oprd100-exclude-zero-of-eight-verified-swe/` and `dory-e4b-oprd100-exclude-zero-of-eight-verified-swe/`. Rerun the same command to resume. The launchers accept `--run-dir`, `--until-update` and `--problems-per-round` for custom runs. Each host uses the SWE audit queue's local VM slot directory unless `HALO_SWE_SLOT_DIR` is set explicitly.

## Four-domain E4B run with last-pass backpropagation

```bash
./competition/gemma12b/mixed_rl/run_e4b_no_swe.sh
./competition/gemma12b/mixed_rl/run_e4b_no_swe.sh --student-model e4b
```

The launcher starts Dory E4B from the converted base checkpoint. The `e4b` model selection starts Inkling E4B in its own run directory. These 100-update runs use eight problems apiece from Support, Research, App and Math·Science with eight rollouts per problem. Samples are distinct within a round. The frozen E4B zero-of-eight filter runs before drawing. The existing routing assigns 20 problems to one pass, six to two and six to three. All attempts for a problem share its assigned depth. Valid peers in a partially graded group keep their centered advantages when their rewards vary. Individual errors are appended to `grading-errors.jsonl` in the run directory.

`--last-pass-backprop` selects `loop_backprop_passes=1` for both model variants. Earlier Dory state or Inkling block messages enter the final pass as values. Gradients flow through the final pass, including its gate or readers, and the live prefix and suffix. The updater loads the repository forward for older E4B checkpoints and saves that implementation with new weights. The existing E4B optimizer, rollout caps and reverse-KL guidance schedule apply.

The controller starts one student replica per depth and a frozen customer on the fourth GPU. It reassigns the customer GPU to a student depth when Support finishes and moves idle student capacity to outstanding depths. In the four-domain run, Support and the single-call Math·Science queue each use 24 rollout workers. Research and App each use 16. The serving endpoints enforce their own per-replica sequence limits.

The latest checkpoint is available for rollout and resume. A rolling recovery checkpoint is retained every five optimizer updates. Evaluation runs at updates 20, 40, 60, 80 and 100 on fixed half panels for Support, Research, App, AIME and MMLU-Pro at depths one through three. A milestone checkpoint can be rotated out once its evaluation is complete and a newer recovery checkpoint has been published. The per-round history and evaluation reports remain available.
