# Optional two-host replay for Inkling Gemma v6.0

For fresh training, start with the [v6 reproduction guide](../reproduce/README.md#select-the-tasksync-schedule). It applies the TaskSync threshold from round 1. The lower-level commands on this page preserve the original round 19 switch.

## Reproduce training on one host

From the repository root, use an empty run directory for a fresh start. Reusing a run directory resumes that run. Start only one trainer per directory.

```bash
bash competition/gemma12b/mixed_rl/run_inkling_e4b_arch_v6_agent_12_20.sh \
  --local-only --run-dir private_record/phase1/mixed-rl/v6-reproduction
```

Put `--local-only` first. The trainer needs no auxiliary worker, shared queue or connection to another trainer. It keeps the v6 schedule of 43 updates, OPRD guidance annealed to zero at update 30, 12 one-pass and 20 two-pass problems per round, eight draws per problem and the [rollout cutoff](SHARED-ROLLOUT.md#limit-the-wait-for-the-final-v6-rollouts). Execution placement stays outside the checkpoint's training recipe.

## Choose where to compute gradients

| Main launcher option | Rollout | Replay and backward pass |
|---|---|---|
| `--local-only` | Local | The trainer computes every gradient. |
| Default or `--shared-replay off` | Shared queue available | The trainer computes every gradient. |
| `--shared-replay verify` | Shared queue available | Both hosts compute the last shard. The trainer compares the two and uses its own gradients. |
| `--shared-replay offload` | Shared queue available | The worker computes the last shard after a successful comparison for the current setup. |
| `--shared-replay balanced` | Shared queue available | Both hosts first compute a complete round. If numerical and timing checks pass, each computes half of subsequent rounds. |

The main host always applies the optimizer update. To keep auxiliary gradients out of the update, choose `--local-only`, `off` or `verify`. GPU execution order can affect rounding even with identical weights and inputs. One successful comparison cannot guarantee bitwise equality on later updates. Independent runs can also differ in rollout order and generated tokens.

## Start two hosts

Both containers need the checkout, model files and training outputs at identical absolute paths on shared storage. The [rollout worker](SHARED-ROLLOUT.md) and replay worker are separate processes. Use the same `run` path on both hosts.

Start the trainer on the main host first.

```bash
launcher=competition/gemma12b/mixed_rl/run_inkling_e4b_arch_v6_agent_12_20.sh
run=private_record/phase1/mixed-rl/v6-shared
bash "$launcher" --run-dir "$run" --shared-replay balanced
```

Once `$run/checkpoints/owner.json` exists, start the replay worker on the auxiliary host. To exit after one ticket, append `--once` inside the quoted command.

```bash
launcher=competition/gemma12b/mixed_rl/run_inkling_e4b_arch_v6_agent_12_20.sh
run=private_record/phase1/mixed-rl/v6-shared
tmux new-session -d -s halo-replay "bash $launcher --replay-worker --run-dir $run"
```

If the replay worker is unavailable, the trainer handles the round locally. A process launched with `--worker` collects rollouts only. The `--replay-worker` process claims GPUs when the trainer publishes a replay job and releases them when the job finishes.

## Split the round evenly with balanced replay

Both hosts read the full round in the same order. With four GPUs per host, each has three student GPUs while OPRD uses the teacher and four once guidance reaches zero. The same cost function partitions the round into six or eight shards. Each prefix stays in one shard. Both hosts normalize the loss by the number of action tokens in the entire round.

Each host sums its gradients before the worker transfers one aggregate to the trainer. The trainer adds the two aggregates, clips the gradient, applies one AdamWBF16 update and saves one checkpoint. Increasing the shard count changes the order of BF16 additions.

### Check accuracy and cost before sharing updates

On the first eligible update, the trainer uses its original local partition. The worker processes the two proposed halves in sequence and sums their gradients. The trainer compares the results before clipping and discards the worker's gradients for this update. The next round uses both hosts only if all checks pass.

| Check | Requirement |
|---|---|
| Aggregate gradient | Cosine similarity ≥ 0.999, relative L2 error ≤ 5%, difference in L2 norms ≤ 2% |
| Loss and counters | Relative loss tolerance of `1e-4` or absolute tolerance of `1e-5`. Clipping and out-of-range counts must match exactly. |
| Estimated replay time | The slower worker half plus file writes, file reads and excess startup time must take at most 85% of local replay time. |

These thresholds govern where replay runs. They do not establish downstream model quality. A `calibrated` record means the checks passed. Use the next round's `balanced` record for actual parallel timings.

A `rejected` result keeps replay local for that worker session and configuration. If a transfer fails during balanced replay, the trainer discards partial gradients, recomputes the full round locally and disables sharing for that configuration and session. A failure during the final gradient merge aborts the update before checkpoint publication.

The same run and worker session reuse the placement decision when OPRD reaches zero if the code, runtime, physical GPU count and other relevant settings stay fixed. The teacher-free phase then has no independent calibration. Restarting the worker or changing the code or physical GPU count requires a new check.

Calibration costs additional GPU time because both hosts compute the full round. Track elapsed time and total GPU usage separately. For example, reducing a 13-minute run on four GPUs to eight minutes on eight GPUs would increase usage from 52 to 64 GPU-minutes.

## Keep the original partition with verify or offload

1. The trainer publishes a single-use ticket in `<run>/.shared-replay/active.json` with the checkpoint identity, input hashes, code and runtime details, and training settings. Both hosts read the same `round.json`, `graded.json`, `receipts.jsonl` and checkpoint. This file exchange requires no direct network port between hosts.
2. Both hosts construct the same three or four shards. The worker processes the final shard on one student GPU with an additional teacher GPU while OPRD is active. The original shard boundaries, turn order, prefix cache, global action-token denominator and gradient summation order stay intact.
3. The worker writes each gradient in its original dtype, then publishes a completion record. The trainer checks the ticket, partition, file SHA-256, tensor names, shapes, dtypes and finiteness. In `verify` mode it compares all gradient bytes, loss and clipping counters with its own result.
4. The trainer adds gradients in the original order, clips once and updates once. The worker saves neither model weights nor optimizer state.

The `offload` mode requires a valid verification record for the run, worker session, code, GPU type, teacher usage, shard count and settings. A missing or invalid record triggers `verify` first. The OPRD coefficient changes each update, but reaching zero changes both teacher usage and shard count and therefore requires another comparison. Restarting the worker also triggers verification. If a transfer fails or the gradient names, shapes or dtypes change, the trainer recomputes locally and invalidates the record.

## Inspect results and recover from failures

Read `rounds/round-N/shared-replay.json` for the decision and waiting, reading and writing times. A `verified` record means the final shard matched. An `offloaded` record means the trainer used the worker's result. A `local_fallback` record means the trainer kept its own result or recomputed locally. A round with no available worker may have no comparison record.

The trainer uses one transfer file at a time, separate from checkpoints. A full set of 8.26 billion BF16 values takes about 15.4 GiB. Actual size depends on which parameters have gradients. The worker writes only when at least 64 GiB will remain free. The trainer deletes the gradient file after reading it and removes job directories on normal or exceptional exit. After a crash, the next publisher cleans up only directories it owns. Leave active job directories in place.

Control replay GPU access independently in `<run>/.shared-replay/control.json`. The default mode is `exclusive` with a zero-second idle wait. The worker does not restart automatically or retry a failed ticket. Check `<run>/.shared-replay/last-failure.json` for the ticket and failure reason. If the trainer disappears before reading the result, the worker checks whether the offer has expired before removing orphaned gradients.

During the first 120 seconds of replay startup, an already assigned GPU may show exactly 4 MiB of usage before a CUDA process appears. The GPU guard allows initialization to proceed in this case. A foreign process still causes an immediate stop. The exception applies only to replay startup on assigned devices and never to initial admission or rollout workers.
