# Run rollouts on two hosts through a shared filesystem

For fresh training, start with the [v6 reproduction guide](../reproduce/README.md#select-the-tasksync-schedule). It applies the TaskSync threshold from round 1. The lower-level commands on this page preserve the original round 19 switch.

The main host assigns episodes, grades them, runs replay, applies optimizer updates and saves checkpoints. An auxiliary host joins when its GPUs are available. With four GPUs per host, the two containers can use up to eight GPUs. That count includes a customer simulator on each host serving Support episodes.

Both containers must see the checkout, data, checkpoints and episode workspaces at the same absolute paths on the shared Lustre filesystem. They exchange assignments and results through files. Each host runs its own vLLM servers on `127.0.0.1`.

For [single-host reproduction](SHARED-REPLAY.md#reproduce-training-on-one-host), pass `--local-only` first to the v6 launcher. This disables both shared rollouts and shared replay. Sharing the backward pass requires a [separate replay worker](SHARED-REPLAY.md).

## Start one trainer and one rollout worker

Run all commands from the repository root in each container. Give concurrent experiments separate queue directories. The default queue is `private_record/phase1/queues/agent`. For an optional custom queue, set the same path on both hosts before launching v6 and use it in all status and policy commands.

```bash
export HALO_ROLLOUT_QUEUE=private_record/phase1/queues/agent-v6
```

### 1. Start the worker on the auxiliary host

Run this command once. If `mixed_rl.rollout_worker` already watches the queue, keep it running.

```bash
tmux new-session -d -s halo-rollout \
  -e "HALO_ROLLOUT_QUEUE=${HALO_ROLLOUT_QUEUE:-private_record/phase1/queues/agent}" \
  'bash competition/gemma12b/mixed_rl/run_inkling_e4b_arch_v6_agent_12_20.sh --worker'
```

The launcher runs `private_record/phase1/agent-envs/tau2-venv/bin/python -u -m competition.gemma12b.mixed_rl.rollout_worker --queue <queue>`. This worker can also serve v5. The detached tmux session survives a terminal disconnect while the container stays up.

The worker waits on CPU and checks the queue and GPUs every three seconds by default. To split long episodes from the first assignment, wait for `reason` to read `ready` in the following file. By default, all GPUs must stay idle for 60 consecutive seconds.

```bash
queue=${HALO_ROLLOUT_QUEUE:-private_record/phase1/queues/agent}
cat "$queue/worker.json"
```

### 2. Start training on the main host

Choose one launcher. To resume a run, supply the original `--run-dir` and training options.

For v5, pass the queue explicitly.

```bash
bash competition/gemma12b/mixed_rl/run_inkling_e4b_arch_v5_agent_12_20.sh \
  --rollout-queue "${HALO_ROLLOUT_QUEUE:-private_record/phase1/queues/agent}"
```

For v6, the launcher enables the queue by default. Use `--rollout-queue PATH` to override it on the main host. The auxiliary worker must watch that same path.

```bash
bash competition/gemma12b/mixed_rl/run_inkling_e4b_arch_v6_agent_12_20.sh
```

The v6 reproduction stops after 43 optimizer updates. OPRD guidance drops linearly from 0.5 at update 1 to zero at update 30 and stays there. The learning rate reaches `1e-6` after five warmup updates. Each round draws 12 one-pass problems and 20 two-pass problems with eight rollouts per problem. The default run directory name includes `arch-v6` and `warmup-5-anneal-30`.

To inspect the schedule before training, pass `--plan` first. Check for `stop_after_update=50` and `oprd_anneal_updates=30`. The shared trainer's upper bound is `updates=100`. If the worker is offline, the main host starts immediately. A worker that joins later can take pending episodes.

### 3. Check which host runs each episode

The main log labels episodes with `host=main` or `host=auxiliary`. On the auxiliary host, inspect the latest worker output with tmux.

```bash
tmux capture-pane -pt halo-rollout -S -40
```

| Location | What to inspect |
|---|---|
| Queue directory, `worker.json` | While `state=idle`, check `reason` and `gpus`. The worker switches to `loading` while it loads the model and `ready` when it can take assignments. |
| Queue directory, `active.json` | The current round path, checkpoint, pending draws and auxiliary assignments. The trainer removes the file after collection. |
| Round directory, `auxiliary/<ticket>/<worker>/` | Keep `worker.log`, vLLM logs, `progress.json` and tool workspaces for regrading. |
| Round directory, `receipts.jsonl` and `graded.json` | The trainer's final rollout records and scores. |

## Change GPU policy during a run

On either host, replace the queue's `control.json` with one of the policies below. The worker picks it up on the next poll. Write the temporary file in the same directory so the rename is atomic.

To pause the worker and release its GPUs, run the following commands.

```bash
queue=${HALO_ROLLOUT_QUEUE:-private_record/phase1/queues/agent}
printf '%s\n' '{"enabled":false}' > "$queue/control.tmp"
mv "$queue/control.tmp" "$queue/control.json"
```

To resume automatically when all GPUs are idle, restore exclusive mode.

```bash
queue=${HALO_ROLLOUT_QUEUE:-private_record/phase1/queues/agent}
printf '%s\n' '{"mode":"exclusive"}' > "$queue/control.tmp"
mv "$queue/control.tmp" "$queue/control.json"
```

For other policies, substitute one of these JSON objects. Omitted fields take their defaults.

| Desired behavior | Full contents of `control.json` |
|---|---|
| Use whichever of GPUs 1 and 3 are idle | `{"mode":"idle_gpus","allowed_gpus":[1,3]}` |
| Share GPUs 1 and 3 subject to a memory check | `{"mode":"shared","allowed_gpus":[1,3],"gpu_memory_utilization":0.35,"reserve_mib":8192}` |
| Set the default wait and polling periods explicitly | `{"mode":"exclusive","idle_required_seconds":60,"poll_interval_seconds":3}` |

In `exclusive` mode, a foreign process or a failed GPU query stops the entire auxiliary allocation. On a GPU already in use by the worker, memory use can appear before a PID does. The worker retries up to four times at 0.5-second intervals. It stops immediately on detecting a foreign PID and also stops if ownership remains unclear. Check the session's `gpu-release.json` for the reason.

Another process can allocate memory between polls. The `gpu_memory_utilization` setting gives vLLM a target fraction of each GPU's memory. The model and context must fit within that budget.

To stop the worker, run `tmux attach -t halo-rollout` on the auxiliary host and press Ctrl+C. To detach and leave it running, press Ctrl+B followed by D.

### Use four dedicated GPUs per host and pause on a retry

For dedicated hosts, the trainer can use `HALO_EVAL_GPU_MEMORY_UTILIZATION=0.85`, `HALO_OPRD_DEEP_BATCH=32` and `--app-rollout-workers 32`. The following auxiliary policy skips the 60-second wait and checks for other processes every second. It persists in the queue, so restore your usual policy before sharing GPUs with other jobs.

```json
{"mode":"exclusive","allowed_gpus":[0,1,2,3],"idle_required_seconds":0,"poll_interval_seconds":1,"gpu_memory_utilization":0.85}
```

To prevent a second GPU session after a failure, create an empty `pause-on-aux-retry` file in the main run directory before the first round. If the same worker retries the same round ticket, it sets `enabled=false` in the queue's `control.json` before loading a model. The trainer reclaims unfinished episodes. Normal checkpoint transitions issue new tickets. The flag leaves individual retries on the trainer and role changes on idle GPUs unchanged.

After a pause, check the failure and restore the policy for the next ticket. To retry the same ticket, stop the auxiliary worker first, restore the policy and start a new worker. Closing the tmux session stops the controller without restarting it.

## Limit the wait for the final v6 rollouts

The v6 launcher enables `--rollout-tail-cutoff` for shared and local training. The v5 launcher and evaluation wait for all draws by default. To wait for every draw in v6, run the following command on the main host.

```bash
bash competition/gemma12b/mixed_rl/run_inkling_e4b_arch_v6_agent_12_20.sh --no-rollout-tail-cutoff
```

1. The trainer starts a 180-second timer when it has collected 250 of 256 outcomes across both hosts. Collection errors count toward 250.
2. After 180 seconds, the trainer can stop one- and two-pass draws in any training domain in the no-SWE run. Every problem with a pending draw must have at least four valid scores out of eight. A score of zero counts. Pending grades and verifier failures do not count. If any condition fails, the trainer continues collecting and checking without resetting the timer.
3. The trainer records the decision in `tail-cutoff.json`, stops local episode processes and withdraws auxiliary assignments. On its next check, the worker stops that session's servers and jobs. A restart skips those draws even if a result arrives late.
4. The trainer writes the cancellations to `episode-errors/` and `receipts.jsonl`. Entries with `error=timeout_ungraded` in `graded.json` contribute no reward or advantage and stay out of replay. Groups with uniform remaining rewards skip the update.

The main controller loads the policy at startup. To pick up a policy change, resume the main controller from the same run directory after a completed update. The auxiliary workers can stay running. Check the main log for `rollout tail policy remaining_rollouts=6 grace_seconds=180 min_graded_per_group=4 sources=all depths=1,2` when collection starts. Saved cutoff decisions still apply on resume.

In the submitted v6 run, updates 1–13 used a threshold of four remaining draws and six graded peers. Updates 14–35 used six remaining draws and four graded peers. Both periods allowed cancellations only for two-pass TaskSync and AppWorld. Update 36 (round 35 in the log) extended the same six-draw, four-grade rule to all training sources and both depths. All three periods used 180 seconds.

The trainer's `tail cutoff` log line gives the number of stopped draws, the auxiliary share, the wait since six draws remained and the elapsed collection time. Keep `tail-work/` with the round records because grading uses the paths for completed local episodes.

## Scheduling and recovery

The trainer picks the problems, seeds, depths and checkpoint for each round. The worker verifies the checkpoint SHA-256 and starts local vLLM replicas. Both hosts prioritize two-pass App and Support episodes, especially TaskSync, AppWorld and airline. Initial placement favors even draw indices on the main host and odd indices on the auxiliary host. When both have capacity, each takes four of the eight draws.

While the worker loads, the trainer reserves some long draws for up to 90 seconds from the first dispatch. Thereafter, whichever host has a free slot takes the next draw. All turns and tool calls for an episode stay on one host. Once the remaining eligible draws fit on the current auxiliary GPUs, the worker finishes with the models already loaded.

If the worker withdraws or its heartbeat goes stale for 45 seconds, the trainer reclaims unfinished work and ignores late results from obsolete assignments. The trainer grades v5 and v6 agent episodes on CPU as they finish. In rounds that include SWE, it prepares SWE guests and patch caches before grading. Once the trainer finishes replay and the update, the worker reads the checkpoint for the next round.

## Validation scope

A scheduling simulation used the v5 task lists for rounds 26–30. With both hosts ready in round 30, each initially received 24 two-pass App draws and 12 two-pass Support draws among the long jobs. A two-process test on shared storage checked checkpoint changes and the grading and replay inputs for 48 results in each of two mock rounds.

The v6 launcher tests checked matching queue paths and assigned all 48 mock draws to the trainer when no worker was available. A live worker on a separate test queue waited for occupied GPUs and responded to pause and resume requests. The first v6 training round generated tokens on four GPUs per host, and the trainer collected results from both hosts. CPU tests cover blocking a retry of the same ticket and admitting the next ticket.

See [assignment logic](../mixed_rl/rollout_queue.py), [worker lifecycle](../mixed_rl/rollout_worker.py), [GPU policy](../mixed_rl/gpu_guard.py), [training controller](../mixed_rl/online.py) and [OPRD training](OPRD100.md).
