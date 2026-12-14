# Reproduce Inkling Gemma v6.0

Run all commands from the root of the Halo checkout. The recipe starts from Gemma 4 E4B IT, trains on v3.0 and evaluates on Dev v3.0. The [submitted checkpoint](https://huggingface.co/raymin0223/Gem2a) is **update 43**. The run originally targeted 50 updates and ended after 43. The v6 launcher now stops at 43 so the final update and its optimizer state are retained.

| Question | Guide |
| --- | --- |
| Where did the tasks come from? How did screening, filtering and routing work? | [Data, difficulty and overlap checks](DATA.md) |
| What does a fresh machine need? | [Hardware, dependencies and pinned assets](RUNTIME.md) |
| Which layers repeat and what changes on pass two? | [Architecture and differential attention](../looped/README.md#inkling-architecture-v60) |
| How do I compare stock E4B with both depths? | [Scoring, lengths and resumption](EVALUATION.md) |

## 1. Prepare the workspace

Use a fresh checkout with Python 3.12 and the [host prerequisites](RUNTIME.md#host-and-storage). Download the [frozen data package](https://huggingface.co/datasets/raymin0223/gem2a-agents-v3) to the path below or set `DATA_PACKAGE` to its location. It is a separate input. A checkout alone does not include tasks, weights, virtual environments or evaluation evidence.

```bash
recipe=competition/gemma12b/reproduce
root=private_record/reproduction/v6
run="$root/run"
export DATA_PACKAGE="${DATA_PACKAGE:-$root/data-v3.0}"
python3.12 "$recipe/setup_runtime.py" prepare --dry-run
python3.12 "$recipe/setup_runtime.py" prepare
private_record/phase1/agent-envs/tau2-venv/bin/hf download raymin0223/gem2a-agents-v3 --repo-type dataset --revision c222a07e21b5a0a2484d03663e84a511b45e27e2 --local-dir "$DATA_PACKAGE"
(cd "$DATA_PACKAGE" && sha256sum -c SHA256SUMS)
private_record/.venv-appworld/bin/python -m competition.gemma12b.reproduce.dataset restore "$DATA_PACKAGE"
python3.12 "$recipe/setup_runtime.py" check
python3.12 -m competition.gemma12b.reproduce.audit_data --fixtures --rounds 43
bash "$recipe/train.sh" plan
python3.12 -m competition.gemma12b.reproduce.verify_draw
```

Provision dependencies once before starting the workers. On a prepared host, start with the offline checks. For evaluation without training, use the [shorter setup](RUNTIME.md#prepare-an-evaluation-host) and go to section 4 with the candidate path.

The [packager](dataset.py) restores the exact catalog, per-attempt screening results, labels, routing scores, research database, training fixtures and the standalone development panel. It rejects unexpected hashes and refuses to replace different files. The audit should find 7,058 catalog rows, 2,547 eligible training tasks and 214 evaluation tasks. The [first draw check](verify_draw.py) reads about 16.6 GB of initial weights and configuration on CPU, creates a temporary training draw and checks the exact task, depth, rollout seed and actor files against hashes for the selected schedule. It does not start training.

| Package path | Contents |
| --- | --- |
| `manifest.json` | SHA-256 digests of package files and identifiers for both datasets |
| `train/agents.jsonl` | 6,968 training rows outside AppWorld |
| `train/appworld.bundle` | 90 AppWorld train rows and the catalog's metadata, labels and routing files |
| `runtime/fixtures.zip` | AWM and TaskSync source, databases, workspaces and an inventory |
| `runtime/papers.sqlite3` | Frozen local paper index |
| `eval/dev-v3.0.bundle` | Ordered selection of 55 τ², 101 AgentHop and 58 AppWorld tasks |

The restore command reads both protected bundles with the installed AppWorld package. It requires no separate key exchange. Keep unpacked data, training traces and tool outputs private. Only the owner of the original experiment needs to [rebuild a package](#rebuild-the-local-data-package).

## 2. Train through update 43

Choose **one** placement below. Both run the [v6 launcher](../mixed_rl/run_inkling_e4b_arch_v6_agent_12_20.sh) with a separate output directory. An empty directory starts a new run. Repeating the same command resumes the last committed update and any saved draw. Use only one main trainer per directory.

### Select the TaskSync schedule

**Fresh training uses the stricter filter from the first draw.** With `--exclude-zero-of-eight` on, TaskSync needs at least one cumulative point across eight E4B screening attempts. This keeps 28 tasks. Commands without `--historical` use this default.

The original run kept 128 TaskSync tasks in the first 18 rounds and first applied the stricter rule in round 19, after update 18. To reproduce that schedule, use the commands below in a separate directory. The first 18 rounds use different sampling pools. [Data and run history](DATA.md#tasksync-in-fresh-training-and-the-original-run) explains the threshold and how to verify the recorded transition.

```bash
python3.12 -m competition.gemma12b.reproduce.audit_data --historical --rounds 43
python3.12 -m competition.gemma12b.reproduce.verify_draw --historical
bash competition/gemma12b/reproduce/train.sh --historical plan
bash competition/gemma12b/reproduce/train.sh --historical local
```

For a two-host historical replay, pass `--historical` before each action on both hosts and use the same separate directory for all three processes. The default directory for this mode is `private_record/reproduction/v6/historical-run`. A resume checks the saved filter schedule before launching. The historical option changes the data filter schedule only. Both modes use the current rollout timeout settings.

### Prompt and tool changes

> [!NOTE]
> We found prompt and tool issues during the original run. We left the running trainer in place. The corrections take effect when a process loads the updated code. Earlier rollouts keep their original grades. The grading rules and training catalog are unchanged.

| Domain | Where the change applies | Current behavior |
| --- | --- | --- |
| τ² Airline | Training and evaluation | [Support prompt v6](../mixed_rl/support_prompt.py) explains how to supply `payment_id` and `amount` for a confirmed new booking. Split payments must cover the total including fees. The agent supplies the arguments and the tool validates them without automatic correction. |
| AppWorld | Training and evaluation | The [ReAct example](../agents/app_react.py) now selects the right account, saves the login token and uses the installed API schema. The [execution environment](../agents/appworld_world.py) preloads `_strptime` so date parsing works. |
| AgentHop | Evaluation only | [Section lookup](../docs/AGENTHOP.md#section-lookup) accepts `A`, `Introduction` or the exact displayed pair `(A) Introduction`. The training reader is unchanged. |

**Original run.** The saved draws used support prompt v5 in rounds 1–23. Round 24 (`rounds/round-23/round.json`) first recorded v6 in `support_role_guidance.airline`. Check AppWorld episodes independently because each worker loads the code when it starts. New receipts record `evidence.appworld_mode` and `evidence.prompt_sha256`. Earlier receipts can lack both fields.

**Reproduction.** Both training commands use the current prompts for fresh draws. `--historical` restores the TaskSync filter schedule only. For a [matched evaluation](EVALUATION.md#scoring-and-output-length), keep the same defaults for stock E4B and both Gem²a depths. To inspect the earlier AgentHop or AppWorld behavior, use `--research-section-mode strict` or `--appworld-mode original` in a separate output directory. Both options leave the τ² prompt at v6.

### One host with four B200 GPUs

```bash
bash competition/gemma12b/reproduce/train.sh local private_record/reproduction/v6/run
```

This mode collects rollouts, grades episodes and runs replay locally. It keeps the model, sampler, optimizer and stop rule of the two-host recipe. Independent generation, timing and floating-point order can change grades and final weights.

### Original placement with two four-GPU hosts

Mount the checkout and all data at identical absolute paths. Reserve GPUs 0–3 on both hosts. Use a separate terminal for each process. The auxiliary processes stay alive while the main host advances through both phases.

1. On the auxiliary host, start the rollout worker. Wait for `run/rollout-queue/worker.json` to report `ready`.
2. On the main host, start `shared`. It runs through update 4 with local replay, then resumes in the same directory with balanced replay through update 43.
3. Once `run/checkpoints/owner.json` exists, start the replay worker on the auxiliary host. The first balanced round compares gradients and timings before splitting subsequent work. The main host applies all optimizer updates. Stop both auxiliary workers after training finishes.

```bash
# Auxiliary host, terminal A
bash competition/gemma12b/reproduce/train.sh rollout-worker private_record/reproduction/v6/run

# Main host
bash competition/gemma12b/reproduce/train.sh shared private_record/reproduction/v6/run

# Auxiliary host, terminal B
bash competition/gemma12b/reproduce/train.sh replay-worker private_record/reproduction/v6/run
```

The [wrapper](train.sh) selects 32 application rollout workers, a deep replay batch of 32 and a GPU memory utilization setting of 0.85. It initializes an exclusive queue for the auxiliary GPUs and preserves existing operator controls on restart. See [rollout scheduling](../docs/SHARED-ROLLOUT.md) and [replay calibration](../docs/SHARED-REPLAY.md) for diagnostics.

### Read the training plan

| Setting | Value |
| --- | --- |
| Student | Stock E4B IT converted with seed 42. Layers 7–24 repeat once at depth two. FFN and per-layer embeddings stay shared. The second pass uses readers, its own attention and norms, and differential attention. |
| Draw | Seed 42. Support, Research and App rotate quotas of 11, 11 and 10. Each of 32 tasks requests eight trajectories. [Routing](DATA.md#reproduce-the-v6-draw) assigns 12 tasks to one pass and 20 to two passes. |
| Generation | Thinking on, temperature 1, top-p 1, top-k disabled. Longer two-pass work starts early. A frozen 12B IT model plays the τ² customer. |
| Optimization | [Halo environmental GRPO](../mixed_rl/halo_round.py), full backpropagation through both passes. DAPO reduction, clipping at 0.20 and 0.28, beta 0, weight decay 0.01. |
| Schedule | Learning rate rises from 2e-7 to 1e-6 over updates 1–5. Reverse-KL guidance uses the frozen 31B IT teacher and student reference on a top-100 support. Positive guidance falls linearly from 0.5 at update 1 to zero at update 30. Negative guidance stays zero. |
| Checkpoints | Keep models every 10 updates and the latest resumable state. Retain optimizer state only for the latest update. Skip intermediate evaluation. The shared driver supports 100 updates. The launcher sets `stop_after_update=43`. |

There are up to 256 requested episodes per round. The [tail rule](../mixed_rl/rollout_tail.py) can stop waiting once at most six episodes have been outstanding for 180 seconds and each affected group has at least four graded peers. This applies to both depths in every training domain in this no-SWE run. See the [training history](../docs/SHARED-ROLLOUT.md#limit-the-wait-for-the-final-v6-rollouts) for the narrower rules used before update 36. The trainer records those episodes as ungraded. Groups without enough valid, varied rewards do not contribute. Count optimizer updates from checkpoint history because a round may yield no update.

## 3. Verify and stage the selected model

For the original schedule, use `run="$root/historical-run"` in the commands below. The default fresh schedule uses `run="$root/run"`. Inspect `run/checkpoints/history/` and `run/checkpoints/update-43/` under the chosen output root. The [exporter](export_model.py) checks the update report against its history, the v6 configuration, the model code and the weight header. It copies only inference files to a new local directory and prints their SHA-256 digests. Allow about 16.6 GB for the copy.

```bash
root=private_record/reproduction/v6
run="${run:-$root/historical-run}"
python3.12 -m competition.gemma12b.reproduce.export_model --run "$run" --update 43 --check-only
python3.12 -m competition.gemma12b.reproduce.export_model --run "$run" --update 43 \
  --output "$root/model-43" > "$root/model-43.sha256.json"
```

An evaluation can also read the checkpoint directory directly. Use the included [vLLM plugin](../looped/vllm_plugin/) for the recurrent model. A stock E4B server does not implement the second visit.

## 4. Evaluate the saved weights

Free the four GPUs before scoring. For a single model and seed, use the [214-episode scoring command](EVALUATION.md#score-one-model-with-one-seed). The preflight checks assets and the evaluation plan without serving. The second command starts a matched comparison across three model settings and three seeds for **1,926 episodes**. [Evaluation details](EVALUATION.md) cover individual models, task budgets and resuming interrupted trials.

```bash
root=private_record/reproduction/v6
py=private_record/phase1/agent-envs/tau2-venv/bin/python
eval_module=competition.gemma12b.reproduce.evaluate_v6
"$py" -m "$eval_module" --checkpoint "$root/model-43" --output "$root/eval-43" --preflight
"$py" -m "$eval_module" --checkpoint "$root/model-43" --output "$root/eval-43" --gpus 0 1 2 3 --seeds 42 43 44
```

Read `eval-43/summary.json` for per-seed and aggregate pass@1, correct counts and mean assistant completion tokens per episode. The three models share the same task IDs, harnesses and frozen customer. Keep intermediate logs and the seed-level results for verification.

## Rebuild the local data package

This optional step needs the original frozen experiment files. The restored release is sufficient for training and evaluation. The [source history](DATA.md) explains how the upstream screens produced the retained tasks and which rejected rows are unavailable in the package.

```bash
private_record/.venv-appworld/bin/python -m competition.gemma12b.reproduce.dataset \
  pack private_record/reproduction/v6/repacked-data-v3.0
```

The destination must be new. Verify equality using the restored catalog and panel hashes. Bundle and ZIP bytes may change on repacking. Review source terms and derivative redistribution rights before publishing any package.
