# Evaluate Inkling Gemma v6 on Dev v3.0

The [runner](evaluate_v6.py) accepts one model and one seed for a single evaluation. The full experiment compares stock Gemma 4 E4B IT (`base`) with one pass (`p1`) and two passes (`p2`) through the same v6 checkpoint. All three use the same [214 development tasks](DATA.md#dev-v30-selection) and trial seeds 42, 43 and 44. One attempt per task, model setting and seed gives **1,926 scored episodes**.

## Public results and exact inputs

The [three-seed release](../evidence/final-results.json) includes all five models. The main score is the arithmetic mean of three rates. For each benchmark divide the total number of successes by the number of task–seed pairs. This gives AppWorld, τ² and AgentHop equal weight even though their sizes differ. The short command in the submission recomputes these percentages from frozen counts on either Git revision. Only the model scoring command below performs inference.

The original-model series includes reruns after the tool fixes. We reran AppWorld, airline support and AgentHop trajectories selected from the earlier traces. The final checkpoint used the updated harness for every trial. A new run starts all 214 tasks from scratch. The AIME and MMLU-Pro checks are outside this agent command. On MMLU-Pro, we rescored each model’s saved answers using the standalone final answer line first.

## Prepare and check the inputs

Run from the repository root. Set `DATA_PACKAGE` to the downloaded data directory containing `manifest.json` and `eval/dev-v3.0.bundle`. Set `V6_CHECKPOINT` to a local checkpoint directory containing `config.json` and the model weights.

On a fresh host, follow the [runtime setup](RUNTIME.md) requirements, including access to the upstream Gemma models. The evaluation setup fetches the stock model, the frozen customer, the benchmark harnesses and their data. Skip these steps if you already prepared the full runtime and restored the release.

```bash
python3.12 competition/gemma12b/reproduce/setup_runtime.py prepare --eval-only
export DATA_PACKAGE="${DATA_PACKAGE:-$HOME/gem2a-agents-v3}"
private_record/phase1/agent-envs/tau2-venv/bin/hf download raymin0223/gem2a-agents-v3 \
  --repo-type dataset --revision c222a07e21b5a0a2484d03663e84a511b45e27e2 \
  manifest.json eval/dev-v3.0.bundle --local-dir "$DATA_PACKAGE"
private_record/.venv-appworld/bin/python -m competition.gemma12b.reproduce.dataset \
  restore "$DATA_PACKAGE" --eval-only
python3.12 competition/gemma12b/reproduce/setup_runtime.py check --eval-only
```

Use a fresh output directory for each experiment. Preflight checks the panel digest, worker and asset paths, model layouts and presence of weight shards. It prints the plan without hashing the weights, opening GPU servers or writing results.

```bash
PY=private_record/phase1/agent-envs/tau2-venv/bin/python
EVAL=competition.gemma12b.reproduce.evaluate_v6
OUT="$HOME/inkling-v6-dev"
"$PY" -m "$EVAL" --checkpoint "$V6_CHECKPOINT" --output "$OUT" --preflight
```

## Score one model with one seed

For a single scoring invocation, use `--seed` (singular). It selects the stock model at depth one or the submitted v6 model at depth two from the checkpoint configuration. This runs 214 episodes. All three student GPUs serve the same model. The fourth GPU serves the frozen customer. Choose a new output directory per checkpoint and seed.

```bash
MODEL="$V6_CHECKPOINT"
SEED=42
RESULT="$HOME/inkling-single/$(basename "$MODEL")-$SEED"
"$PY" -m "$EVAL" --checkpoint "$MODEL" --seed "$SEED" --output "$RESULT" --preflight
time "$PY" -m "$EVAL" --checkpoint "$MODEL" --seed "$SEED" --output "$RESULT"
```

Use `MODEL=private_record/models/gemma-4-E4B-it` for a local baseline. The same scorer accepts a public Hugging Face model ID and one evaluation seed. Use `raymin0223/Gem2a` for the submitted model or `google/gemma-4-E4B-it` for the original model. Choose a fresh output directory outside the checkout.

```bash
MODEL_ID="${MODEL_ID:-raymin0223/Gem2a}"
SEED="${SEED:-42}"
private_record/phase1/agent-envs/tau2-venv/bin/python -m competition.gemma12b.reproduce.evaluate_v6 \
  --model "$MODEL_ID" --seed "$SEED" --output "$HOME/halo-results/$MODEL_ID/$SEED"
```

The stock ID selects the pinned E4B snapshot from [runtime setup](RUNTIME.md). For v6, `--model` downloads public inference files without credentials. Use `--revision` to pin the candidate commit. Preflight only checks cached files. Stage the candidate with `hf download` before offline use. The scorer starts its own local [stock and customer servers](../agents/serve.sh) and [recurrent server](../looped/vllm_serve.sh). It does not require a separate endpoint. Only the frozen τ² customer uses 12B IT.

### Check the runtime of one trial

The operational target is under 7,200 seconds per submitted model and seed, including tool execution and grading. Time a fresh output directory. Check `scored_episodes` for 214 and `complete` for true in `summary.json`. For a fresh `--seed` trial, `trial-timing.json` reports controller wall time, the two vLLM startup intervals and `seconds_excluding_vllm_startup`. Timing starts at entry into the controller and ends after it writes the summary. This includes model resolution, hash checks, generation, grading, evidence checks and shutdown. The base run is a separate invocation. Do not combine the two runtimes or infer timing from a preflight or a resumed trial. The training tail cutoff never applies to evaluation.

## Run the comparison

```bash
"$PY" -m "$EVAL" --checkpoint "$V6_CHECKPOINT" --output "$OUT" \
  --gpus 0 1 2 3 --seeds 42 43 44
```

Leave localhost ports 18760–18763 free. The last GPU serves the frozen τ² customer. The other three serve `base`, `p1` and `p2` concurrently. Each model runs all three benchmarks concurrently. The next seed starts after the preceding seed finishes. With fewer GPUs the runner schedules model settings in batches. Use at least two GPUs. Keep the runtime and hardware fixed across comparisons. Matching seeds controls sampling, but GPU execution can still vary.

For an individual check, select a local model, depth and seed. Each command below scores 214 episodes.

```bash
"$PY" -m "$EVAL" --single --checkpoint "$V6_CHECKPOINT" \
  --depths 2 --seeds 42 --output "$OUT-p2"
"$PY" -m "$EVAL" --single --checkpoint private_record/models/gemma-4-E4B-it \
  --depths 1 --seeds 42 --output "$OUT-stock"
```

## Scoring and output length

AgentHop defaults to `--research-section-mode label` for every model in a comparison. This [modified lookup](../docs/AGENTHOP.md#section-lookup) also accepts a complete entry like `(A) Introduction` when the original lookup fails and the alias and title match exactly. Use `--research-section-mode strict` for the original lookup. Give each mode its own output directory and report `research_section_mode` from `summary.json` alongside the score.

AppWorld training and evaluation share the [corrected ReAct example](../agents/app_react.py) by default. The runner verifies the pinned prompt and applies the corrections in memory. The example selects the matching account, saves the login token, uses the installed Spotify API schema and reads pages until the API returns an empty list. The Python kernel preloads the standard date parser for `datetime.datetime.strptime`. The one-block execution rule, action budget and AppWorld tests stay the same.

The default evaluation setting is `--appworld-mode fixed`. Use `--appworld-mode original` in a separate output directory to reproduce the earlier demonstration and date handling. Keep the mode identical across models. Record `appworld_mode` and `appworld_prompt_sha256` from `summary.json` with the results. Training receipts record the mode and template hash under `evidence.appworld_mode` and `evidence.prompt_sha256`.

The assistant uses BF16, a 131,072-token context, thinking enabled, temperature 1.0, top-p 0.95, top-k 64 and at most 32,768 generated tokens per call, including reasoning.

| Benchmark | Tasks per seed | Protocol |
|---|---:|---|
| [τ²](../agents/support.py) | 55 | Support prompt v6. The assistant uses the trial seed. The frozen Gemma 4 12B IT customer decodes greedily with seed 42 and an 8,192-token limit per call. |
| [AgentHop](../agents/research.py) | 101 | The assistant uses the trial seed. The harness allows 20 turns, 30 tool points and 200,000 cumulative tokens. |
| [AppWorld](../agents/run_app_react.py) | 58 | Python ReAct allows 50 turns and 80,000 assistant output tokens per episode. Each turn uses the first 32 bits of SHA-256 of `seed/task_id/step`, read big-endian. The separate train smoke test uses seed 42 and contributes no score. |

Read `summary.json` after a successful exit. The `agent_mean_pct` field weights AppWorld, τ² and AgentHop equally and reports percentages. Each `per_seed.<model>.<seed>` entry gives `correct`, `tasks`, `pass_at_1`, total and mean assistant completion tokens for each benchmark. Length sums all assistant calls per episode, including failures. It excludes prompts, tool responses and customer tokens.

- `aggregate` gives counts across seeds and the mean pass@1 for each benchmark. Every attempt counts. With three seeds, denominators per model are 165, 303 and 174.
- For τ², `macro_success_at_1` weights airline, retail and telecom equally. `micro_success_at_1` pools the 10, 23 and 22 tasks and equals task-level pass@1. Report the weighting alongside the score.

Training and evaluation share [support prompt v6](../mixed_rl/support_prompt.py). Airline agents with access to `book_reservation` see a payment format reminder for explicitly confirmed new bookings. The customer prompt, payment validation and scoring are unchanged. Existing v5 trials retain their original prompt identity. Use a fresh output directory for v6.

## Resume an interrupted run

Repeat the same command. The runner checks `plan.json` against the checkpoint hashes, task IDs, settings and implementation hashes. It validates completed scores against native records and saves `progress.json` as model trials finish. For incompatible plans or ambiguous pending requests, retain the original evidence and choose a fresh output directory. Worker logs live under `<model>/trial-<seed>/seed-<seed>/<benchmark>/`. Keep raw logs, trajectories and decrypted AppWorld data private.
