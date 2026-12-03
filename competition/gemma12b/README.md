# Gemma 4 12B IT baseline and SFT pilot

Run from the root of the Halo checkout. The pinned base is `google/gemma-4-12B-it` at `43c9d014b231474fa7212dbb48a762566c2b255d`. The checkpoint, prepared data, original planning notes, and experiment outputs live under the Git-ignored `private_record/` directory. The commands use the persistent NHN filesystem. A new machine needs access to that directory and a compatible Python and GPU runtime.

The [experiment journal](docs/EXPERIMENTS.md) records protocol changes, run status, and measured results in English.

## Compare before and after SFT

On the NHN four-B200 server, use the launcher below from the checkout root. It uses the shared `private_record/.venv-b200` Python installation, local weights, and a single-node PyTorch distributed launch. Evaluation uses one B200. Each run saves answers after every item and resumes with the same arguments and weights. Use the same GPU type and runtime for both measurements.

```bash
RUN=competition/gemma12b/b200.sh

# A. Base model, 206 generated answers and 16 held-out demonstrations.
bash "$RUN" eval --name base

# B. Full-parameter SFT across four B200s, then evaluate the saved checkpoint.
bash "$RUN" sft
bash "$RUN" eval --name sft --model private_record/phase1/checkpoints/checkpoint-16

RUNS=private_record/phase1/runs
bash "$RUN" compare "$RUNS/base-extended.json" "$RUNS/sft-extended.json" --output "$RUNS/base-vs-sft-extended.json"
```

The GPU environment is separate from the data-preparation environment. When the same workspace is mounted on another compatible x86-64 server with Python 3.12 and an NVIDIA CUDA 13 driver, the launcher uses the saved installation. To recreate it, run `bash competition/gemma12b/setup_gpu.sh` with internet access. The installer uses the checkout's lockfile and CUDA library overrides. Predictions, logs and checkpoints stay under `private_record/`. For a short GPU check, `bash "$RUN" eval --name check --panel smoke` exercises text and screenshot generation with an eight-token limit and scores the held-out demonstrations.

Inside a separately installed Halo trainer runtime, the equivalent training entry point is `torchrun --standalone --nproc-per-node=4 scripts/training/sft.py competition/gemma12b/sft.yaml`. With 128 training rows, per-device batch size 1, four ranks, and two accumulation steps, one epoch has 16 optimizer updates. The recipe uses full-parameter BF16 FSDP2, learning rate 1e-5, cosine decay, one warm-up step, gradient checkpointing, and an 8,192-token cap. Logging is local. Confirm the final step in the trainer log if changing the recipe.

## What the pilot measures

| Dataset | Extended (default) | Quick | Max new tokens | Scoring |
| --- | ---: | ---: | ---: | --- |
| AIME 2026 | 30 | 4 | 32,768 | Final integer, exact match |
| MMLU-Pro test | 112 | 14 | 32,768 | One fixed validation example per subject, exact final letter |
| ScreenSpot-v2 mobile | 64 | 8 | 1,024 | Equal text/icon counts, unique screenshots, predicted point inside the target box |

The default covers all 206 prepared questions. Use `--panel quick` for the fixed 26-question subset. Both panels use the pinned base processor with `enable_thinking=True`, `do_sample=True`, `temperature=1.0`, `top_p=0.95`, and `top_k=64`. The evaluator derives each item’s seed from seed 42 and its ID, so resuming a run preserves its sampling stream.

Each request uses its full processed input, including screenshot tokens, with the full output allowance on top. Reasoning and the final answer share that allowance. An input that would exceed the checkpoint's native context window with this allowance raises an error. Each run saves prompt length, generated length, and whether the model exhausted its output budget before a stop token.

The scorer reads a separate reference file. An absent or malformed final answer scores zero. The paired report gives correct counts, gains, losses, percentage-point changes, and output-limit hits for each benchmark. The fixed local subsets and prompts support comparisons between our own checkpoints.

Both runs also measure token-weighted assistant negative log-likelihood on four held-out demonstrations per domain. Lower values mean the model assigns more probability to the recorded next step. Evaluating end-to-end agent task success requires the SWE-bench, τ², AgentHop and AppWorld environments. Those harnesses, LiveCodeBench, and the blind final panel belong to the larger evaluation plan.

## What the pilot trains on

| Domain | Train | Held out | Target |
| --- | ---: | ---: | --- |
| Software engineering | 32 | 4 | First complete assistant action from a resolved SWE-smith or SWE-Gym trajectory |
| Customer support | 32 | 4 | One correct AReaL-τ² assistant turn with prior dialogue as context; airline, retail and telecom |
| Research | 26 | 4 | Reference answer from a correct SimpleDeepSearcher trajectory, given its retrieved summaries |
| App | 38 | 4 | User-facing ToolACE answer following a tool result, or a human AndroidControl action given the actual screen, goal and earlier actions |

Each example contains a single supervised assistant turn. Earlier agent messages and tool observations stay in the prompt. Android examples use official train episode IDs and omit step instructions. The training subset contains 16 Android screenshots. The mixed dataset embeds image bytes so paths remain valid inside a container. The pilot uses short supervision targets; the 4,000-row, 64K, full-trajectory experiment in the notes is a separate run.

## Rebuild or validate inputs

The prepared checkout already contains the assets. The preparation environment uses Python 3.12, the Halo versions of Transformers (5.24.1) and Datasets (5.0.1), and `tfrecord==1.14.6` for AndroidControl. In a fresh Halo environment install the latter for data preparation. The optional Hub credential comes from `HF_TOKEN` or the checkout's local `.env`. The fetch step needs internet access.

```bash
export PYTHONPATH="$PWD"
PY=private_record/.venv/bin/python
RECIPE=competition/gemma12b
HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 "$PY" "$RECIPE/fetch.py" --verify
"$PY" "$RECIPE/panel.py"
"$PY" "$RECIPE/prepare_sft.py"
"$PY" "$RECIPE/check_data.py"
```

`sources.json` records upstream revisions, selected files and digests. The local SWE-bench Verified pool supports problem-statement overlap checks. The AgentHop corpus and graph are staged for the later harness. `phase1/sft-provenance.jsonl` records source IDs, selection evidence, group and screenshot hashes, split and processed lengths. Split checks cover the pilot's parent keys, exact image bytes, and normalized evaluation stems; paraphrases and upstream pretraining overlap remain possible. The scorer stores raw generations and run metadata under `phase1/runs/`. Copy that directory with the checkpoint when moving to a different filesystem.
