# Inkling Gemma for tool use

The current experiments start from `google/gemma-4-E4B-it`. The directory name `gemma12b` comes from the earlier 12B pilot. The E4B runs use a frozen 12B model to simulate customers and a frozen 31B teacher for training.

| Goal | Guide |
| --- | --- |
| Prepare data and run Inkling v6.0 through update 43 | [Reproduction guide](reproduce/README.md) |
| Verify v3.0 task sources, E4B screening and depth assignments | [Data and difficulty](reproduce/DATA.md) |
| Compare stock E4B and both tuned depths on 214 Dev v3.0 tasks | [Evaluation](reproduce/EVALUATION.md) |
| Compare the two visits to the recurrent layers | [E4B architecture](looped/README.md#gemma-4-e4b-it) |
| Run the v6 recipe in a prepared environment | [One host](reproduce/README.md#one-host-with-four-b200-gpus) or [two hosts](reproduce/README.md#original-placement-with-two-four-gpu-hosts) |

## Earlier Gemma 4 12B IT baseline and SFT pilot

Run from the root of the Halo checkout. The pinned base is `google/gemma-4-12B-it` at `43c9d014b231474fa7212dbb48a762566c2b255d`. The checkpoint, prepared data, original planning notes, and experiment outputs live under the Git-ignored `private_record/` directory. The commands use the persistent NHN filesystem. A new machine needs access to that directory and a compatible Python and GPU runtime.

The experiment journal records the selected results for all 414 pre-SFT development tasks and the settings to reuse after training. [Baseline scorecard](docs/EXPERIMENTS.md#selected-pre-sft-development-baseline) · [Protocol changes and their measured effects](docs/EXPERIMENTS.md#how-the-baseline-changed)

## Compare before and after SFT

On the NHN four-B200 server, use the launcher below from the checkout root. It uses the shared `private_record/.venv-b200` Python installation, local weights, and a single-node PyTorch distributed launch. The extended evaluation uses local vLLM with four independent BF16 Gemma replicas, continuous batching (up to 32 active sequences per GPU), prefix caching and native Gemma reasoning and tool parsers. The three standalone datasets and four environment benchmarks submit requests concurrently. For the base run, the candidate and greedy τ² user share the original weights. For a tuned candidate, GPUs 0–2 serve the candidate and GPU 3 serves the frozen original τ² user. Each evaluator saves completed items for resumption with the same weights and protocol. Use the same GPU type and runtime for both measurements.

```bash
RUN=competition/gemma12b/b200.sh

# A. Base model, 206 standalone questions and 208 environment-scored tasks.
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
| MMLU-Pro test | 112 | 14 | 32,768 | Five official worked validation examples per subject in dataset order, upstream-style final-letter extraction |
| ScreenSpot-v2 mobile | 64 | 8 | 32,768 | Equal text/icon counts, unique screenshots, predicted point inside the target box |

The standalone part of the extended suite covers all 206 prepared questions. Use `--panel quick` for the fixed 26-question subset. Both panels use the pinned base processor with `enable_thinking=True`, `do_sample=True`, `temperature=1.0`, `top_p=0.95`, and `top_k=64`. The evaluator derives each item's seed from seed 42 and its ID, so resuming a run preserves its sampling stream.

Each request uses its full processed input, including screenshot tokens, with the full output allowance on top. Reasoning and the final answer share that allowance. An input that would exceed the checkpoint's native context window with this allowance raises an error. Each run saves prompt length, generated length, and whether the model exhausted its output budget before a stop token.

The scorer reads a separate reference file. An absent or malformed final answer scores zero. The paired report gives correct counts, gains, losses, percentage-point changes, and output-limit hits for each benchmark. The fixed local subsets and prompts support comparisons between our own checkpoints.

### Agent tasks in the default extended run

| Benchmark | Development | Reserved final | Task metric | Episode limit |
| --- | ---: | ---: | --- | --- |
| [SWE-bench Verified](docs/SWE.md) | 48 test issues | 48 other test issues | Fraction of final Git patches resolving the issue under the official tests | One OpenHands episode, up to 50 iterations and four hours per issue |
| [τ²-bench text](agents/SUPPORT.md) | 48 test tasks | 48 other test tasks | Unweighted mean of airline, retail and telecom success rates | One trial, up to 200 orchestration steps or 10 errors |
| [AgentHop](docs/AGENTHOP.md) | 64 questions | 64 other questions | Correct submitted answers / all questions, plus submission rate and generated tokens | 20 turns, 30 tool points, 200,000 cumulative input + output tokens |
| [AppWorld](docs/APPWORLD.md) | 48 dev tasks | 168 test_normal tasks | Task Goal Completion from official environment tests | Extended runner uses 100 JSON calls. Selected baseline uses the separate Python ReAct launcher with up to 50 steps. |

Each candidate gets one trial, the native 262,144-token input-plus-output window per call, up to 32,768 new tokens including reasoning, and Gemma thinking with temperature 1.0, top-p 0.95 and top-k 64. The seed is 42 or is derived from 42 for a task/turn as documented by its adapter. The τ² user always uses the original base-model weights and greedy decoding.

For the selected AppWorld result, use `bash "$RUN" app-react --name base-appworld-react50 --stage full`. To evaluate the SFT checkpoint, give that run its own name and pass `--model private_record/phase1/checkpoints/checkpoint-16`. Read `scores.json` in the corresponding ReAct run directory. [AppWorld protocol and recorded results](docs/APPWORLD.md#running-the-paired-python-react-evaluation)

From an existing prepared pilot checkout, install the domain environments with `bash competition/gemma12b/agents/setup_agents.sh`. To rebuild the ID reservations alone, run `bash "$RUN" prepare-agents`. The manifests live in `private_record/phase1/agent-panels/{compare,blind_final}.json`. Only the development panel runs in the default command. The separate 64-item training-domain quick-development panel and 48 LiveCodeBench problems in the original proposal are pending.

During an extended run, `bash "$RUN" progress --name base` reports completed items per dataset and the number of officially graded SWE issues. Dataset totals include the fixed development items only.

The runner saves per-task evidence under `private_record/phase1/runs/<name>-extended.agents/`. The paired report requires all four official domain scores. On NHN the prepared QEMU guest supplies independent Docker workspaces during OpenHands inference, then the launcher releases the GPU servers before official CPU grading. The status file records missing grades. Use a fresh name for each comparison. To run SWE alone on four B200s:

```bash
bash "$RUN" swe-openhands --name base-openhands50 --swe-workers 16
bash "$RUN" swe-openhands --name sft-openhands50 --model private_record/phase1/checkpoints/checkpoint-16
```

For selected environments use `bash "$RUN" agent-eval --name base --domains support research app`. For the three standalone benchmarks only, use `eval --generation-only` with a distinct run name. Use `--include-nll` to add the legacy diagnostic on 16 held-out assistant turns; the smoke panel includes it for setup checks. That diagnostic measures the likelihood of a recorded answer. The four task metrics above measure outcomes from the candidate's own answers and actions.

## What the pilot trains on

| Domain | Train | Held out | Target |
| --- | ---: | ---: | --- |
| Software engineering | 32 | 4 | First complete assistant action from a resolved SWE-smith or SWE-Gym trajectory |
| Customer support | 32 | 4 | One correct AReaL-τ² assistant turn with prior dialogue as context; airline, retail and telecom |
| Research | 26 | 4 | Reference answer from a correct SimpleDeepSearcher trajectory, given its retrieved summaries |
| App | 38 | 4 | User-facing ToolACE answer following a tool result, or a human AndroidControl action given the actual screen, goal and earlier actions |

Each pilot example contains a single supervised assistant turn. Earlier agent messages and tool observations stay in the prompt. Android examples use official train episode IDs and omit step instructions. The training subset contains 16 Android screenshots. The mixed dataset embeds image bytes so paths remain valid inside a container.

## Selected thinking-enabled SFT data

The current local Halo DatasetDict is `private_record/phase1/sft-native-app6k` with 18,590 training rows, including 6,000 app and GUI decisions. Each train row is a single model decision with the exact native thinking-enabled generation prefix, one nonempty source rationale and the public action or answer. Earlier turns and tool results are context. The assistant's closing token is a target. Following a tool result, Gemma's serving template supplies the thought opener and its tokens stay in the prompt. Each training row records the rendered context length and selected assistant index. The neighboring `provenance.jsonl` maps rows back to source trajectories. Historical benchmark runs and the original 16-row holdout are available for comparisons.

The dataset is intended for the Gemma trajectory SFT entrypoint with `conversation_field: messages`, `tools_field: tools` and `images_field: images`. Use a shuffled sampler for this variable-size dataset. The sequential four-rank schedule below belongs to the archived 6,400-row run. The data preparation commands use the pinned source snapshots and the local evaluation environments. After the source parts are generated, run `bash competition/gemma12b/b200.sh prepare-native-sft PART` for each of `parent`, `software`, `app` and `gui`, followed by `combine --app-6k` and `verify --app-6k`. Omitting the flag reproduces the original 21,792-row selection in `sft-native-served`. The full check reloads every training row and compares the stock serving input and actual loss boundary. The [experiment journal](docs/EXPERIMENTS.md#december-4--app-and-gui-mix-at-6000-decisions) gives the domain counts, source limits and split checks.

## Parent thought-only selection

The filtered parent DatasetDict lives at `private_record/phase1/sft-thought-only`. Its train split contains 3,131 conversations and 16,798 selected assistant turns with nonempty native reasoning. Customer support contributes 1,531 conversations, research 960 and app use 640. The software domain has zero qualifying conversations. The 16 original holdout rows remain in the test split. To reproduce the filter from the archived 6,400-row dataset, run `bash competition/gemma12b/b200.sh prepare-thought-sft`. The output includes per-row provenance and source counts.

## Archived three-epoch common SFT run

The next experiment uses the final SFT checkpoint if its paired development results support proceeding. The SWE specialist runbook records the 8×8 sampling plan, binary reward, failure-first test order and CPU grading budget. [SWE specialist RL](docs/SWE-RL.md)

The main run starts from the original Gemma 4 12B IT weights and uses **600 optimizer updates of 32 sequences**. Each of the three epochs covers all 6,400 selected sequences once. The data mix contains 1,600 software, 1,600 customer support, 1,280 research and 1,920 app sequences. The local manifest under `private_record/phase1/sft-6400/` records source IDs, group membership, hashes and measured lengths. [Training protocol](docs/EXPERIMENTS.md#three-epoch-sft-on-four-b200s)

| Setting | Main recipe |
| --- | --- |
| Batch and memory | Four B200s, one sequence per GPU, eight gradient accumulation microsteps. BF16 full-parameter Halo FSDP2 with SDPA, forward resharding and gradient checkpointing. Group similar rendered lengths across the four ranks within each 32-sequence update. Reshuffle all rows with seed 42 plus the epoch index. |
| Optimizer | AdamW, peak LR `1e-5`, 20 linear warmup updates, a plateau through update 540 and a 60-update linear cooldown reaching zero after update 600. Weight decay 0.01 and gradient norm clipping at 1.0. |
| Supervision | Render with the pinned Gemma processor and native thinking and tool syntax. Supervise supplied assistant reasoning, tool calls and answers. Keep user messages, tool observations and images as context. For a prefix target or a window with repeated history, select only the new assistant target turns. Export the original processor with the checkpoint for paired evaluation. |
| Length | Cap each supervised assistant call at 32,768 tokens, including its reasoning and answer or action. The serving window is 262,144 tokens for input and output together. The SFT configuration sets this as an admission ceiling and uses dynamic batch lengths. Measure the memory limit for training on the actual hardware. |
| Checkpoint | Save the model at updates 200, 400, 540 and 600 under `private_record/phase1/checkpoints-6400-3ep/`. Updates 540 and 600 include all four optimizer shards and RNG files. Evaluate only update 600. |

AppWorld task `4fab96f_1` passed after 30 model calls. Its longest completion used 32,768 tokens and its completions totaled 84,929 tokens. Preserve multi-turn examples of this kind when preparing SFT data. AgentHop applies an additional episode-wide input/output budget. [AppWorld evaluation](docs/APPWORLD.md) · [AgentHop budget](docs/AGENTHOP.md)

The assembler writes a `train`/`test` DatasetDict to `private_record/phase1/sft-6400` with `messages`, tool schemas in `tools` and embedded images in `images` as applicable. Measure `rendered_length` using the training renderer and vision processor, including image expansion. A missing or null `supervised_assistant_turns` selects every assistant response. For a single AReaL target or a window with repeated history, supply a list of zero-based assistant indices. For example, `[2]` trains the third assistant response and keeps the two earlier ones as context.

When a target contains both visible commentary and a structured call, use its prefix ending at that assistant message. The renderer can then place both outputs before the tool observation. During preparation the recipe verifies each selected response against the 32,768-token limit, including its generated stop token. With the local processor installed, run `python -m unittest competition.gemma12b.test_sft_thinking` in the B200 environment to check native labels and cap boundaries on CPU.

The training history retains recorded reasoning from older turns. For AReaL prefix targets also compare the history with the served prompt, since Gemma's whole-conversation renderer can change earlier tool-turn boundaries when later replies are present.

The data builders freeze the source selections and record evaluation and RL exclusions. A four-GPU preflight completed a backward pass and optimizer step on sequences up to 34,013 tokens. The 128-row pilot remains available via `b200.sh sft`.

From the prepared checkout, run `bash competition/gemma12b/run_main_sft.sh` to assemble the selected shards, train and evaluate checkpoint 600. The launcher writes the current phase to `private_record/phase1/jobs/sft-6400-3ep/stage`. A relaunch resumes optimizer state at update 540, or begins evaluation when all four saves are complete. For training alone use `bash competition/gemma12b/b200.sh sft-main`. [Training configuration](sft-main.yaml) · [Training renderer](sft_thinking.py)

Run `bash competition/gemma12b/b200.sh selected-eval --preflight` to verify the seven baseline scores and reserved development IDs on CPU. Once checkpoint 600 has finished, the workflow invokes `bash competition/gemma12b/b200.sh selected-eval`. The evaluator records stage times and exit codes in `private_record/phase1/runs/sft-6400-3ep-step600.selected/stages.json` and writes the paired results to `seven-scores.json` in that directory.

To rebuild the four source shards from the prepared competition assets, run the following from the checkout root. The app and research selectors fetch their pinned public sources. The app selector uses the data-preparation environment with Android TFRecord support.

```bash
export PYTHONPATH="$PWD"
PY=private_record/.venv-b200/bin/python
"$PY" -m competition.gemma12b.sft_software_support_rows software
"$PY" -m competition.gemma12b.sft_software_support_rows support
"$PY" competition/gemma12b/sft_research_rows.py
private_record/.venv/bin/python competition/gemma12b/sft_app_rows.py
"$PY" -m competition.gemma12b.sft_software_support_6400 software
"$PY" -m competition.gemma12b.sft_software_support_6400 support
"$PY" competition/gemma12b/sft_research_extend.py
private_record/.venv/bin/python competition/gemma12b/sft_app_extend.py
"$PY" -m competition.gemma12b.assemble_sft --expanded
```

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

The [four-domain RL data and reward guide](docs/MIXED-RL.md) documents the joint sampler, native task grading, source-level exclusions and difficulty annotations.
