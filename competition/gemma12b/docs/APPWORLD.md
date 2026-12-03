# AppWorld task evaluation

The comparison uses 48 official dev tasks. The public dev split contains 57 tasks in 19 scenarios with three instantiations each. Select the first 16 scenarios by SHA-256 of `42/<scenario_id>` and keep every instantiation. The blind reservation uses all 168 official test_normal tasks in 56 other scenarios. The official scenario ID is the part of the task ID before the underscore. [AppWorld task loader](https://github.com/StonyBrookNLP/appworld/blob/66ad8099e12188ece0d3fe45e661dbc01880813b/src/appworld/task.py)

In the original JSON baseline, an episode starts with the task instruction and a fresh copy of its simulated databases. Gemma sends one documented AppWorld API call per turn as JSON, receives the official environment observation, and can call `supervisor.complete_task` to finish. The harness passes only the instruction, tool observations, and prior public actions to the model. After the episode, the official task grader checks the resulting state and requested answer. Each task scores one when all its requirements pass. `metrics.tgc` is the fraction of tasks that pass. Multiply by 100 to express it as a percentage. [AppWorld evaluator](https://github.com/StonyBrookNLP/appworld/blob/66ad8099e12188ece0d3fe45e661dbc01880813b/src/appworld/evaluator.py)

The JSON protocol allows each checkpoint one trial per task, up to 100 model calls and one application action per call. Each call allows 32,768 new tokens at temperature 1.0, top-p 0.95, and top-k 64, with native thinking enabled. The base endpoint reported a 262,144-token context window. The runner records the served context in the run protocol. The episode retains the public conversation history. Reaching the turn or context budget ends the episode and grades its current state. Transport failures interrupt the run for retry. The official GPT-4o ReAct configuration also allowed 100 model calls and used its own agent prompt, temperature zero, and a 400-token response budget. [Upstream ReAct configuration](https://github.com/StonyBrookNLP/appworld/blob/66ad8099e12188ece0d3fe45e661dbc01880813b/experiments/configs/react_gpt4o_test_normal.jsonnet)

The RL plan uses the independent AgentWorldModel-1K synthetic environments. We compared all 10,000 task instructions from its 1,000 scenarios at revision `dde80a0283fe781bdc51656bce57063dc5650213` against the 216 reserved AppWorld instructions. There were zero normalized exact matches and zero pairs with word-trigram Jaccard similarity at least 0.8. Distinct wording can describe a similar task. The audit report is saved at `private_record/phase1/appworld-overlap.json`. Repeat the audit when the final RL data or its provenance changes. [AgentWorldModel-1K dataset](https://huggingface.co/datasets/Snowflake/AgentWorldModel-1K)

## Setup and execution

Run from the repository root. The setup installs AppWorld 0.1.3.post1, checks the official 0.1.0 data bundle and RL candidate file by SHA-256, and exercises a real dev environment and its evaluator. The encrypted distribution, extracted data, and per-episode evidence stay under `private_record/`. [Official distribution](https://github.com/StonyBrookNLP/appworld/tree/66ad8099e12188ece0d3fe45e661dbc01880813b)

```bash
bash competition/gemma12b/agents/setup_appworld.sh
private_record/.venv-appworld/bin/python competition/gemma12b/agents/app.py run \
    --model "$MODEL_ALIAS" --workers 16 --base-url http://127.0.0.1:18760/v1 \
    --output private_record/phase1/runs/appworld-base
```

The orchestration supplies `HALO_EVAL_CHECKPOINT_SHA256`. Each of the 16 worker processes runs one official environment at a time. Every task has a separate directory for its simulated world. The runner saves completed trials atomically and checks the protocol before resuming. `scores.json` is written when the full selected panel has completed. Select `--split blind_final` only after checkpoint selection has finished.

On 2026-12-03, the base checkpoint ran three diagnostic turns in one official dev environment. The model corrected a malformed first action and successfully queried two simulated documentation APIs. The evaluator ran both task tests on the final database state. The diagnostic used a 1,024-token response cap. Its evidence is saved at `private_record/phase1/b200-setup/appworld-three-turns.json`.

## Base checkpoint results

On December 3, 2026, the Gemma 4 12B IT base checkpoint passed every official requirement on **1 of 48 tasks (2.08% TGC)**. The model called `supervisor.complete_task` in 33 episodes. The other 15 reached the 100-turn cap and were graded in their final state. Across all tasks, 107 of 246 individual assertions passed. Eighteen tasks missed exactly one assertion.

The local JSON action interface received 3,272 model responses. Of these, 1,311 had empty visible text, including 1,297 that ended with a normal stop. The runner returned action-format feedback 1,433 times and the simulated APIs returned execution errors on 673 turns. There were 29 generation-length stops. The trace retains visible responses and token usage. It cannot establish why a given response had no visible text.

The per-task traces, per-task scores, checkpoint hash and generation settings are under `private_record/phase1/runs/base-5shot-b200-extended.agents/app/`. Each binary score matches the official test counts recorded for its task. [Development panel results](EXPERIMENTS.md#extended-base-checkpoint-results)

## Gemma 4 12B and the published ReAct comparison

Figure 1 of *Should SLMs be in the Driver's Seat?* reports 73% task goal completion for Gemma 4 12B on Test Normal. The 12B Test Challenge point is approximately 52%, read from the figure. The authors ran one trajectory per task on all 168 Test Normal and 417 Test Challenge tasks. Appendix C identifies AppWorld data v0.2.0 and evaluator commit `a072b7a`. The 12B model used UD-Q8_K_XL quantization, llama.cpp on one A100, greedy decoding at temperature zero, thinking disabled, and up to 16,384 output tokens per call. The authors left top-p and top-k unset. [Figure 1](https://sands.kaust.edu.sa/papers/slm-interp.slmagents26.pdf#page=1) · [Reproducibility appendix](https://sands.kaust.edu.sa/papers/slm-interp.slmagents26.pdf#page=12)

Their ReAct baseline used the upstream agent, up to 50 steps, with complete observation and conversation history. Its public prompt includes a worked Spotify example covering API discovery, login, pagination and task completion. It renders the simulated supervisor's identity and app descriptions. The agent submits fenced Python to a persistent interpreter, so one step can save variables, iterate over pages, combine results and call multiple app APIs. The paper assigns the auxiliary `slm()` interpretation tool and API shortlist to separate experimental variants. [Upstream prompt](https://github.com/StonyBrookNLP/appworld/blob/a072b7a86e7c1d5b1d7175659d750ebb9b79f10a/experiments/prompts/react_code_agent/instructions.txt) · [ReAct agent](https://github.com/StonyBrookNLP/appworld/blob/a072b7a86e7c1d5b1d7175659d750ebb9b79f10a/experiments/code/simplified/react_code_agent.py) · [Method and experimental conditions](https://sands.kaust.edu.sa/papers/slm-interp.slmagents26.pdf#page=12)

Our 48 development episodes used data v0.1.0 and one JSON API action per turn. Of 3,272 turns, 1,433 returned an action format or validation error (43.8%), and 29 generations reached the output limit. The median episode used 69.5 turns. The model declared completion in 33 episodes, and 32 of those failed at least one official requirement. These counts establish where the agent spent turns. The paired comparison below measures what changed when the same checkpoint ran those tasks with Python actions.

The paired development run used the upstream worked prompt and Python ReAct loop for one trajectory per original dev ID, capped each episode at 50 model calls, and scored the resulting world with the same data v0.1.0 evaluator. It retained native thinking, temperature 1.0, top-p 0.95, top-k 64, a 32,768-token output allowance and a 262,144-token context window. The prompt, action interface and step cap changed together. Test Normal remains reserved for final checkpoint evaluation.

On December 3, a CPU preflight on an official train task ran two documentation API calls in one Python action. The next action accessed both saved return values, and the official evaluator returned all task checks. This preflight used fixed Python actions. The live-model check below exercised the same path with Gemma's own code.

## Running the paired Python ReAct evaluation

Run from the checkout root. The pilot selects four distinct development scenarios by hashing task IDs before sampling. It scores each with the same 50-step budget as the full panel. The first stage exits after these four. The full stage in the same directory reuses the four recorded results and scores the remaining 44.

```bash
bash competition/gemma12b/b200.sh app-react --name base-appworld-react50 --stage pilot
bash competition/gemma12b/b200.sh app-react --name base-appworld-react50 --stage full
```

The launcher uses four independent B200 Gemma replicas with vLLM prefix caching. The pilot uses four concurrent worlds, and the full panel can use 16. Each world has a persistent Python process that can call the official public simulated APIs. The official AppWorld process owns the task databases and grades their final state. The Python process can use its preloaded libraries and Pendulum. It has no host filesystem or network access. The adapter validates public API arguments and caps a cell's output at 1 MiB. This execution layer can differ from the upstream IPython environment for unsupported imports, magics and large outputs.

Each model response is recorded under its exact request hash. A resume can replay these actions without drawing another sample. An interrupted request with an unknown outcome is flagged for investigation. Task scores, failed requirement names and visible action traces are in `private_record/phase1/runs/base-appworld-react50/tasks/`. The train smoke is stored separately. On the first run Gemma issued executable actions in both train steps, and the second model request included the first execution result.

### Four-scenario pilot on December 3

The four preselected dev episodes ran from 19:18:10 to 19:24:34 KST (6 min 24 s). The original JSON agent solved 0/4 of these tasks and passed 10/21 individual checks. Python ReAct solved 1/4 and passed 17/21 checks. All 56 ReAct replies contained executable code, including four actions that returned recoverable errors. No reply was empty or hit the output cap. The original runs used 138 replies, including 42 empty visible responses and 47 action-format errors. A separate process regraded the saved final databases with the official evaluator and matched all four scores and requirement-level results.

| Task | JSON → ReAct checks | ReAct steps | What the trace and grader established |
| --- | ---: | ---: | --- |
| `396c5a2_1`, Spotify queue | 5/6 → 6/6 | 11 | Both agents queued the correct song. ReAct also completed the action-only task with no answer. The earlier agent's added narrative failed the answer check. |
| `df61dc5_3`, like coworker payments | 2/7 → 6/7 | 19 | ReAct liked 40 of the 43 required transfers and no extras. It read only the first page of coworker contacts. The three missed transfers involved the sixth coworker. |
| `3ab5b8b_3`, download liked songs | 2/6 → 4/6 | 18 | ReAct downloaded seven songs from an album that was both liked and in the library. The task required individually liked songs in the album library. The exact-set and song-like checks failed. |
| `383cbac_2`, lunch reimbursement | 1/2 → 1/2 | 8 | ReAct paginated the feed but summed all 13 matching date/venue transactions. Three went to another recipient. Selecting the ten paid to the manager and adding the user's share recovers the target answer. |

These four scenarios cover Spotify and Venmo. They verify the model-action round trip and the official grading path on those tasks. The full stage reused these four saved episodes and ran the remaining 44. The pilot regrade is saved in `pilot-independent-grades.json` under the run directory.

## Full development results on December 3

The pre-SFT Gemma 4 12B IT checkpoint completed **28/48 tasks (58.33% TGC)** with Python ReAct, up from **1/48 (2.08%)** with JSON actions on the same tasks. ReAct gained 27 tasks and retained the original pass on `23cf851_1`. The JSON agent had zero exclusive passes, and both methods failed 20 tasks. The difference of **56.25 percentage points** measures the combined change in the worked prompt, action format and step budget on these 16 development scenarios.

| Measure across 48 tasks | JSON actions | Python ReAct |
| --- | ---: | ---: |
| Official task requirements passed | 107/246 | 200/246 |
| Model replies | 3,272 | 620 |
| Median replies per task | 69.5 | 11 |
| Replies with an executable action | 1,839 | 619 |
| Actions returning an execution error | 673 | 80 |
| Empty visible replies | 1,311 | 1 |
| Replies reaching the output cap | 29 | 1 |
| Episodes that called task completion | 33 | 48 |

One Python action can call several simulated APIs. All 48 ReAct episodes declared completion, and 28 satisfied every official requirement. Eleven of the 20 unsuccessful episodes missed a single requirement. Independent grading of each saved final world reproduced all 48 task scores and all 246 pass/fail decisions.

The pilot ran from 19:18:10 to 19:24:34 KST (6 min 24 s). The full-stage runner wrote its protocol at 20:30:10 and finished at 20:57:50 (27 min 40 s for the remaining 44). Together these stages occupied **about 34 min 4 s**. The elapsed interval from the first dev task to final grading was **99 min 40 s**, including 65 min 36 s between stages. The active estimate starts after model-server initialization for each stage. The median ReAct episode took 111.5 seconds. Concurrent episode times overlap.

The run directory is `private_record/phase1/runs/base-appworld-react50/`. It contains `scores.json`, `comparison.json` with all paired task IDs, `timing.json`, `full-independent-grades.json` and the final databases under `worlds/`. The comparison uses `private_record/phase1/runs/base-5shot-b200-32k-confirmation-extended.agents/app/` as the JSON baseline.
