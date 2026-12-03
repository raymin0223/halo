# AppWorld task evaluation

The comparison uses 48 official dev tasks. The public dev split contains 57 tasks in 19 scenarios with three instantiations each. Select the first 16 scenarios by SHA-256 of `42/<scenario_id>` and keep every instantiation. The blind reservation uses all 168 official test_normal tasks in 56 other scenarios. The official scenario ID is the part of the task ID before the underscore. [AppWorld task loader](https://github.com/StonyBrookNLP/appworld/blob/66ad8099e12188ece0d3fe45e661dbc01880813b/src/appworld/task.py)

A single episode starts with the task instruction and a fresh copy of its simulated databases. Gemma sends one documented AppWorld API call per turn as JSON, receives the official environment observation, and can call `supervisor.complete_task` to finish. The harness passes only the instruction, tool observations, and prior public actions to the model. After the episode, the official task grader checks the resulting state and requested answer. Each task scores one when all its requirements pass. `metrics.tgc` is the fraction of tasks that pass. Multiply by 100 to express it as a percentage. [AppWorld evaluator](https://github.com/StonyBrookNLP/appworld/blob/66ad8099e12188ece0d3fe45e661dbc01880813b/src/appworld/evaluator.py)

Both checkpoints get one trial per task, up to 100 model calls and one application action per call. Each call allows 32,768 new tokens at temperature 1.0, top-p 0.95, and top-k 64, with native thinking enabled. The base endpoint reported a 262,144-token context window. The runner records the served context in the run protocol. The episode retains the public conversation history. Reaching the turn or context budget ends the episode and grades its current state. Transport failures interrupt the run for retry. The official GPT-4o ReAct configuration also allowed 100 model calls and used its own agent prompt, temperature zero, and a 400-token response budget. [Upstream ReAct configuration](https://github.com/StonyBrookNLP/appworld/blob/66ad8099e12188ece0d3fe45e661dbc01880813b/experiments/configs/react_gpt4o_test_normal.jsonnet)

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
