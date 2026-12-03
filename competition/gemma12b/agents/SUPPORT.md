# Customer support evaluation

The comparison uses 48 official τ² text test tasks across airline (10), retail (19), and telecom (19). A second, disjoint set of 48 test tasks with the same counts is reserved for final evaluation. Both draw from Sierra's public task split at commit `0ed2fd8d830a20657d89ae9c2efcc94838aa7129`. The upstream test pools contain 20, 40, and 40 tasks respectively. [Official data and scoring code](https://github.com/sierra-research/tau2-bench/tree/0ed2fd8d830a20657d89ae9c2efcc94838aa7129)

Run from the Halo checkout after preparing the pilot SFT provenance. The setup script installs the pinned harness and evaluator dependencies into a separate environment under `private_record/phase1/agent-envs/`. It also downloads the revision-pinned public AReaL RL task list and runs the reservation check.

```bash
bash competition/gemma12b/agents/setup_support.sh
```

The candidate and user simulator each require a local OpenAI-compatible chat endpoint with native Gemma thinking and tool calls. The base run used the native 262,144-token context for both participants. The runner verifies the served models and records their context windows. Serve the frozen original Gemma 4 12B IT (revision `43c9d014b231474fa7212dbb48a762566c2b255d`) for the user in both evaluations. On the base run both participants used `gemma-base` at `http://127.0.0.1:18760/v1`. On a fine-tuned run the user continues to use the frozen base endpoint. The local simulator choice affects absolute scores. The upstream release defaults to GPT-4.1 for the user. Select a new run directory whenever changing participants, runtime, or decoding.

```bash
export HALO_TAU2_USER_MODEL=gemma-base
export HALO_TAU2_USER_BASE_URL=http://127.0.0.1:18760/v1
# The suite launcher sets HALO_EVAL_CHECKPOINT_SHA256 to the evaluated weights digest.
private_record/phase1/agent-envs/tau2-venv/bin/python competition/gemma12b/agents/support.py run \
  --model gemma-base --workers 16 --base-url http://127.0.0.1:18760/v1 --output private_record/phase1/agent-runs/base/support
```

Sierra's `run_task` constructs a new environment and uses its regular tool-calling agent, user simulator, and official evaluator. Sixteen separate environments can proceed concurrently. One full trial per task uses seed 42, up to 200 orchestration steps and 10 errors. Each agent generation permits 32,768 output tokens with thinking, temperature 1.0, top-p 0.95, and top-k 64. The frozen user uses thinking, temperature 0, and the same output allowance. The context window applies to each participant's rendered history for a request. Long-context endpoint failure interrupts the run and preserves its completed trajectories.

Airline and retail reward correct database state and required information communicated to the user. Telecom rewards environment assertions and, on designated tasks, required actions. The completed report contains one binary reward per task, the mean in each domain, and the equal-weight mean of the three domain success rates. Trials and their native reward breakdowns are saved as each finishes. Model-server and evaluator exceptions interrupt the run. The aggregate requires all 48 task IDs.

## Training exclusions

The preparation step checks selected AReaL SFT and held-out records against the confirmed official test cases, using available source metadata. Airline and retail checks include exact normalized requests and 5-word shingle similarity of at least 0.8 on requests of ten words or more. Telecom checks the original task ID up to the persona suffix. The two evaluation partitions keep linked operational scenarios together, including equivalent action sequences, identical state-changing operations, and telecom initialization fault combinations. These checks use the hidden operational data only while preparing the partition.

The pinned AReaL RL source contains 1,982 tasks. Preparation checks each candidate against **both** reservations using normalized task text and operational fingerprints. Telecom tickets can share a generic description across different faults, so the filter matches initialization function combinations independent of customer-specific arguments. Use the explicit eligible ID list from `private_record/phase1/tau2-rl-reservation.json` when constructing RL data. Additional SFT, RL, and mining sources require their own overlap check. Paraphrases and unobserved upstream training data remain uncertain. [Pinned AReaL release](https://huggingface.co/datasets/inclusionAI/AReaL-tau2-data/tree/86971dc03da6e7c1a7933295e05b84aab8215386)
