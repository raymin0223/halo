# Prepare an Inkling v6 checkout

Run these commands from the repository root in a fresh checkout. [Setup](setup_runtime.py) creates separate Python environments under `private_record/`, downloads the pinned upstream files and verifies them. Run it before starting any training worker, model server or evaluation. Keep `private_record/` outside version control.

## Host and storage

Use x86-64 Linux with Python 3.12, Bash, Git, `flock`, `uv` (the development host used 0.9.18), an NVIDIA driver for CUDA 13 and a C/C++ build toolchain. The GPU recipe targets four B200 GPUs on the main node. AppWorld and the training tool workers need `libseccomp.so.2` and Landlock ABI 3 or newer inside the container. The host check probes the ABI. The AppWorld smoke test exercises the worker when the evaluation starts.

Allow outbound access during preparation to the package registries, GitHub, Hugging Face and the AppWorld data host. Arrange model access with the account running setup if the Hub requires it. Keep tokens out of the repository, command lines and logs.

| Plan | Upstream model files | Additional local model files |
| --- | ---: | --- |
| Evaluation only | 39.98 GB | Supply the trained candidate separately |
| Training and evaluation | 102.56 GB | 16.64 GB for the initial v6 model, then checkpoints and optimizer state |

These decimal sizes exclude virtual environments, tool data, download caches, logs, temporary copies and the restored dataset. Leave space for those on the checkout and temporary filesystems. If two nodes share the checkout, mount it at the same absolute path with compatible Python and driver installations. Run setup once and check each host.

## Prepare a training host

Set `DATA_PACKAGE` to the directory containing the release package's `manifest.json`. The dry run prints the commands for an empty checkout without installing packages, contacting upstream services or using GPUs.

```bash
python3.12 competition/gemma12b/reproduce/setup_runtime.py prepare --dry-run
python3.12 competition/gemma12b/reproduce/setup_runtime.py prepare
private_record/.venv-appworld/bin/python -m competition.gemma12b.reproduce.dataset restore "${DATA_PACKAGE:?Set DATA_PACKAGE}"
python3.12 competition/gemma12b/reproduce/setup_runtime.py check
python3.12 -m competition.gemma12b.reproduce.audit_data --fixtures
bash competition/gemma12b/reproduce/train.sh plan
```

The [restore command](dataset.py) uses AppWorld's installed bundle reader. It verifies and restores the frozen v3.0 catalog, routing files, paper index, tool fixtures and Dev v3.0 panel. The [data audit](DATA.md) checks task selection and overlap. The plan does not launch training.

## Prepare an evaluation host

Use this shorter sequence when the candidate already exists. It skips the training environment, AReaL snapshots, training fixtures, 31B teacher and v6 initialization. The frozen 12B user and original E4B model remain available for matched runs.

```bash
python3.12 competition/gemma12b/reproduce/setup_runtime.py prepare --eval-only
private_record/.venv-appworld/bin/python -m competition.gemma12b.reproduce.dataset restore "${DATA_PACKAGE:?Set DATA_PACKAGE}" --eval-only
python3.12 competition/gemma12b/reproduce/setup_runtime.py check --eval-only
```

Use `private_record/phase1/agent-envs/tau2-venv/bin/python` to run the [evaluation controller](evaluate_v6.py). Run its `--preflight` with the candidate and output paths before opening model servers. Keep package installation, downloads and dataset restoration out of the scoring command.

## Files and checks

| Component | Preparation and verification |
| --- | --- |
| Model sources | [E4B](../looped/e4b_source.json), [12B](../sources.json) and [31B](teacher_source.json) list the Hub revisions, file sizes and digests. Each model lives under `private_record/models/` with its own tokenizer, chat template and generation configuration. |
| Training | The [training installer](../setup_gpu.sh) reads the repository lockfile. The [converter](../looped/convert.py) uses the stock E4B weights, Inkling 6.0 and seed 42. The initial model goes to `private_record/models/looped-gemma-4-E4B-it-arch-v6/`. |
| Serving | The [serving installer](../agents/setup_serve.sh) pins vLLM 0.26.0 and Transformers 5.12.1. Serving and training use separate environments. |
| Customer support | The [τ² adapter](../agents/support.py) pins the benchmark commit. Setup installs that checkout and the controller dependencies into `tau2-venv`. For training it also downloads the AReaL task file and [nine database snapshots](../mixed_rl/support_assets.py). |
| Research | The [AgentHop adapter](../agents/research.py) verifies the pinned question set, paper pool, graph, recall labels and harness files. |
| Applications | The [AppWorld installer](../agents/setup_appworld.sh) downloads the protected bundle and runs a local API and grading check. Setup adds the [ReAct prompt](../agents/app_react.py) and checks the train, dev, test_normal and test_challenge task trees. The evaluator uses a train task for its unscored smoke test. Training uses a separate [tool environment](app-requirements.txt) for AWM and TaskSync. |

`prepare` hashes all model files. The offline `check` repeats the environment, data and model metadata checks and verifies weight file sizes. Add `--verify-weights` to rehash the weight files. Neither check scores a candidate, probes GPU memory nor establishes that training finished. The setup scripts pin core packages. Some transitive dependencies still resolve at install time.

If a file fails verification, compare its path and revision with the manifest before retrying in a fresh checkout. Preserve existing experiments and checkpoints. Use the same setup mode on every host participating in a run.
