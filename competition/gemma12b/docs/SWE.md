# SWE-bench Verified evaluation

Each checkpoint receives one issue at a time with the same pre-fix repository files retrieved by the public BM25 27K dataset. It generates one unified diff without interactive shell access. The official SWE-bench harness applies the patch to the pinned code revision and runs the issue's regression tests inside its instance container. The endpoint receives the problem statement and retrieved code. The isolated grader reads the reference test patch and the lists of expected test outcomes. [Official evaluation guide](https://www.swebench.com/SWE-bench/guides/evaluation/) · [BM25 data](https://huggingface.co/datasets/princeton-nlp/SWE-bench_bm25_27K) · [Verified data](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified)

## Development panel and decoding

The development panel contains 48 issues covering ten repositories. An additional 48 distinct issues are reserved for final evaluation. The training source, benchmark, and retrieval revisions are pinned in [sources.json](../sources.json). The source label “27K” describes the upstream retrieval configuration. The measurements below use the actual Gemma processor and the native thinking template over the complete local development prompts, including the issue text and formatting instructions.

| Measured input length | Tokens |
| --- | ---: |
| Minimum | 24,889 |
| Median | 35,323 |
| Maximum | 38,739 |
| Longest input plus full output allowance | 71,507 |

The evaluation endpoint uses a 131,072-token context and permits up to 32,768 generated tokens, including reasoning and the final patch. The longest measured input leaves 59,565 tokens of additional headroom with the full output allowance. Generate one sample at temperature 1.0, top-p 0.95, and top-k 64. Each issue uses the first eight hexadecimal digits of SHA-256 over `42:<instance_id>` as the sampling seed. Both checkpoints use the same IDs and seeds.

## Development checks on 2026-12-03

- Verified all 48 retrieved records against the official pre-fix commit and normalized issue hash. No rendered prompt contained the complete reference patch or complete hidden test patch. The renderer excludes the formatting example that follows the upstream code block.
- Independently compared all 59,136 SWE-smith RL candidates with the 96 reserved SWE-bench issues. There were zero matches at Jaccard similarity ≥0.8 on five-word problem statement shingles and zero on sets of signed, whitespace-normalized edit lines among pairs with at least two distinct elements in each set. The sampler separately checks IDs, exact normalized statements and patch edits. These checks leave semantic or heavily rewritten variants uncertain.
- Exercised the localhost generation adapter with a scripted response for every development issue. It stored 48 predictions, preserved intentionally empty model patches, extracted fenced unified diffs, and resumed with zero repeated requests.
- Verified the installed Python 3.12.3 environment and SWE-bench 4.1.0 parser on fixture outputs. A complete native test pass, a regression, an empty model patch, and a missing report exercise different grading paths. The adapter checks per-instance native reports. Fixtures confirmed that environment reset failures, missing test markers, and missing reports leave the score pending. A retry archives the incomplete native report and can recover that issue. An empty model patch, an unapplicable model patch, and a completed native regression each score zero.

The host has no accessible native Docker socket. A software-emulated local guest supplies Docker for the run below. As a setup control, the published reference patch for `django__django-11603` passed all two FAIL_TO_PASS and 58 PASS_TO_PASS tests in 67.55 seconds in the instance image. This control is excluded from candidate scores.

## NHN local run

The baseline uses 16 concurrent requests to the shared local Gemma service. Each completed patch, including an empty output, is saved atomically to `patches/<instance_id>.json`. The file `generation-progress.json` lists the completed IDs. Repeating the generation command with the same run directory resumes the missing instances.

```bash
RUN=private_record/phase1/runs/base-5shot-b200-extended.agents/swe
export HALO_EVAL_CHECKPOINT_SHA256=ba5d5862a8b94ce4fffd162ef9e378f1a1ee1692ea1a3bec58f73b834d93d475
private_record/.venv-swe/bin/python competition/gemma12b/agents/swe.py run \
  --generate-only --workers 16 --model gemma-base --base-url http://127.0.0.1:18760/v1 --output "$RUN"
```

Grading extracts the patch from each saved raw final response. The original generator's intermediate patch extractor recognized Git-prefixed headers and dropped some repository-relative headers. The grading extractor accepts both forms, including in language-labeled fences, and preserves the model's paths, hunk headers and patch lines verbatim. The official harness decides whether each patch applies. `grading-protocol.json` records the immutable generation implementation hash, grading implementation hash, extractor version and predictions checksum. Both checkpoints use the same grading extractor and native run ID.

On this node, an unprivileged QEMU guest runs Ubuntu 24.04 and Docker 29.1.3 under software emulation. The guest has its own writable disk. During preparation it pulls the official SWE-bench instance images. The grading queue restarts the guest with outbound networking restricted before submitting any model patches. The official Python harness controls guest Docker through a local, access-controlled SSH tunnel. The guest receives the benchmark tests and generated patches. Model weights, provider credentials and the host checkout stay on the host. Once scores exist the queue shuts down the guest.

The persistent prep image, disk overlay, public image list and guest launch scripts live under `private_record/phase1/swe-vm/`. On this prepared NHN checkout, run `bash competition/gemma12b/agents/grade_swe_vm.sh "$RUN"` to restart a stopped queue. The queue owns one file lock per run. Inspect `grade-status.txt`, `grade-queue.log`, and `logs/run_evaluation/paired-verbatim-v2/gemma/<instance_id>/` in the run directory. On an ordinary Docker-capable worker, copy the prepared inputs and run directory and invoke `private_record/.venv-swe/bin/python competition/gemma12b/agents/swe.py grade --output "$RUN"` directly.
