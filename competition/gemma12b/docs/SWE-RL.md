# Gemma 12B SWE specialist RL

Start from the final three-epoch SFT checkpoint at update 600 after reviewing its seven-benchmark development report. The paired SWE baseline is 16/48 on SWE-bench Verified. The first specialist budget is **75 attempted rounds, eight distinct issues per round and eight independently sampled patches per issue**. This allows up to 4,800 trajectories and 75 optimizer updates. A round with no mixed valid groups consumes its sample budget and advances neither optimizer nor scheduler. [Paired evaluation](SWE.md) · [SFT and evaluation workflow](../run_main_sft.sh)

## Training data

| Source | Preliminary pool | Fixture |
| --- | ---: | --- |
| SWE-smith | 2,978 of 3,000 reserved issues with a nonempty instruction and both required test lists | A pinned repository image and the issue-specific revision. The full reservation spans 145 images. |
| SWE-Gym | 2,134 candidate issue groups after exact exclusions | A pinned per-issue image, base commit, test patch and the Gym harness version. |

The private workspace contains the 5,112 candidate IDs in `private_record/phase1/swe-rl-provisional/candidate-ids.jsonl`, SHA-256 `41f74d786e46d18fe9318f62a441c31e45ae54e639fe6611d17bea13c2eded77`. Each record has a source revision, file, row and status `admission_pending`. The adjacent `metadata.json` records source hashes and exact exclusions. An independent pass reloaded all 5,112 source rows. It found zero exact normalized issue-text matches against all user turns in 6,400 SFT train, 16 SFT held-out, 128 pilot train and 16 pilot held-out examples. The 2,438 upstream Gym rows yielded 2,410 distinct normalized instructions. Exact exclusions removed 240 Gym SFT instruction groups, 10 Smith SFT groups, five pilot groups and 21 remaining Smith reservation matches. [Pinned Gym data](https://huggingface.co/datasets/SWE-Gym/SWE-Gym/tree/bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb)

Pool eligible ordinary maintenance tasks across sources, deduplicate them, then sample eight distinct issue IDs uniformly per round. Record the sampling seed and realized source mix. Keep all eligible test-list sizes. The Smith reservation is in `private_record/phase1/sft-6400-parts/software-rl-reservation.json`. Keep the instruction and buggy checkout visible to the model. Keep gold patches, grading tests and verdicts in the grader. [Pinned Smith data](https://huggingface.co/datasets/SWE-bench/SWE-smith/tree/ea6d7173829c7ec8fa16c22055699ff2e9188091) · [SWE-Gym environments](https://github.com/SWE-Gym/SWE-Gym#reproducing-results)

Before sampling, freeze an admitted manifest. Compare issue IDs, normalized and near-duplicate instructions, and equivalent edits where available against the 6,400 SFT examples, their held-out and pilot records, the reserved evaluation splits, and the other source. Check fixtures with an unmodified buggy checkout and a known fix. Record exclusions and their reasons. The two counts above precede final deduplication, scope review and executable checks. Some Gym demonstrations lack the upstream issue or patch ID, so retain the text-based match evidence.

## Rollout and optimizer

| Setting | First run |
| --- | --- |
| Agent | OpenHands with the evaluated read and shell tools. One independently seeded trajectory and clean writable checkout per attempt. Export its final Git diff at finish or the 50-iteration cap. |
| Generation | Native Gemma thinking on, temperature 1.0, top-p 0.95, top-k 64. Context 262,144 including up to 32,768 generated tokens **per model call**. |
| Reward collection | Grade each final patch once logically. Development tests run by the agent during an episode are available as observations. The hidden grading result arrives after the trajectory closes. |
| On-policy update | Freeze one policy until all 64 attempts complete or receive an infrastructure disposition. Keep valid attempts from issues with both raw 0 and raw 1. Drop tied groups without refill. Compute mean-centered advantages within each kept issue, without dividing by standard deviation. Perform one optimizer update and immediately sync the rollout policy. |
| Halo settings | `num_generations=8`, `num_iterations=1`, `steps_per_generation=gradient_accumulation_steps`, `sync_weights_every_n_steps=1`, `enable_prefetch=false`, `loss_type=dapo`, `scale_rewards=none`, `beta=0`, `epsilon=0.20`, `epsilon_high=0.28`. With aligned behavior/training log-probabilities and one fresh update, clipping has little opportunity to engage. |
| Batch accounting | With four data-parallel training ranks, microbatch 1 and 16 accumulation steps collect 64 nominal trajectories, two complete eight-attempt groups per rank. Adjust accumulation for the actual training rank count. Hold the denominator and gradient accounting to the retained valid assistant tokens. |

Record policy version, issue, attempt, seed and fixture digest. Preserve the engine's actual prompt IDs, generated token IDs and behavior log-probabilities for each call. Train only on sampled assistant tokens. A per-rollout grading ID prevents eight predictions for the same issue overwriting one another. [Halo group constraints](../../../halo/trainers/grpo/environmental/environmental_rules.py) · [Halo environmental GRPO](../../../agent-docs/training-methods/async-grpo/README.md)

## Test order and binary reward

1. Give one CPU worker the final patch and a clean fixture. Reuse a verdict only for a byte-identical patch on the same issue, source revision, image digest, tests, native grader and limits with verified deterministic outcomes. Record the trajectory and sampled token counts for every sample.
2. For validated, order-independent pytest fixtures, run required FAIL_TO_PASS (F2P) tests first. When timings exist, freeze the fastest known cases first within each group. Keep the same order for all eight patches on an issue. An observed assertion failure on a required test closes the patch at raw 0.
3. After F2P, check **all** required PASS_TO_PASS (P2P) regressions, stopping on the first confirmed required failure. Pay raw 1 only with complete named coverage and a passing native outcome. A per-file F2P run can include extra P2P tests. A passing subset always proceeds to full verification. For fixtures with unsupported IDs, shared test state, collection differences or order dependence, use the original source-native suite and parser.
4. Record runner failures, OOMs, missing tests and unconfirmed timeouts separately. Retry infrastructure failures with the same patch and fresh fixture. With no conclusive verdict after retry, exclude the invalid trajectory. Keep F2P and P2P counts for diagnostics. No P2P subsampling is scheduled.

For example, a patch that passes 2/2 F2P and 169/170 P2P receives 0. A fully passing patch receives 1 even if a student call reached the 32,768-token output cap. Training and evaluation both use the native verdict. [Reward implementation](../swe_rl_reward.py)

The grading worker can load `-p swe_rl_pytest_gate` in a supported source-native pytest invocation. Put the plugin on the grading container's Python path, set `HALO_SWE_GATE_SPEC` to the frozen JSON specification and `HALO_SWE_GATE_REPORT` to a fresh per-attempt output path. The spec contains `order_verified`, `fail_to_pass` and `pass_to_pass`. Freeze the exact pytest node IDs for that issue in each list. Validate the reordered run against the original full suite on known bad and fixed controls before setting `order_verified` for a fixture. Verify the proof against the fixture, native test output and runner health. Missing proof or missing coverage calls for the native verification path. [Training pytest plugin](../swe_rl_pytest_gate.py)

## Workers and limits

| Resource | Starting budget |
| --- | --- |
| Training CPU grader | **8 concurrent patches**. Process completed patches while other rollouts from the same frozen policy are still generating. Keep the guest and pinned images warm across attempts. |
| OpenHands workspace | Existing limits are 2 vCPUs, 3 GiB, 256 processes, 120 seconds per shell call, four hours per episode and 50 iterations. |
| Training test budget | SWE-smith and SWE-Gym use a 240-second native test-script deadline per patch, shared across F2P and P2P. Measure VM preparation, image loading and queue wait separately. Rechecks use the same test deadline. |
| Proposed training grader isolation | Start at 2 vCPUs, 4 GiB and 256 processes per test container. On the shared 16-vCPU/64-GiB guest, eight graders and at most eight live 3-GiB rollout workspaces leave 8 GiB of nominal memory headroom. Measure contention during the first round. |
| Paired SWE-bench Verified evaluation | Eight grading workers on NHN. The original 1,800-second native test deadline applies. Raw scores retain the fixed 48-issue pass@1 protocol. |

Measure the first complete 8×8 round. Record time from last rollout to last verified reward, peak queue depth, fixture setup, warm test execution, cache hits, timeouts, invalid attempts, mixed groups, optimizer and weight sync. Try 16 graders only if several patches are still queued at the last rollout and CPU and memory headroom allow it. Use four if test contention is slowing generation. One long final test benefits from faster execution or failure-first ordering. [Local 2-vs-8 measurements](SWE.md#native-grader-throughput) · [DeepSWE training-time budget](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2026/EECS-2026-158.pdf#page=97)

### Patch CPU options in the mixed-domain controller

The mixed E4B controller uses four-vCPU, 12-GiB issue guests. Its default runs up to two 2-CPU, 4-GiB patch containers per guest. To run one 4-CPU, 8-GiB patch container per guest, start the mixed controller with `--swe-patch-cpus 4`. The chosen allocation is recorded with the run and restored on resume. The 4-CPU allocation uses its own empty and gold controls and patch cache, and runs the native required test suite. Model generation, actor limits, and per-case deadlines follow the existing task protocols.

The worker writes disposable guest disks under `TMPDIR` or `/var/tmp` by default. Set `TMPDIR` to local disk scratch with room for the concurrent guest overlays.

Set `HALO_SWE_CONTROL_GUEST_MEMORY_GIB=8` to run sequential controls in an 8-GiB guest with four vCPUs and a 2-CPU, 4-GiB patch container. Native control receipts record the guest memory.

Set `--swe-guest-cpus 8 --swe-patch-cpus 4` to run two 4-CPU, 8-GiB patch containers concurrently in an 8-vCPU, 24-GiB guest. Each such guest reserves two four-vCPU worker slots. Four large guests fit within the NHN container's 32-CPU budget. Large guests have their own calibration receipts and patch cache.

One CPU benchmark graded six identical sqlparse patches in a fresh guest per arm. Two concurrent 2-CPU containers finished in 166.27 seconds and one 4-CPU container at a time finished in 251.77 seconds. All six verdicts agreed, including the passing gold patch. These wall times include guest startup. The separate first calibration for the 4-CPU profile took 114.71 seconds and passed both controls. The comparison and its receipts are in `private_record/phase1/jobs/mixed-swe-per-patch-4cpu-diaw47gv/`.

The 8-vCPU guest graded the same six patches in 168.68 seconds, including guest startup. Docker reported two running grading containers, each capped at four CPUs and 8 GiB of RAM. All six verdicts matched both prior runs. The separate large-guest calibration took 113.33 seconds. The timing comparison and receipts are in `private_record/phase1/jobs/mixed-swe-8vcpu-dual-pj2q73b1/`.

In mixed RL, a bound native timeout leaves the affected rollout ungraded. The controller records each timed-out patch and fixture in the round directory so final grading can reuse that outcome. When the remaining rollouts for the issue include both raw 0 and raw 1, the updater centers advantages over their rewards and replays only their assistant tokens. A worker outage without a bound deadline follows the existing retry path. A candidate patch timeout alone leaves the issue eligible for a later draw.

### Reviewed gold-control timeouts

Release `ea62bf6b6787fb0c1403db1ea11c6bfe81a9c72e167f278b41c4b89645efa2bf` excluded two RoaringBitmap and two Astroid SWE-smith issues whose pinned gold controls hit the 240-second test deadline. Release `b1fa6c159d1e64bf963e13dd28988282f1e333963e41f935348999039157215d` also excluded Faker `b3tw1s4y`, whose gold control passed after 250.40 seconds under its fixture-specific deadline. The Software pool after that exclusion contains 2,548 issues, comprising 1,908 SWE-smith and 640 SWE-Gym tasks. The release manifest links the retained Faker receipt and native timer log. [Reviewed timeout ledger](../mixed_rl/swe_gold_timeouts.json)

Future verified gold-control timeouts are archived with their original receipt under `private_record/phase1/mixed-rl/software/gold-timeouts/`. Review the fixture, gold patch, and resource-bound receipt before adding it to the exclusion ledger. Run `python -m competition.gemma12b.mixed_rl.pool filter-gold-timeouts ACTIVE_RELEASE competition/gemma12b/mixed_rl/swe_gold_timeouts.json --activate` to apply reviewed exclusions to the active source release.

The VM audit lists gold patches that reach the 240-second native deadline or have already been observed running beyond 240 seconds in `private_record/phase1/mixed-rl/software/swe-timeout-exclusion-candidates.tsv`. The timeout column records the original deadline for timed-out runs and is empty for a patch that finished after the cutoff. The 11 historical Gym observations are recorded in `private_record/phase1/mixed-rl/software/gold-preflight-gym-240s-recheck/prior-results.jsonl`. Repeated runs update the same issue entry.

Two SWE-Gym fixtures passed calibration after setup fixes in the 4-vCPU guest with two CPUs per patch. Pydantic `4911` runs the native suite with the stock image's pinned test dependencies. Its empty patch scored 0 in 38.65 seconds and its gold patch scored 1 in 38.75 seconds. Pandas `55933` reuses the stock editable installation's Meson extensions from the pinned checkout. Its empty patch scored 0 in 104.76 seconds and its gold patch scored 1 in 98.41 seconds. Both fixtures ran the required native tests.

## December 4 · Source-native grading control

One SWE-smith PrettyTable formatting issue exercised the training test order in isolated, warm containers. The stock grader ran 11 F2P and 188 P2P tests. The original bug failed all 11 F2P tests. The ordered run stopped after the first required assertion in 23.45 seconds wall time versus 28.34 seconds for the full bug run. The reference fix passed all 199 required tests in both orders (26.95 seconds ordered, 26.59 seconds stock). Each run had 2 vCPUs, 4 GiB and a 256-process limit. This timing covers one issue with one grader. The five native runs, limits and individual test names are in `private_record/phase1/jobs/smith-prettytable-grader-20261204/PREFLIGHT.md`.

## Before the first optimizer update

The reward function, evaluation controller and Verified grader have independent checks. The cross-source training manifest, OpenHands-to-Halo rollout adapter, asynchronous grading queue, training resource enforcement and first real 8×8 optimizer update still need end-to-end validation. Use the first batch to verify grouped identities, fixture isolation, per-call token/log-probability alignment, group filtering by native verdict, and a true optimizer/scheduler skip for an all-tied batch. Record the chosen RL learning rate, trainer/serving GPU split and checkpoint digest with that first run. The SFT workflow schedules the seven-benchmark evaluation of checkpoint 600.
