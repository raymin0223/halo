# SWE-bench Verified evaluation

The current evaluation runs one OpenHands conversation per issue on a pre-fix worktree. The earlier experiment gave each checkpoint a fixed BM25 context and one opportunity to write a patch. Both use the same 48 development issues and the official SWE-bench grader. [Official evaluation guide](https://www.swebench.com/SWE-bench/guides/evaluation/) · [BM25 data](https://huggingface.co/datasets/princeton-nlp/SWE-bench_bm25_27K) · [Verified data](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified)

## OpenHands baseline and paired SFT evaluation

Use the same 48 development IDs and pre-fix trees for both checkpoints. OpenHands SDK 1.66.0 runs the model with two guest tools: an explicit file reader and a terminal for repository search, editing and public tests. OpenHands also supplies its finish action. The agent starts from the issue description. It can follow symbols through any source file in the working tree and receives its own tool results on subsequent turns. The workspace has one synthetic Git root commit containing the pinned pre-fix tree. Reference patches, grading data and future Git history are held outside the model workspace. The submitted diff comes from Git against a separate, preserved copy of the initial index. It includes agent-created files and edits the agent committed during the episode. This local SDK configuration is distinct from a reproduction of another team's OpenHands environment.

| Setting | Value |
| --- | --- |
| Sampling | BF16 Gemma, native thinking enabled, temperature 1.0, top-p 0.95, top-k 64 |
| Budgets | 262,144 context tokens, up to 32,768 new tokens per model request, 50 SDK iterations, four hours per issue |
| Pass@1 | One independent trajectory and one final Git diff per issue, including at a model budget limit |
| Grader | SWE-bench 4.1.0, matching official image for each issue, 1,800-second grading timeout |
| Local concurrency | Four single-B200 replicas and 16 issue workspaces, adjustable with `--swe-workers` |

The prepared NHN workspace includes the sealed guest, 48 native images and the pinned model and data. Run from the Halo root. A native Docker host can use the same prepared data and locally cached images. The registry digests and expected image IDs are recorded in [the image manifest](../agents/swe_images.txt).

```bash
bash competition/gemma12b/agents/setup_openhands.sh
bash competition/gemma12b/b200.sh swe-openhands --name base-openhands50
bash competition/gemma12b/b200.sh progress --name base-openhands50
```

For a trained checkpoint supply `--model CHECKPOINT` with a fresh run name. Completed tasks resume from their single persisted prediction. The driver preserves the event log of a started, interrupted trajectory and identifies it for recovery. The grader accepts a complete prediction file from the recorded checkpoint and panel. For each issue, `patches/<id>.json` records the official image ID, confirmed explicit file reads, final changed paths, turn count and stop reason. Shell commands and their observations are also logged. A shell command can read files indirectly, so the explicit reader gives a lower bound on file access. After grading, run the comparison against the archived development baseline:

```bash
python competition/gemma12b/agents/swe_openhands_report.py \
  --run private_record/phase1/runs/base-openhands50-extended.agents/swe
```

The comparison reports official passes, gains and losses relative to the 11 format-corrected baseline resolutions, and how often the agent read a reference file and solved the issue among the 28 tasks whose original BM25 context omitted all reference files. These retrospective labels are read only after generation.

### December 3 baseline on the 48 development issues

Gemma 4 12B IT resolved **16/48 (33.33%)** after verifying one disputed Sphinx result with the official grader. Each issue received one OpenHands trajectory. The initial grading pass applied all 41 nonempty Git patches, recorded 15 passes and 26 failures, and assigned zeros to seven empty submissions.

| Method on the same issues | Resolved | Resolution rate |
| --- | ---: | ---: |
| One response with BM25 files, verbatim diff | 4/48 | 8.33% |
| Same responses with corrected diff headers | 11/48 | 22.92% |
| OpenHands, up to 50 iterations, initial grading | 15/48 | 31.25% |
| Same OpenHands outputs, including the verified Sphinx result | 16/48 | 33.33% |

In the initial grading, OpenHands retained nine of the eleven format-corrected baseline wins, gained six and lost two. The net gain is four issues, or 8.33 percentage points. On the 28 issues whose initial BM25 prompt omitted every file changed by the reference patch, the model explicitly read a reference file in 27, changed one in 12 and solved six. The format-corrected baseline solved one of those 28. On the other 20 issues, OpenHands solved nine and the baseline solved ten. These counts describe one sampled trajectory per issue. Repository access, test feedback and patch submission all changed together.

The median trajectory used 30 iterations. Eleven reached the 50-iteration limit, including one successful patch. Of the seven empty submissions, six ended with an assistant message and one triggered the SDK's stuck detector. The externally dependent `psf__requests-2317` suite again recorded connection errors. It retained its official zero in both comparisons.

The native report, per-issue comparison and export recovery record are under `private_record/phase1/runs/base-openhands50-extended.agents/swe/` in `gemma.openhands-50-v1-e41bc7f93070cffe.json`, `comparison.json` and `export-recovery.json`.

#### Why the OpenHands scores can differ

Nanbeige reports 44.2% for Gemma 4 12B on SWE-bench Verified. Its appendix specifies 250 interactions and four hours per run, a 256K context, 32K output, temperature 1.0 and a mean over eight independent runs. The official benchmark contains 500 issues. Our comparison uses 48 issues selected from the official test split across ten repositories, with one trajectory per issue. The paper gives no Gemma score on these particular 48 IDs. Panel composition, sampling variation and differences in the agent environment all limit the comparison. [Nanbeige results and methods](https://arxiv.org/html/2607.22083v1#A2.SS2) · [Verified benchmark](https://www.swebench.com/verified.html)

Of the 33 issues graded unsuccessful in the initial run, 10 ran out of iterations and 23 ended before the cap. All seven empty patches were in the latter group. Among the 26 unsuccessful nonempty patches, the native reports credited 23 with zero issue-specific tests passed, two with a partial pass, and one with all issue-specific tests passed and a regression. Eleven of the 26 also had at least one previously passing test reported as failed. Six had named failures or errors, including the offline HTTP case. In the other five, startup or import failed before any individual tests could be graded.

For example, `django__django-15368` ended after five iterations with a reference file read and an empty patch. At iteration 13, `django__django-13109` submitted a change that passed both issue-specific tests and 169 of 170 regression tests. At iteration 28, `sympy__sympy-17139` submitted a change that passed one of two issue-specific tests and all 67 regression tests. A longer interaction budget could directly extend the ten unsuccessful capped runs. Its effect on their tests has not been measured.

One native zero has a discrepancy between pytest and the grader. For `sphinx-doc__sphinx-9711`, the patch changed only `sphinx/extension.py`. Pytest collected a single case, reported one pass, and tox exited successfully. The log represented the case with a dot and omitted the named result line expected by the grader. SWE-bench marked `tests/test_extension.py::test_needs_extensions` as a failure. A fresh container using the same pinned image, archived model patch and grading test repeated the run with named pytest output. The required test emitted a named pass, and the official grader returned `resolved: true`. With that verified result included, the same 48 trajectories yield **16/48 (33.33%)**. This retains nine baseline wins, adds seven and loses two. In the 28-issue group with no original reference file, seven issues passed. Both scores and the hashes of the evidence are recorded in `adjudicated-scores.json` under the run directory. The supplemental report is in `diagnostics/sphinx-9711-named-pytest/`. Use this same named-output check for the SFT checkpoint on this issue.

### 100-turn follow-up on issues that reached 50 turns

Eleven of the original 48 OpenHands episodes ended at the 50-iteration limit. One had already passed (`django__django-15569`) and ten had failed. The follow-up includes all eleven based on their stop reason. Each receives one fresh trajectory with a 100-iteration allowance on its original pinned base commit, with the same model, issue prompt, seed and decoding settings. The original runner released its containers and did not save restorable SDK conversation state. Restarting from the base commit can therefore produce different actions in the first 50 turns. The other 37 issues keep their original outcomes. The new run and its separate score records live under `private_record/phase1/runs/base-openhands100-capped/swe/`.

The runner saves the worktree just before iteration 51 using the isolated grading index. If an episode ends by iteration 50, its final patch also represents its 50-turn result. The grader scores changed nonempty snapshots with SWE-bench and reuses a final result only when the two patches for that issue are byte-identical. This gives a within-trajectory comparison without drawing another sample. [Generation](../agents/swe_openhands_capped.py) · [Final-patch grading](../agents/swe_capped_grade.py) · [Turn-50 grading](../agents/swe_capped_snapshots.py)

| Evaluation of the same 11 issues | Resolved |
| --- | ---: |
| Original 50-turn run | 1/11 (9.09%) |
| Fresh run, worktree at 50 turns or earlier termination | 2/11 (18.18%) |
| Same fresh run, final worktree with up to 100 turns | 2/11 (18.18%) |

The two fresh wins were `django__django-12708` at 27 turns and `django__django-12050` at 34. The sole original win, `django__django-15569`, failed at both the 50-turn boundary and its final turn (75) in the fresh run. Five episodes exceeded 50 turns, reaching 53–88. Only two of their final patches differed from their own 50-turn snapshots, for `django__django-15569` and `sphinx-doc__sphinx-9258`. Both patches failed at both times. Every issue had the same outcome at the boundary and at termination.

Carrying forward the other 37 verified outcomes gives **17/48 (35.42%)**, up from 16/48 (33.33%). This total combines the fresh trials for eleven issues with the original trials for the other 37. For comparing SFT checkpoints under a single fixed 50-turn protocol, the verified baseline remains 16/48. The issue-level results are in `comparison.md` and `turn50-grade/comparison.md` in the follow-up run directory.

Generation started at 21:10:05 KST and sealed the eleven predictions at 21:49:15. Both grading stages and the paired score checks finished at 22:16:11, a total of 1 h 6 min 6 s from generation start. A separate audit checked the eight unresolved nonempty final-patch reports and both unresolved midpoint regrades for discrepancies between test output and parsed outcomes. It found none. The audit is recorded in `diagnostics/named-outcome-audit/report.md`.

### Sphinx patch export in the base run

The original exporter stopped on `sphinx-doc__sphinx-8595` after the model finished its 50 turns. Git had included non-UTF-8 bytes from a generated `docs/repro/objects.inv` file in a text hunk. To recover the submission, we replayed the 29 terminal calls recorded in that episode in its pinned image. All exit codes matched. The recovery used no additional model calls.

The replay produced 28 files. Applying the raw replay diff and applying the UTF-8-safe Git binary patch produced the same Git tree, `5aa3850f80c4b5fe12d3d62558deaa1138ecdf84`. The original container had already been released, so generated build metadata may differ from that first container. The recovery evidence is in `private_record/phase1/jobs/base-openhands50/patch-export-sphinx-doc__sphinx-8595/verification.json`.

The workspace exporter now asks Git to encode any non-UTF-8 file hunk as a reversible binary patch. It keeps the original UTF-8 hunks verbatim. In the pinned Sphinx image, the updated exporter produced the same 536,718-byte patch as the recovery. Applying it reproduced the tree above. The verification is in `permanent-export-regression.json` alongside the recovery evidence. The historical run retains its original exporter fingerprint.

A second episode from the same run, `sphinx-doc__sphinx-9258`, encountered the same inventory encoding issue after 50 turns. On replay, all 38 terminal exit codes and visible outputs matched the original log. The exporter preserved 31 changed files, including the edit to `sphinx/util/docfields.py`. Applying either patch representation to the pinned base produced tree `2d9e672327dd6bdd2128af217d09ea0768b71b77`. Reversing either patch restored the base tree. The corresponding verification and preimage blobs are in `private_record/phase1/jobs/base-openhands50/patch-export-sphinx-doc__sphinx-9258/`. The same caveat about generated metadata applies.

Both recovered patches applied in the official grader. The test for `sphinx-doc__sphinx-8595` failed an assertion on the generated documentation. For `sphinx-doc__sphinx-9258`, the changed module failed to export `DocFieldTransformer` and the test fixtures could not import it. Both issues scored zero.

## Original BM25 development panel and decoding

The development panel contains 48 issues covering ten repositories. An additional 48 distinct issues are reserved for final evaluation. The training source, benchmark, and retrieval revisions are pinned in [sources.json](../sources.json). The source label “27K” describes the upstream retrieval configuration. The measurements below use the actual Gemma processor and the native thinking template over the complete local development prompts, including the issue text and formatting instructions.

| Measured input length | Tokens |
| --- | ---: |
| Minimum | 24,889 |
| Median | 35,323 |
| Maximum | 38,739 |
| Longest input plus full output allowance | 71,507 |

The B200 baseline served a 262,144-token context and permitted up to 32,768 generated tokens, including reasoning and the final patch. The longest input left 190,637 tokens of headroom even with the full output allowance. The server log and per-issue token usage confirm these settings and input lengths. Generate one sample at temperature 1.0, top-p 0.95, and top-k 64. Each issue uses the first eight hexadecimal digits of SHA-256 over `42:<instance_id>` as the sampling seed. Both checkpoints use the same IDs and seeds.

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

## Base checkpoint result, 2026-12-03

The unmodified Gemma checkpoint resolved **4 of 48 development issues (8.33%)** in the single-sample BM25 patch-generation setup. Each issue received one request. Forty-one generations stopped normally and seven reached the 32,768-token limit. Completion lengths ranged from 2,332 to 32,768 tokens with a median of 13,264.

| Official outcome or verified cause | Issues |
| --- | ---: |
| Patch applied and all required tests passed | 4 |
| Patch applied and required tests failed | 5 |
| Official harness rejected the proposed patch | 33 |
| Response produced an empty patch | 6 |

SWE-bench labels patch application rejections as errors in its run summary. Every one of the 33 such records contains the explicit patch-rejection marker in the per-issue log. The nine patches that applied each have a native test report. All 48 outcomes contribute to the denominator.

The private run directory is `private_record/phase1/runs/base-5shot-b200-extended.agents/swe/`. It contains the raw generations, authoritative extracted predictions, native `gemma.paired-verbatim-v2.json` report, per-issue logs, and final `scores.json`. The score-file SHA-256 is `de725b36ba0476481300115b73de942671b7e8e8ff7c671c7f511e846c567403`. The content-addressed registry digests and local image IDs for all 48 official fixtures are retained in `official-image-digests.txt`.

### Why the single-patch baseline solved 4/48

The candidate received a fixed BM25 context and one generation. It could neither browse another file nor receive a failed application or test result. The largest recorded prompt was 38,739 tokens. Checking the file markers in the prompts against reference patch paths after grading showed that **20/48** included at least one reference file and **18/48** included them all. The other **28/48** included none. On all 20 tasks with a retrieved reference file, the model targeted a file in that overlap. An alternative implementation can still solve an issue. For example, the grader accepted `django__django-11211` after the model edited a different file from the reference.

Six responses reached the 32,768-token generation limit with an empty visible final answer. All six lacked a reference file in the supplied context. One additional response reached the limit after repeating patch fences. All 41 normally stopped responses contained a patch. The evaluator submitted the first patch-bearing fence verbatim on every nonempty answer. Two responses contained multiple patch-bearing fences, including a second proposed file for `sphinx-doc__sphinx-9258`. The saved records contain the final response and total completion tokens.

Among 42 nonempty submissions, the native grader accepted 1 on its first Git attempt and another 8 with GNU patch. The first diagnostic printed by the final GNU patch attempt classifies the 33 rejected submissions as follows. A given patch may contain several defects.

| First diagnostic | Issues |
| --- | ---: |
| File to patch could not be found | 17 |
| Malformed patch | 11 |
| Unexpected end of patch | 4 |
| Hunk failed to match the source | 1 |

All four unexpected-end diagnostics came from model responses that stopped normally. In these cases the patch reader reached the end of the diff before it had consumed the declared hunk.

Fourteen of the 17 file errors used bare repository-relative paths. The prompt requested repository-relative paths and the native fallback strips one directory component. The rejected set included 28 diffs whose hunk line counts disagreed with their bodies. For example, a hunk in `astropy__astropy-13236` declared 15 old lines and 25 new lines, but contained 40 and 54 respectively. Five submitted paths were absent at the pinned source commits even after normalizing the prefixes. Of the nine submissions that reached tests, four solved their issue. All five unresolved patches failed every required previously failing test, and three also regressed previously passing tests.

The Ornith 1.0 table gives 44.2% for Gemma 4 12B and 52.0% for Gemma 4 31B. Its June 25 card revisions describe mini-SWE-agent with 200K context in the earlier revision and OpenHands with 256K in the later one. The later card and blog give temperature 1.0 and top-p 0.95. The release does not identify the 12B baseline's thinking configuration or supply per-issue predictions for a comparison on these 48 IDs. [Earlier model card](https://huggingface.co/ornith-ai/Ornith-1.0-9B/blob/4402d8dc236fe9e09d12aeed907a763b66a60533/README.md) · [Revised model card](https://huggingface.co/ornith-ai/Ornith-1.0-9B/blob/83dc1f5e24ef8527af019a6b3bf66ac0f1c2c999/README.md) · [Ornith release report](https://ornith.ai/ornith_1_0.html)

### Replaying the rejected patches with corrected diff headers

We resubmitted the 33 rejected patches to SWE-bench 4.1.0 on the same official image digests. The replay added missing `a/` and `b/` path prefixes and counted the old and new lines in each hunk. It preserved every context line, addition, deletion, file name and starting offset. We used the 15 other original outcomes when calculating the corresponding 48-issue result. This experiment used the archived model outputs and made zero new model calls.

| Outcome on the 48 development issues | Verbatim baseline | Format-only fallback |
| --- | ---: | ---: |
| Resolved | 4 (8.33%) | 11 (22.92%) |
| Applied, required tests failed | 5 | 16 |
| Rejected during patch application | 33 | 15 |
| Empty model patch | 6 | 6 |

The fallback made 18 previously rejected patches applicable. Seven passed all required tests, a gain of **14.58 percentage points** on the full panel. Those issues were `astropy__astropy-7336`, `django__django-14765`, `django__django-15569`, `django__django-15863`, `django__django-16255`, `pytest-dev__pytest-5809` and `scikit-learn__scikit-learn-10908`. Of the 15 remaining application failures, ten proposed hunks that did not match the base source and five named files absent at the pinned revision.

For `django__django-16255`, adding the path prefixes alone let the grader apply the patch and pass the issue-specific test and all 36 regression checks. For `django__django-15863`, correcting the hunk line counts alone was enough to pass the issue-specific test and all nine regression checks.

All seven additional confirmed resolutions occurred on the 20 issues where the initial prompt contained a file modified by the reference patch. Including the original successes, 10 of these 20 issues passed, compared with 1 of 28 issues whose retrieved files had zero reference-path overlap. Reference paths were used only for this retrospective grouping. Issue difficulty may differ across groups, so these conditional rates do not predict the gain from interactive search.

One of the 16 unresolved test runs, `psf__requests-2317`, depends on an external HTTP service. Its suite finished in the isolated grader. All eight required previously failing tests and 52 of 133 previously passing tests failed with connection errors. The remaining 81 passed. We count the recorded native zero. Its behavior with a working service is uncertain and could change the replay total by one issue.

From the repository root, the following command reproduces the exact 33 diagnostic predictions. The verified output SHA-256 is `a0a90a812c8a4e33dade5b4c7a5bffc75cd27724f0b0d7c3eb1be6d707f6bdfe`. Per-issue evidence is under `private_record/phase1/runs/swe-verified-baseline-diagnosis/normalized-official/`.

```bash
python competition/gemma12b/agents/swe_format_diagnostic.py \
  private_record/phase1/runs/base-5shot-b200-extended.agents/swe | sha256sum
```

## Proposed SWE specialist after the three-epoch SFT

This is a draft for the decision after evaluating SFT checkpoint 600. The training adapter, source-specific rewards and throughput have not yet been validated on a live RL rollout.

**Data and sampling.** Build one deduplicated pool of ordinary maintenance issues from SWE-smith and SWE-Gym. Exclude SFT, pilot and reserved evaluation issues by identity, normalized or near-matching problem text, and equivalent edits. The preliminary pool has 2,978 Smith candidates with a nonempty instruction and both test lists, and 2,134 Gym issue groups after exact exclusions, including 21 matches with the Smith reservation. Further deduplication, scope checks and executable fixture checks can reduce those counts. Draw 16 distinct issues uniformly from the admitted pool per round with eight independently seeded worktrees per issue. Record the observed source mix. Each issue gets the same weight irrespective of source.

**Rollout and reward.** Reuse the evaluated OpenHands controller, native Gemma thinking, 50 iterations and the existing sampling settings. Grade the final Git diff at normal termination or the iteration limit. Capture the actual prompt IDs, sampled IDs and per-token behavior log-probabilities at the model boundary. Key each result by policy version, issue and rollout ID so all eight predictions survive. A correctly keyed cache may share a test result for identical patches on the same fixture and grader while preserving eight sampled trajectories.

**Grading cost.** Use the source's full resolution criterion. A confirmed failure of a required FAIL_TO_PASS test can close a negative case early. A patch passing that stage still needs all applicable PASS_TO_PASS tests for a positive. A failure-only stage needs a source-specific test selector and must reproduce native outcomes. For suites where splitting changes results or repeats expensive setup, run the native suite once. An infrastructure failure is invalid and retryable. The previous Verified run had a patch passing both issue tests and 169 of 170 regression tests that scored zero. A cheaper subset would have to be evaluated as a different training reward.

**Optimization.** Use a single fresh policy snapshot per round, no rollout prefetch, one optimizer update for the collected batch, immediate rollout weight sync and no data reuse. Set `num_generations=8`, `num_iterations=1`, `steps_per_generation=gradient_accumulation_steps`, `sync_weights_every_n_steps=1`, `enable_prefetch=false`, `loss_type=dapo`, `scale_rewards=none` and `beta=0`. Drop groups with identical valid binary outcomes before length shaping and do not refill them. The matched single-update schedule makes the PPO ratio effectively one at the training forward, so clip-low 0.20 and clip-high 0.28 do not drive an asymmetric update. If no group in a round has a policy signal, explicitly skip optimizer and scheduler calls and record the attempted round separately.

**Proposed length signal.** A single assistant response can generate 32,768 tokens, including reasoning, visible text and tool actions. A draft penalty contributes zero through 28,672 tokens, then grows linearly to 0.1 at 32,768 tokens. Sum over assistant responses and cap the episode deduction at 0.3. These weights are proposed for the 0/1 SWE reward. DAPO equations 7 and 13 assign +1 or −1 for correctness and add a single-response length term from 0 to −1 between 16,384 and 20,480 tokens. Affinely rescaling the full DAPO reward to a 0/1 correctness scale halves the length term to a maximum deduction of 0.5. The paper specifies no multi-turn accumulation rule. Record model-produced tokens, cap hits and raw resolved status separately from shaped return. [DAPO](https://arxiv.org/html/2503.14476v2)

**Capacity estimate.** On the four-B200 Verified baseline, generation to the last model patch took 86 min 7 s for 48 issues. Two grader workers took 81 min 57 s for 48 outcomes, including 41 nonempty patches. The harness timed the evaluation scripts at a median of 123.2 s, 90th percentile of 198.3 s and maximum of 1,355.0 s. These durations include per-patch setup inside the QEMU TCG guest. For django-13109, Django itself reported 173 tests in 3.740 s, while the harness recorded 76.57 s for its script, which also activated Conda, generated locales, installed the checkout and applied the test patch. Individual setup timings were not captured. Across 41 nonempty patches, the scripts occupied 129.73 grader-worker minutes, or 64.87 minutes at two perfectly occupied workers. With those rates and sequential stages, 16 issues times eight rollouts costs roughly 7.5 hours per round, or 23 days for 75 rounds before training updates. At 32 issues those estimates double. Actual Smith/Gym times, GPU split, caching and concurrent grading can change throughput. Time the first complete 16-by-8 collection and update, reporting generation, grading, update, sync, invalid episodes and mixed groups, before budgeting 75 rounds.
