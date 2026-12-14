# Mixed-domain RL data and rewards

## Dataset snapshot

The five-domain E4B online sampler uses release `ebca7e82239b26ff2f4fb60e20465429fdd3cc0ef663fbe7df894d44633623df`. It adds 851 screened Math·Science tasks to the 8,137 tasks in the four-domain release `4ac04ed55855bd400bdec9c757533ae411ada6d45c5f9bcc38e6f71c9b7b7212`. The SWE eligibility has the same 31 recent SWE-Gym exclusions as the four-domain release. Percentages use the number of tasks in each row.

| Domain | Sources | Tasks | Easy | Medium | Hard |
|---|---|---:|---:|---:|---:|
| Software | SWE-smith 1,908 + SWE-Gym 609 | 2,517 | 1,062 (42.2%) | 616 (24.5%) | 839 (33.3%) |
| Support | AReaL τ² · airline 948 / retail 412 / telecom 243 | 1,603 | 284 (17.7%) | 909 (56.7%) | 410 (25.6%) |
| Research | SimScholar-SFT two-hop 881 + SimScholar-RL single-hop 31 | 912 | 93 (10.2%) | 144 (15.8%) | 675 (74.0%) |
| App | AWM 2,974 + TaskSync 131 | 3,105 | 821 (26.4%) | 156 (5.0%) | 2,128 (68.5%) |
| Math·Science | DeepScaleR 461 + WebInstruct-verified 390 | 851 | 204 (24.0%) | 168 (19.7%) | 479 (56.3%) |
| **Total** | **Five domains** | **8,988** | **2,464 (27.4%)** | **1,993 (22.2%)** | **4,531 (50.4%)** |

## Overlap checks

The combined build compares normalized task text against 414 development and 328 reserved items across the frozen panels using equality, word-five-gram Jaccard of at least 0.8, and embedded full stems. It records the panel hash and the IDs of any removed matches. Domain preparation adds identifier, environment and provenance checks. Software checks all 500 Verified issues and prior SFT groups. Support compares requests, state-changing operations and telecom fault signatures. The research index excludes known AgentHop paper IDs, arXiv IDs and titles and checks all 1,011 public questions. App checks the 216 reserved AppWorld and 64 ScreenSpot instructions. Unobserved semantic paraphrases can still pass these tests.

## Reward details

| Domain | Environment and terminal reward |
|---|---|
| Software | Apply the final patch, including the patch present at the 50-turn cap. Award 1 for a native resolved patch with complete required F2P and P2P coverage. For SWE-smith, a required P2P that pytest explicitly skips in both the gold control and candidate on the same pinned fixture counts as an environment skip. The worker validates each issue's clean negative and positive controls before scoring policy code. |
| Support | Restore the issue's original airline, retail or telecom DB. Replay the trusted native transcript. Multiply the applicable checks for DB state, required communication, tool actions and telecom state assertions. |
| Research | Extractive questions use the local title and abstract index and a normalized short-answer score. Citation questions require the accepted short answer and a recorded read of the corresponding evidence section. |
| App | Execute Python cells against per-episode APIs. AWM uses a binary database verifier. TaskSync uses its native fractional rubric. All 3,199 original empty episodes scored zero and all 167 TaskSync oracle solutions scored one. |
| Math·Science | Generate one answer without tools. Math requires the exact integer. Science requires the exact choice letter or a final numeric answer within 1% of the reference. A response ending at the generation limit scores zero. |

Each domain uses its task score as the training reward. Each student call allows up to 32,768 sampled tokens including reasoning and final output. The grader validates the per-call token counts for rollout replay. Missing counts or counts outside the permitted range invalidate the trajectory.

A Support student reply with neither visible text nor tool calls ends the episode and uses native grading of the preceding transcript and state. The sampled call remains in the rollout receipt. For the TaskSync brand reputation alert queue, the grader reads the frozen workspace inputs and the submitted `alert_queue.csv` and `brand_risk_summary.json` in an isolated scoring copy.

* **Software.** The pool builder read the existing pinned 5,112-issue inventory. It set aside 967 SWE-Gym rows with published evidence of task or grading defects. The sampler retains eligible candidates while native images and controls are prepared on demand. On the validated pytest fast path, required bug-fix tests run first and a confirmed required failure can end the trial. Other harnesses fall back to their native test lists. When both required test lists refer to the same pytest file, the command passes that file once and the verifier checks both lists of test IDs. Both sources use the [shared training test budget](SWE-RL.md#workers-and-limits) for controls and policy patches. The whole-case watchdog is 300 seconds. Containers have two CPUs, 4 GiB of memory and no external network access. A bootstrap timeout, invalid report or missing control invalidates the group. Completed identical patches can share a receipt if the task, fixture and patch still validate.
* **Support.** The customer gets the private instructions and the same approval/confirmation instructions as evaluation. The student sees the customer dialogue, policy and tools. Training adds native required-action matching for read-only tasks with an otherwise trivial end-state reward. Missing telecom reward bases use the provided state assertions. One empty-criteria task and four eval matches were excluded. Predicted DB states are replayed once against the cached gold result. Read-only state, broken transcript and customer-backend errors have distinct handling.
* **Research.** The active release uses native extractive questions and offline citation tasks with a binary terminal reward. PaSa is excluded because the official train shard requires additional access.
* **App.** Use a fresh episode directory for every rollout. The Python broker supports multiple API calls per cell, with 32 API calls and 90 seconds per cell by default. Files and DB state persist across cells. AWM passed a positive state-changing API control and all-task empty controls. Positive reachability of every generated AWM verifier has not been established.

Online citation rounds allow 20 student turns, 32,768 generated tokens per call and 200,000 cumulative input plus output tokens per episode. The budget check runs after each reply and deducts any cached prompt tokens reported by the server. A reply that crosses the budget ends the episode before its tool calls or answer are applied. A partially collected citation round resumes with the budget recorded by its saved trajectories. The calibration and difficulty screens below used their own generation caps.

When a rollout guest is warm and at least four distinct patches remain uncached for its issue, alternate patches go to a second isolated VM. The machine-wide slot lock caps active VMs at eight. If the second VM cannot obtain a slot, the first VM grades its share after its own queue. Every patch retains the same native controls, per-container limits and completion criteria.

The pinned pandas SQL fixture (`pandas-dev__pandas.95280573.func_pm_ctrl_shuffle__bvaujk44`) collects 1,522 native pytest items. Its grader selects every declared test, comprising 17 F2P and 606 P2P IDs, only after a paired comparison reproduces all 623 full-suite verdicts and their setup, call and teardown outcomes. The empty control failed 17 and passed 606 in 88.11 seconds. Gold passed all 623 in 78.00 seconds. A missing or ambiguous ID preserves full collection. Previously validated full-suite patch receipts remain usable. The pandas Gym fixture can also reuse its in-tree native extensions for newly added standalone diagnostic scripts when the source commit and imported binary match its pinned image.

The pinned pydicom grader serves 79 upstream test-data files offline after verifying their SHA-256 digests. In round zero, the downloader issue's original manifest required both the missing-file ID and the resolved filename for eleven parameterized tests. The gold patch passed pytest but matched only 48 of 59 F2P IDs. The issue was excluded from that update. For this exact training fixture, subsequent grading requires the concrete file variant of every pair, for a total of 48 F2P and 2,260 P2P tests. The effective list is shared by the pytest gate and the native scorer, and its digest binds both calibration and candidate receipts.

Six SWE tasks passed independent positive and negative controls on this server: five SWE-smith PrettyTable issues and one SWE-Gym Hydra issue. The Hydra fix passed its required F2P test and all 18 P2P tests. A warm same-issue batch returned 0, 1 and 1 for an empty patch and two copies of a fixing patch. Other eligible tasks require their own controls when drawn. One additional Textdistance issue reproduced the bug, but its fixing patch lacked complete test evidence under the existing limits and remains uncalibrated. These controls used known patches and CPU tests.

## Difficulty

The initial private sidecar at `private_record/phase1/mixed-rl/labels/difficulty.jsonl` joins to the original catalog by `id` and stores the origin of each annotation. Native AReaL levels covered 201 tasks at that stage. SWE-Gym measurements covered 201 original same-test issues evaluated by Qwen3.5-9B with eight attempts and an 80-tool-call budget. The 1,572 SWE-smith matches are SWE-adapted Qwen3.6-35B-A3B outcomes for retained graded patches. The Smith denominator excludes discarded and ungraded trajectories. The two sources measure different policies and budgets.

For the remaining 7,296 tasks, a local Gemma 4 31B IT classifier saw the task description, with private customer objectives and initial simulated faults where the public ticket was generic. It emitted a single constrained difficulty level at temperature zero with thinking disabled. These labels reflect a prompt-based estimate. No problem-solving rollout was needed to produce them. The source, model revision, rubric, coverage and file digests are in `labels/summary.json`. Public records take priority over an estimate, including cases where the record was discovered after the first labeling batch.

Public sources include [AReaL](https://huggingface.co/datasets/inclusionAI/AReaL-tau2-data), the [SWE-Gym audit](https://huggingface.co/datasets/Arist12/SWE-Gym-Verified), the [NanoSWE grading metadata](https://huggingface.co/datasets/nanoswe/swesmith-qwen3.6-35b-a3b) and the [SimScholar release](https://huggingface.co/datasets/trillionlabs/SimScholar-RL).

## Dataset refinement

The eight-seed screens used stock `google/gemma-4-E4B-it` at revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` with thinking enabled, temperature 1.0, top-p 1.0 and top-k disabled. Seeds were 42–49. For tasks with eight grades, 0–2 successes map to Hard, 3–5 to Medium and 6–7 to Easy. Eight successes trigger exclusion. Support applies these bands to the range its early-stopped screen can establish. Software uses the source and prompt-based labels described in [Difficulty](#difficulty).

### Software

The initial mixed-domain release contained 2,110 SWE-smith and 647 SWE-Gym issues. Fixture validation excluded 134 distinct SWE-smith issues. It flagged 122 issues whose reference patch paths overlap declared tests and 90 whose tests point into implementation files targeted by test removal. Seventy-eight issues appear in both sets, so this step left 2,623 issues.

A review of public all-pass results removed seven individually reviewed Easy issues, four SWE-Gym issues whose descriptions contain solutions, and 59 SWE-smith issues with single-line reference patches. Four more SWE-smith issues had confirmed gold-control timeouts at 240 seconds. The reviewed Faker fixture passed its extended control in 250.40 seconds and was also excluded from this pool. The release records the exclusion IDs and the control evidence. [Gold-control timeout audit](SWE-RL.md#reviewed-gold-control-timeouts)

### Support

The 1,977 AReaL τ² tasks used the native simulator and scorer. E4B had a 32,768-output-token cap per call. The frozen Gemma 4 12B IT customer used greedy decoding with a 4,096-output-token cap per call. Screening generally stopped at the first zero reward or ungraded episode. The current RL launcher and the τ² development evaluation allow 32,768 output tokens for each role. The counts below come from the earlier 4,096-token customer screen. [Training limits](OPRD100.md#inkling-e4b-run) · [Development evaluation configuration](../agents/support.py)

| Incoming difficulty | Screened | 8/8 excluded | Customer-length holds excluded |
|---|---:|---:|---:|
| Easy | 331 | 90 | 12 |
| Medium | 1,156 | 152 | 51 |
| Hard | 490 | 13 | 56 |
| **Total** | **1,977** | **255** | **119 (6.0% of screened)** |

For each task, the possible success count ran from its recorded successes to eight minus its recorded failures. A band was confirmed when the entire range fit one retained difficulty band. Of 1,722 tasks after the 8/8 exclusions, this confirmed 94 bands and changed 62 labels. After the 119 customer-length holds were removed, the final 1,603 tasks comprised 94 confirmed bands and 1,509 prior labels. Each retained row records the original label, the graded outcomes and the possible success interval.

### Research dataset calibration

The citation tasks start from a paper and use a compact corpus reconstructed from public SimScholar-SFT observations and pinned paper metadata. Search ranks titles and abstracts. The student can follow references, list sections, read an excerpt, and submit one short answer. The verifier requires an accepted short answer and a recorded read of a gold section for each required paper. The controller owns the answers and evidence labels. Candidate questions and papers undergo overlap checks against the full AgentHop release. The source builders retain real cited distractors and gold sections. Calibration uses these reconstructed fixtures, whose section coverage varies by paper.

Run `research_calibrate prepare` on the frozen fixture JSONL. Profile on each stock checkpoint with its native tokenizer and chat template over a local Gemma-compatible vLLM endpoint. The citation protocol uses thinking, temperature 1 with the full sampling vocabulary, and up to 20 calls of 6,144 generated tokens within a 12,288-token episode budget. E4B screenings use seeds 42–45, and shortlisted tasks get a second block with seeds 142–145. The same four initial seeds on 12B provide a reachability check. `research_calibrate select` saves calibration examples and decisions for inspection.

The retired E4B run drew four questions per round from eight calibration fixtures, six citation questions and two single-hop bridge questions. All eight carried a medium label from stock E4B success counts. E4B earned 33/64 grounded rewards and 12B earned 27/32 on that slice. The original general catalog contained 1,337 single-hop extractive and paper-ID questions.

### Research release with measured E4B difficulty

The Easy screen first excluded one SimScholar-RL single-hop question after eight native successes. The full screen then graded 944 two-hop citation and 31 single-hop extractive tasks. It obtained all 7,800 grades from eight seeds per task, including 54 reused episodes from the Easy screen. Citation rollouts allowed 6,144 output tokens per call and 12,288 per episode. Single-hop rollouts allowed 32,768 per call. Both used a 20-turn limit. The citation verifier required the exact short answer and the required evidence reads. The full screen excluded 63 two-hop questions with 8/8 native rewards.

| Source | Easy | Medium | Hard | Total |
|---|---:|---:|---:|---:|
| SimScholar-RL extractive | 1 | 5 | 25 | 31 |
| SimScholar-SFT two-hop citation | 92 | 139 | 650 | 881 |
| Total | 93 | 144 | 675 | 912 |

The upstream archive contains 3,604 candidates with 31B prompt-difficulty estimates. The citation sources supply questions, gold answers and observed public tool results. `research_citation_import` rebuilds compact corpora from observed references and answer-bearing target passages or abstracts. Forty-three earlier reviewed fixtures take precedence on duplicate IDs. The importer adds 901 distinct reconstructed fixtures. Source availability, held-out overlap, known ambiguity and unsupported answers limit admission. The current scorer handles extractive answers, so the 571 long-answer candidates stay in the labeled archive. CPU checks validate the citation path and reward controls. The original selection counts and hashes are in `selected-research.audit.json`.

### App

The original pool contained 3,199 App tasks. The Easy screen checked 800 tasks and stopped at the first native reward below one or a backend error. It excluded one AWM task after eight full rewards and an independent regrade. Fixture review repaired three AWM tasks with malformed timestamps or an incorrect active subscriber and recovered their missing grades. Three other AWM tasks were excluded for incompatible fixtures, leaving 3,195 tasks.

The Medium and Hard screen made 19,192 attempts across 2,399 tasks. Each run allowed 50 turns and 32,768 output tokens per call. The screen scored the final state at the turn cap. AWM used its binary verifier. TaskSync retained its fractional native grades, with an exact reward of one counted as a screening success. Among the 2,310 tasks with eight native grades, 20 scored 8/8 and were excluded. The other 2,290 were labeled 24 Easy, 150 Medium and 2,116 Hard. Saved terminal states supported an independent regrade.

The screen held out 89 tasks with 137 ungraded episodes. Fixture repairs followed by a new eight-seed evaluation restored 19 tasks to the pool. One other repaired task scored 8/8 and was excluded, and 69 tasks remained out awaiting repair. The current App catalog has 3,105 tasks. Its counts combine the measured labels with the prior Easy labels of surviving tasks from the early-stopping screen.

### Full App Easy and Support rescreen

The shared queue covers 796 surviving tasks from the original App Easy screen and 1,722 Support tasks. It includes the 119 historical Support customer-length holds and tasks whose earlier screens stopped after one zero reward. Published 8/8 exclusions and incompatible App fixtures stay outside the queue. Stock E4B uses thinking, temperature 1.0, top-p 1.0 and disabled top-k. Student and frozen greedy 12B customer calls both allow 32,768 output tokens.

From the shared checkout, prepare once and run the same worker command on each host. The default worker places the student on GPUs 0–2 and the customer on GPU 3. Every claimed task launches all outstanding seeds 42–49 concurrently. A task claim is an OS file lock on the shared filesystem. A process exit releases the claim, and a new worker can pick up missing seeds while keeping saved grades.

```bash
./competition/gemma12b/mixed_rl/run_e4b_relabel.sh prepare
./competition/gemma12b/mixed_rl/run_e4b_relabel.sh work
./competition/gemma12b/mixed_rl/run_e4b_relabel.sh report
```

The default queue is `private_record/phase1/mixed-rl/e4b-app-easy-support-full-p8/`. Use `work --attempt 2` to retry missing grades after reviewing the per-seed error receipts. The retry skips customer output-limit and model context-limit failures. A task needs at least six valid grades and a result for every seed that has no such limit failure. Tasks with three or more skipped seeds are excluded. A retry that still fails with a grading or infrastructure error also excludes the task. The report uses the valid grades as the denominator, with Hard at up to one third correct, Easy at two thirds or more, and Medium in between. It marks all-zero and all-success outcomes using their actual denominator. This queue produces `by-task.jsonl` and `summary.json`, plus the raw per-seed receipts.

The finished rescreen on December 7 classified all 2,518 tasks. It dropped 110 with full reward on every valid grade, 20 with too few valid grades, and one with an unresolved retry. Running `./competition/gemma12b/mixed_rl/run_e4b_relabel.sh publish` creates the no-SWE training release `2c54e317e57c5d0c293fc1b300e11853085b1367e8bcfd72f51b35ec66aecbe4`, which is the default for new no-SWE E4B runs. It incorporates the original App Medium and Hard measurements and the frozen Research and Math·Science measurements. The published Support scores use the valid 6–8 grades and retain a reason for each skipped seed. The `--exclude-zero-of-eight` option filters zero measured reward, including zero across six or seven valid Support grades. App TaskSync uses the sum of its native fractional rewards to identify all-zero rows.

### RL data pool v1.0

Version 1.0 identifies the full No-SWE catalog in immutable release `2c54e317e57c5d0c293fc1b300e11853085b1367e8bcfd72f51b35ec66aecbe4`. The Dory and Inkling E4B training runs sample v1.0 with `--exclude-zero-of-eight` enabled.

| Domain | Full catalog | Easy / Medium / Hard | With zero filter | Easy / Medium / Hard |
|---|---:|---:|---:|---:|
| Support | 1,592 | 236 / 260 / 1,096 | 823 | 236 / 260 / 327 |
| Research | 912 | 93 / 144 / 675 | 401 | 93 / 144 / 164 |
| App | 3,104 | 27 / 232 / 2,845 | 934 | 27 / 232 / 675 |
| Math·Science | 851 | 204 / 168 / 479 | 496 | 204 / 168 / 124 |
| **Total** | **6,459** | **560 / 804 / 5,095** | **2,654** | **560 / 804 / 1,290** |

### RL data pool v2.0

Version 2.0 is immutable No-SWE release `97ef1fe52d952a35fb2b2df8dc40f5b9e5548c4ec4dbc78e18f31fdaff206f83`. It replaces the v1.0 Math and Science labels with the 32K E4B screen and includes 962 screened QASPER and HotpotQA Research tasks. Both additions retain 0/8 rows in the catalog and exclude 8/8 rows. The new Research tasks use ordered answer spans and the required evidence reads from the same reference annotation. The release builder replays all 8,000 Research grades against the training scorer.

| Domain | Full catalog | Easy / Medium / Hard | With zero filter | Easy / Medium / Hard |
|---|---:|---:|---:|---:|
| Support | 1,592 | 236 / 260 / 1,096 | 823 | 236 / 260 / 327 |
| Research | 1,874 | 152 / 284 / 1,438 | 736 | 152 / 284 / 300 |
| App | 3,104 | 27 / 232 / 2,845 | 934 | 27 / 232 / 675 |
| Math | 733 | 272 / 176 / 285 | 569 | 272 / 176 / 121 |
| Science | 730 | 204 / 154 / 372 | 477 | 204 / 154 / 119 |
| **Total** | **8,033** | **891 / 1,106 / 6,036** | **3,539** | **891 / 1,106 / 1,542** |

The v2.0 launchers read the current release from `private_record/phase1/mixed-rl/rl-pool-v2.0.json` when starting a fresh run. To resume an older run, pass its `--run-dir`. The launcher uses the release in its first saved round. Pass a release SHA-256 explicitly to reproduce a specific data revision. Use `--exclude-zero-of-eight` or `--no-exclude-zero-of-eight` to choose the sampler.

### Native AppWorld and Sierra prescreen

The audited shortlist contains 90 official AppWorld train tasks and 386 Sierra τ² tasks. Both run eight seeds with stock E4B and the training sampler. Sierra uses the frozen greedy 12B customer and the official τ² verifier. AppWorld uses the Python ReAct environment and its official task tests. The worker retries transient grading failures, archives seed receipts, and publishes an immutable successor to v2.0 after the prescreen finishes. It advances the version record only after validating the measured routing scores and keeps the original release available by hash.

Run from the checkout root. Optional arguments name local tmux evaluation sessions to wait for before acquiring the four GPUs.

```bash
bash competition/gemma12b/mixed_rl/run_native_prescreen.sh
```

Progress, grading errors, and the published release record are stored under `private_record/phase1/mixed-rl/native-appworld-tau2-prescreen-97ef1fe5/e4b-screen/`.

### Math·Science

DeepScaleR supplied 600 Math candidates sampled without replacement with seed 42 from 1,379 eligible rows. Eligible tasks had self-contained prompts and integer answers from 0 through 999 confirmed by the source solution's final boxed answer. Duplicate, near-duplicate and held-out matches were excluded before sampling.

WebInstruct-verified supplied 600 Science candidates from its train split, with 200 each in biology, chemistry and physics. Sampling was stratified with seed 42 after checking answer formats, duplicate IDs or questions, answer leaks, external context and held-out overlap. The overlap audit covered the frozen panels, full local AIME 2026 and MMLU-Pro evaluation sets, and the WebInstruct test split. A Gemma 4 31B IT prompt-only classifier supplied the initial difficulty labels for both Math and Science.

The reviewed Science pilot excluded 11 questions after four correct responses each. The subsequent E4B screens used a 4,096-output-token cap and eight responses per problem. Math required the exact integer. Science accepted the exact choice letter or a numeric response within 1% of the reference. The scoring record also reports exact-only results for Science.

| Stage | Math | Science | Total |
|---|---:|---:|---:|
| Initial sample | 600 | 600 | 1,200 |
| Excluded after Science pilot | 0 | 11 | 11 |
| Excluded at 8/8 from prior Easy | 107 | 195 | 302 |
| Excluded at 8/8 from prior Medium and Hard | 32 | 2 | 34 |
| **Retained** | **461** | **392** | **853** |

The final candidate labels use all eight recorded scores per retained task. For Math the Easy, Medium and Hard counts are 88, 72 and 301. For Science the candidate counts are 116, 96 and 180. The E4B training release holds out two Hard Science prompts with missing diagrams, leaving 390 Science tasks. It uses the screened labels and gives each Math·Science rollout one student call of up to 32,768 generated tokens.

The [additional candidate archive](MATH-SCIENCE-ADDITIONAL-CANDIDATES.md) records 600 Math and 600 Science questions for later screening.

### Release evidence

The private root is `private_record/phase1/mixed-rl/`. The release's immutable manifest at `releases/<release>.manifest.json` records its source digests, overlap panels, exclusions and routing-label hash. `RouteLabels.load` verifies `releases/<release>.labels.json` against that manifest before sampling. Use the release hash in [Dataset snapshot](#dataset-snapshot) to recover the same RL rows from `releases/<release>.jsonl`. For Math·Science, join `candidates.jsonl` and `difficulty.jsonl` by task ID within the candidate directory and check their hashes against its summary.

| Stage | Private records relative to the mixed-domain root |
|---|---|
| Software | `software/swe-easy-public-all-pass-f5eda4713255.csv`, `software/gold-timeouts/`, and the release manifest |
| Support | `e4b-support-research-p8.tLSKf4/summary.json`, `e4b-support-medium-hard-p8.WBbn8n/summary.json`, and `e4b-support-medium-hard-p8.WBbn8n/support-relabel.json` |
| Research | `research/proposed-31b-difficulty/selected-research.audit.json` and `e4b-research-full-p8.ouvhI4/{plan,summary}.json` |
| App | `e4b-app-easy-p8.DYJ8HZ/summary.json`, `e4b-app-repair-p8.oBzx94/summary.json`, `e4b-app-medium-hard-p8.V5jkkG/{summary,regrade-summary}.json`, and `e4b-app-repair-p8.Bjohrh/report.json` |
| Math·Science | `proposed-math-science-31b-difficulty/{math-sampling-audit,science-sampling-audit,summary}.json`, `proposed-math-science-31b-difficulty/e4b-science-easy-pilot/review.json`, `e4b-easy-8-rollouts.Q7rDHn/summary.json`, and `e4b-medium-hard-8-rollouts.dQAGLg/summary.json` |

The final Math·Science candidate JSONL SHA-256 is `530adc7e7897f2b2ff52ad6c9ca8a8e6d2486e58c30a41371e54b1d9757ec54d`. The difficulty JSONL SHA-256 is `e89144593d3095ad4f2b40c06fd9ff1e86c08befedef6ba8fcfd78f8749365b1`.

## Student depth and filtering

Five-domain E4B rounds draw six distinct problems per domain and two extra problems at 32 problems per round, or three per domain and one extra at 16. The extra slots rotate through Software, Support, Research, App and Math·Science by round index. Over five rounds each domain supplies 32 or 16 problems, respectively. The four-domain recipe draws four problems per domain. Each draw samples uniformly within its domain's eligible set. Each problem receives eight independent trajectories on the same policy revision. Each rollout seed is bound to the catalog, policy, step and group. The OPRD round updater consumes local graded student receipts and applies one GRPO optimizer step to the routed Inkling student.

All eight trajectories for a problem use the same policy revision and forward depth. The scorer validates the served depth in the controller receipt. For the loss forward, batch trajectories with the same depth and pass that integer as `loop_num_passes` on the student. Both E4B OPRD launchers backpropagate through every executed pass. The standalone Dory 12B model defaults to last-pass backpropagation. [Model implementation and training modes](../looped/README.md)

For E4B, the private release score sheet records the mean of eight native rewards when available, Qwen's eight-attempt success rate for measured SWE-Gym tasks, and label midpoints of 0.125, 0.5 and 0.8125 for Hard, Medium and Easy on other tasks. It includes a catalog-wide quantile for inspection. Within each fresh draw, recompute the midpoint quantile `q` over the drawn problems, then compute `0.3q + 0.7u` with a uniform draw `u` keyed to the seed, round and task ID. Fill slots in ascending score order at depths three, two and one. A 32-problem E4B round uses six three-pass, six two-pass and 20 one-pass groups. A 16-problem E4B round uses three three-pass, three two-pass and ten one-pass groups. Four-domain 12B rounds rank the Hard, Medium and Easy labels and use two three-pass, two two-pass and twelve one-pass groups. Each problem uses its assigned depth for all eight samples.

New E4B runs apply `--exclude-zero-of-eight` before sampling. It excludes complete native screens with eight zero rewards and SWE-Gym public Qwen screens with at most two wins in eight attempts. Incomplete screens and SWE-smith remain eligible. Use `--no-exclude-zero-of-eight` for the full candidate pool. The draw manifest binds the score-sheet hash and filter state to replay.

The [fresh v6 reproduction](../reproduce/README.md#select-the-tasksync-schedule) sets `--tasksync-min-one-from-round 1`. The lower-level v6 launcher defaults to the original schedule of `--tasksync-min-one-from-round 19` when called directly. Rounds 1–18 retain any positive TaskSync score. Starting with round 19 (`round-18` on disk), a complete TaskSync screen must sum to at least 1 across its eight frozen E4B rewards. This leaves 28 of 128 previously eligible TaskSync problems and 875 App problems in v3.0. The rule only affects sampling with `--exclude-zero-of-eight`. Live grading still awards partial credit. Use `--tasksync-min-one-from-round 1` to start immediately or `0` to retain the original filter. Saved draws keep their recorded filter on retry.

With `--verified-swe-only`, each new E4B round refreshes the eligible SWE pool and samples issues without replacement within the SWE epoch. Newly verified issues join the current epoch. When the remaining issues cannot fill the SWE quota, the draw uses them first and fills the remaining slots from a new epoch without duplicating an issue in that round. Each round manifest records the SWE epoch and its used issues. An in-progress round resumes with its saved membership and score snapshot, even while verification workers update the active pool.

Admit groups with at least four graded rollouts and differing native task scores and training rewards. A grader error, inconclusive timeout or missing receipt leaves that individual rollout ungraded. For example, with four grades and four errors, center advantages over the four graded rewards and replay their sampled tokens. Three or fewer grades exclude a group from the update. The grader records the number of valid grades and the other outcomes as errors. The replay verifies the policy, task, forward depth, seed and token evidence for each admitted rollout. Groups without relative reward signal drop out at their original depth without replacement. `by_depth` records group counts, and the update is skipped when no groups survive. The GRPO step uses one update on the same policy's rollouts, asymmetric clipping 0.20/0.28, centering without standard-deviation normalization and a reference KL coefficient of zero. The OPRD teacher reference defines a gradient direction independently of the GRPO KL coefficient.

NVIDIA profiled eight one-pass responses per candidate before RLVR and retained intermediate mean rewards. It used four depths with 4:1:1:1 prompt quotas, difficulty weight 0.3, and a common depth for the 16 responses in a prompt group. [Dory section 4.2](https://arxiv.org/html/2611.03998v1#S4.SS2)

## Using a round

Run from the private repository root. The existing B200 environment can read the local pinned source datasets. On an installation without an active catalog, run `python -m competition.gemma12b.mixed_rl.pool build` with that interpreter to write a content-addressed JSONL release and publish its manifest. Each domain has a preparation script and private audit in the matching directory. Catalogs, receipts, papers, databases and all grading answers stay under gitignored `private_record/`.

```bash
base=private_record/phase1/mixed-rl
py=private_record/.venv-b200/bin/python
"$py" -m competition.gemma12b.mixed_rl.pool draw --step 0 --policy "$POLICY_REVISION" --output "$base/round-0.json" --actor-rows "$base/actor-0.jsonl"
"$py" -m competition.gemma12b.mixed_rl.prepare_round "$base/round-0.json"
```

To activate the 31B-labeled research selection, run the following command with the merged JSONL and its input audits staged under the gitignored dataset directory.

```bash
research="$base/research/proposed-31b-difficulty"
"$py" -m competition.gemma12b.mixed_rl.pool replace-research "$research/selected-research.jsonl" \
    --labels-directory "$research" --source-release a6458aa637b484ac562480e1283833938a6ffb2ff58e99c804b627831b32f4dd
```

The importer verifies the archive checksums, binds each label to the original task statement and source, validates its reward inputs, and checks the frozen evaluation panels again. It carries forward the other domain rows and their routing labels. Historical draws load their recorded release. The older calibration workflow accepts E4B success and attempt counts when no difficulty archive is supplied.

The actor file has one row per drawn problem with a text `prompt` and controller routing columns `id`, `domain`, `group`, `release` and `loop_num_passes`. These match Halo's `prompt_field` and `context_fields` convention. The episode environment owns the tool schema and system message. Supply the actual immutable policy revision when collecting training data. Fixture preparation checks the selected SWE issues on CPU and can pull sizable images on first use. The preflight records failing controls with their task IDs. The unprepared catalog and the live calibrated fixture set are distinct. Every model rollout receives only its public prompt and tool interface. The trainer's controller retains task records, answers, reference patches and local filesystem paths.

* Support exposes `support.orchestrator(row, student, customer, seed)` and the native simulator. Pass local served model names and URLs as pairs. App provides `start_app`, `app_program` and `grade_app`. Research uses `PaperSearch` for original rows and `CitationSearch` for calibrated rows. Software workers take the final diff from the OpenHands workspace and support same-issue batches.
* Each controller receipt carries `release`, `policy`, `step`, `id`, `group`, `index`, `seed`, the actual student worker's `loop_num_passes`, and `evidence`. Each valid trajectory supplies server-recorded `assistant_output_tokens` in its evidence. Software also supplies the `patch`. An already verified native receipt can also supply `report` and `patch_sha256`. Support uses a native `simulation`, research uses `final_answer` with `section_reads` on calibrated rows, and app uses the dedicated `episode_dir` and `final_answer`. Controller failures may set `infrastructure_error` instead.
* The grader defaults to eight CPU workers. It can consume receipts while rollouts finish. For a software issue, collection keeps the actor VM running through final patch grading. Each distinct patch is tested in a clean container inside that VM. On a resume with only saved trajectories, uncached patches share a newly started guest. For each group with relative reward signal, the output records the graded rollouts' raw rewards, training rewards and mean-centered advantages alongside any individual errors. The OPRD updater consumes the graded peers. A domain-wide grader outage pauses the update for a retry.

```bash
tau=private_record/phase1/agent-envs/tau2-venv/bin/python
"$tau" -m competition.gemma12b.mixed_rl.rewards "$base/round-0.json" "$base/receipts.jsonl" "$base/graded-0.json" --workers 8
```

## One on-policy GRPO update with OPRD

The selected 100-update recipe uses top-100 support, a decaying positive branch and a fixed zero negative branch. The general updater defaults below remain available for other experiments. [OPRD100 experiment](OPRD100.md)

Each student call replays its exact prompt and sampled token IDs at the assigned 1/2/3-pass depth. Each frozen scorer processes that exact token sequence once per call. At each student action, select the union of the sampled vocabulary ID and the student's top ten. Subtract reference logits from teacher logits on this support, mean-center over the unique IDs and divide by the L2 norm (floor 1e-8). Given the GRPO **ascent** gradient `g` on student logits, backpropagate the negative of `g + lambda * (g · d) * d` for minimization. Positive alignment receives the full configured strength. Opposing alignment ramps linearly from zero to that strength over the configured optimizer updates. Centering and branch signs follow the authors' released implementation. Equal teacher/reference scores give the ordinary GRPO gradient. [OPRD paper](https://arxiv.org/html/2609.08798v2#S2.SS2) · [Authors' reference implementation](https://github.com/raymin0223/on_policy_reverse_distillation/blob/5351073/oprd/geometry.py)

Pass a local teacher checkpoint and its reference from before the training stage being distilled through `--teacher` and `--reference`. For an RL-trained teacher the paired reference is normally its pre-RL checkpoint. Replacing it with another reference changes the measured direction. Both scorers must name the same token IDs as the student. The local Gemma 4 12B and 31B IT vocabularies passed the 262,144-column mapping check. Choosing these two sizes alone does not identify a teacher's pre-RL policy. One pair applies to the selected round. Set `--strength 0` for a verifier-only control without loading either frozen scorer.

For a fresh round, compute the policy identifier before drawing it:

```bash
student=private_record/models/looped-gemma-4-12B-it
py=private_record/.venv-b200/bin/python
module=competition.gemma12b.mixed_rl.oprd_update
export POLICY_REVISION=$("$py" -m "$module" revision "$student")
```

Use the round commands above. Start each student endpoint with its assigned depth and `HALO_OPRD_ROLLOUT=1` on the local `competition/gemma12b/looped/vllm_serve.sh` launcher. In each training request use the model name `${POLICY_REVISION}-p1`, `${POLICY_REVISION}-p2`, or `${POLICY_REVISION}-p3` for the assigned depth. The launcher derives that alias from its actual checkpoint and pass count and the replay reader checks the name returned by the engine. This mode selects vLLM's processed log probabilities and explicit request-time sampling parameters. For the 100-update recipe, enable thinking and send temperature 1.0, top-k -1 and top-p 1.0 explicitly, with no other logit processors, penalties or constrained decoding. On the student chat request set `logprobs=true`, `top_logprobs=0`, `return_token_ids=true` and `return_tokens_as_token_ids=true`. Keep the existing per-call generation cap. `support.run_support(..., logprobs_mode="processed_logprobs")` collects native evidence inside the support simulator. For other domain controllers, call `capture_student_turn(response, logprobs_mode="processed_logprobs", top_k=-1, top_p=1.0)` on each raw **student** response and include the resulting list in `evidence.student_turns` alongside its token counts and native verifier evidence. Teacher, customer and tool messages enter the prompt only. Scored evidence binds those turns by digest. Content-only historical receipts cannot reconstruct this training signal.

After grading, run the updater from the repository root with all three models accessible locally:

```bash
"$py" -m "$module" update --student "$student" --teacher "$TEACHER" --reference "$TEACHER_REFERENCE" \
    --round "$base/round-0.json" --graded "$base/graded-0.json" --receipts "$base/receipts.jsonl" \
    --output "$base/checkpoints/update-1" --lr "$LR" --strength 0.5 --warmup 45
```

The defaults put the student, teacher and reference on `cuda:0`, `cuda:1` and `cuda:2`. Reassign or stop resident rollout replicas to make room for the update. The student uses full loop backpropagation by default and activation checkpointing. The frozen heads project only selected columns and transfer up to eleven scores per position per model. The student projects at most `--chunk-tokens` active positions at once (default 128) and runs one backbone backward per student call. This local single-student update supports text-token trajectories. Maximum feasible prefix length depends on the attention backend and available GPU memory; there is no 256K throughput claim.

The loss uses the sampled behavior log probabilities, reproduces its temperature-one top-k/top-p normalization, clips the importance ratio at 0.80 and 1.28, and divides by all admitted assistant tokens. A token outside the replayed sampling support has ratio zero. Monitor `outside_sampling_support` and `clip_fraction` in the update report for engine/replay drift, particularly on truncated samplers. Zero-advantage calls within an admitted group count in the denominator and skip the model forwards. Grading excludes uniform/invalid groups before any scoring by the teacher. There is one Halo AdamWBF16 step per admitted round, with gradient norm clipped to 1. Each completed output contains the reloadable student, optimizer state and `oprd_update.json`; use that directory as the student for the next draw/serve/update cycle. An empty round produces no optimizer step or new checkpoint. Replace serving replicas with the saved student before generating the next round.

B200 controls matched the authors' gradient transform in BF16 and FP32 with maximum absolute error zero. On three measured positions per depth, sparse scores matched native full-head gathers exactly on the 12B Inkling (1/2/3 passes) and 31B IT. One real 3-pass thinking response provided eight sampled tokens; all eight were in the HF replay support, with a maximum absolute log-probability gap of 0.0265. A tiny 48-layer Inkling completed two CLI updates with distinct frozen teacher and reference models and restored all 914 optimizer step counters. These controls measure numerical and integration behavior. See `private_record/phase1/jobs/looped-gemma12b/oprd-behavior-replay.json` and `private_record/phase1/jobs/oprd-cli-bound-actor/results.json`.
