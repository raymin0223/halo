# Inkling Gemma v6 training data and evaluation split

The training catalog holds 7,058 tasks. Fresh v6 training draws from 2,547 of them. The original run began with 2,647 eligible tasks. The separate Dev v3.0 panel contains **214 tasks**. A task can produce multiple episodes, so task counts, episode counts and optimizer updates measure different things.

## Reproduce the counts

After a full [dataset restore](dataset.py), run these commands from the repository root. The audit uses the Python standard library and local files on CPU. It makes no network requests and starts no model servers.

```bash
python -m competition.gemma12b.reproduce.audit_data
python -m competition.gemma12b.reproduce.audit_data --ids --rounds 10
python -m competition.gemma12b.reproduce.audit_data --fixtures
```

The [audit](audit_data.py) verifies the catalog and sidecars, recomputes routing scores from the per-seed grades, checks the panel digest and prints JSON. The default simulates the first 43 draws. Use `--rounds N` to inspect a shorter run. `--ids` adds the exact ordered development IDs to each domain's report. Keep this output with the local evaluation data. The optional `--fixtures` check needs the upstream data described [below](#check-train-and-evaluation-overlap). A checksum failure, missing required input or overlap gives a nonzero exit status.

| Artifact | SHA-256 |
|---|---|
| Training catalog v3.0 | `c4112b91041ca21f66a366b02352d47d028614522ad3904dbe3444ac1a52973a` |
| Difficulty labels | `48230768aee492a362a9aa14c0800783369c00deb088b2a52c3d386fc4d17785` |
| Routing scores and provenance | `33366a9e1caad54dacc181a1069a21faaf32703c4b08b5ab43b1498cdae04860` |
| Dev v3.0 | `25bbf415990895a0bf8d54188e12ee0937db834ef4750b1639b0e7387303df2f` |

The [v3 builder](../mixed_rl/v3_release.py) selects Support, Research and App from the final v2 training release `8083d2942c3453bdfbdcf59717dd792ff72a20977b227de1bd8e9ef8599c706c`. It preserves their labels, scores and exclusion flags. The v6 training run uses no SWE, mathematics or science groups. Restoring the frozen release avoids rerunning historical screens or reconstructing their intermediate queues.

## Training sources

Each link identifies the revision used to prepare the tasks. The Excluded column counts each rejected row once under the fresh training settings. The last three columns describe eligible rows only.

| Domain | Source | Catalog | Excluded | Eligible | Easy | Medium | Hard |
|---|---|---:|---:|---:|---:|---:|---:|
| Support | [AReaL τ² RL training data](https://huggingface.co/datasets/inclusionAI/AReaL-tau2-data/tree/86971dc03da6e7c1a7933295e05b84aab8215386) | 1,592 | 769 | 823 | 236 | 260 | 327 |
| Support | [Sierra τ²](https://github.com/sierra-research/tau2-bench/tree/0ed2fd8d830a20657d89ae9c2efcc94838aa7129) | 398 | 285 | 113 | 24 | 26 | 63 |
| Research | [SimScholar-SFT](https://huggingface.co/datasets/trillionlabs/SimScholar-SFT/tree/db65ed940ae56b94ed5dc3f26a8c1d8506f2d4d9) | 881 | 496 | 385 | 92 | 139 | 154 |
| Research | [SimScholar-RL](https://huggingface.co/datasets/trillionlabs/SimScholar-RL/tree/571ff9c696d33de9ebb85b656e9e584295da8368) | 31 | 15 | 16 | 1 | 5 | 10 |
| Research | [QASPER](https://huggingface.co/datasets/allenai/qasper/tree/fdc9d8214fbab5dd782958601db4d678e6934a54) | 498 | 422 | 76 | 3 | 20 | 53 |
| Research | [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab) | 464 | 205 | 259 | 56 | 120 | 83 |
| App | [Snowflake AgentWorldModel-1K](https://huggingface.co/datasets/Snowflake/AgentWorldModel-1K/tree/dde80a0283fe781bdc51656bce57063dc5650213) | 2,973 | 2,167 | 806 | 27 | 232 | 547 |
| App | [ProgAgent TaskSync](https://github.com/hkust-nlp/ProgAgent/tree/12dcff7fc16494b35142e16e790ac535b8f0de30/task-sync/environments/standard) | 131 | 103 | 28 | 0 | 0 | 28 |
| App | [AppWorld train](https://github.com/StonyBrookNLP/appworld/tree/66ad8099e12188ece0d3fe45e661dbc01880813b) | 90 | 49 | 41 | 0 | 14 | 27 |
| **Total** | | **7,058** | **4,511** | **2,547** | **439** | **816** | **1,292** |

- **Support.** [The training environment](../mixed_rl/support.py) uses AReaL task records and database snapshots or Sierra's native tasks. Sierra contributes 119 train tasks and 279 additional Telecom tasks from the full split after removing train and test IDs. The [Telecom extension](../mixed_rl/telecom_prescreen.py) adds only new eligible tasks. A frozen [Gemma 4 12B IT](https://huggingface.co/google/gemma-4-12B-it/tree/43c9d014b231474fa7212dbb48a762566c2b255d) plays the customer. The policy sees the dialogue, tools and service rules. The simulator retains the customer objective.
- **Research.** The [citation importer](../mixed_rl/research_citation_import.py) reconstructs two-hop environments from SimScholar-SFT tool observations. The verifier checks short answers and the required section reads. Single-hop SimScholar-RL questions use a local paper index and extractive matching. The [index builder](../mixed_rl/research_prepare.py) uses [arXiv metadata](https://huggingface.co/datasets/dx2102/arxiv-semantic-scholar/tree/886ea62c5f7fe51d2373c6ba6e760f0c5f592ef2) and [Semantic Scholar metadata](https://huggingface.co/datasets/zhongshsh/s2ag-2026-11-10-cs-v2/tree/57683bfa8264e21d6f31f921295603c1a6e94347). [QASPER and HotpotQA](../mixed_rl/v2_release.py) use training examples with extractive spans and evidence. The [scorer](../mixed_rl/research.py) requires the answer and evidence to match the same annotation.
- **App.** [Preparation](../mixed_rl/app_prepare.py) builds local environments and databases. [AWM and TaskSync](../mixed_rl/app_reward.py) use binary and fractional grades, respectively. [AppWorld](../mixed_rl/appworld_native.py) uses the official train tasks and test assertions with package `0.1.3.post1` and data bundle `0.1.0`. The [packager](dataset.py) keeps AppWorld content and the dev panel in encrypted bundles. Keep decrypted tasks and logs out of public artifacts.

## From eight screening attempts to an eligible task

Every retained row has a measured screen from stock [Gemma 4 E4B IT](https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c). The screens used seeds 42–49, thinking enabled, temperature 1, top-p 1 and top-k disabled. The [historical screens](../docs/MIXED-RL.md) used different tool and token budgets by task family. The [31B prompt estimates](../mixed_rl/difficulty.py) and upstream success flags helped organize earlier work. All v3 routing scores come from E4B outcomes. During training, the frozen [Gemma 4 31B IT teacher](teacher_source.json) scores student prefixes for distillation.

1. Filter before building the catalog. Screening removes tasks with full reward on every graded attempt, including 8/8. Examples include 63 of 944 two-hop citation tasks and 38 of 1,000 QASPER and HotpotQA candidates. The [Support rescreen](../mixed_rl/e4b_relabel.py) and [native screen](../mixed_rl/native_prescreen.py) also remove all-success 6/6 and 7/7 rows and tasks with too few valid grades. These removals precede the 7,058-row catalog. The release contains the retained outcomes, so its histogram cannot reconstruct every historical rejection.
2. Count valid grades. The final catalog has 6,817 tasks with eight grades, 183 with seven and 58 with six. Only Support allows fewer than eight. Of 299 skipped attempts, 297 hit the customer output cap and two exceeded context. The retained Support screens used a 32,768-token customer cap. The v6 training and dev customer cap is 8,192.
3. Assign a label. [Difficulty](../mixed_rl/routing.py) uses full successes divided by valid grades. A rate at most one third is Hard, at least two thirds is Easy, and the interval between is Medium. With eight valid grades, 0–2 successes mean Hard, 3–5 mean Medium and 6–7 mean Easy.
4. Apply the zero-reward filter. [Routing](../mixed_rl/routing_scores.py) uses the mean native reward. With `--exclude-zero-of-eight`, the zero-mean rule excludes 4,411 rows, including 0/6 and 0/7. The release has 4,539 rows with no full successes. The 128-row difference comes from TaskSync partial grades.
5. Apply the TaskSync threshold. Under the fresh recipe, a TaskSync task needs a sum of at least 1 across its eight recorded E4B rewards. The [sampler](../mixed_rl/pool.py) uses this threshold only when the zero filter is enabled. Online grades retain their fractional values.

| Valid grades | 0 wins | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 4,390 | 735 | 477 | 323 | 294 | 177 | 217 | 204 | 0 |
| 7 | 111 | 32 | 10 | 7 | 9 | 10 | 4 | 0 | — |
| 6 | 38 | 5 | 5 | 6 | 4 | 0 | 0 | — | — |

### TaskSync in fresh training and the original run

All 131 TaskSync tasks had zero exact successes in the screen. The sampler checks `math.fsum(reward_by_seed.values())` before drawing the 32 tasks. A total of exactly 1 qualifies. Eight rewards of 0.125 also qualify. The sum measures accumulated partial credit. It makes no demand for a perfect attempt.

| Sum over eight frozen grades | Tasks | Original rounds 1–18 | Fresh training from round 1 |
|---|---:|---|---|
| 0 | 3 | Exclude | Exclude |
| Greater than 0 and less than 1 | 100 | Keep | Exclude |
| Exactly 1 | 2 | Keep | Keep |
| Greater than 1 | 26 | Keep | Keep |
| Eligible TaskSync / App / all domains | | 128 / 975 / 2,647 | 28 / 875 / 2,547 |

The original run used the positive-reward filter in rounds 1–18. The 18 saved draws contain 29 TaskSync groups. Of those, 23 scored below 1 in the screen, including 19 assigned to two passes. The first draw with the stricter filter was **round 19** (directory `round-18`, zero-based), after the trainer committed update 18. At 01:10:38 KST on December 14, 2026, the saved manifest recorded `tasksync_min_one_from_round=19`. That batch included one TaskSync task with 1.95 cumulative points at depth one. Replaying its draw under the previous rule selects a different TaskSync task with 0.20 points at depth two. A round and a completed optimizer update have separate counters. The threshold affects future draws and leaves the frozen catalog, routing scores and previous checkpoints intact.

The [reproduction launcher](train.sh) explicitly requests `--tasksync-min-one-from-round 1` for fresh training. Use `--historical` to reconstruct the original schedule with the boundary at round 19. The two recipes draw different prompts from the start. Attribute any measured checkpoint to the schedule that produced it.

Run the following audit on the original run directory or a historical replay. It checks each saved manifest, all actor inputs and the hashes in existing checkpoint history. The field `first_observed_strict_round` stays null until a saved draw records the filter. The separate field `first_completed_strict_update` stays null until an optimizer update using it completes.

```bash
python3.12 -m competition.gemma12b.reproduce.audit_data --historical --run-dir "$RUN_DIR"
```

For a fresh rerun, omit `--historical`. In both reports, `frozen_catalog` preserves the original release counts, `before_threshold` describes the earlier pool, and `screen` gives the eligible counts once the new threshold applies. The rollout tail cutoff is a separate, time-based decision after sampling. In the original first 18 rounds, the cutoff left 27 episodes ungraded. Of those, 20 came from TaskSync tasks below the new threshold, five from other TaskSync tasks and two from AppWorld. These are rollout counts. The saved record does not establish how long their replacement tasks would have taken.

### Earlier screening cohorts

These figures describe upstream selection recorded in the parent releases. The CPU audit starts with the retained v3 catalog. It cannot remeasure excluded tasks.

| Cohort | Input and treatment of perfect scores | Retained in v3 |
|---|---|---:|
| AReaL | Of 1,977 tasks, 255 passed 8/8 in the first screen. The rescreen of 1,722 dropped another 104 at 8/8, four at 7/7, one at 6/6, and 21 with insufficient or unresolved grades. | 1,592 |
| Sierra | The native screen kept 354 of 386 after dropping 27 at 8/8, four at 7/7 and one with insufficient grades. The Telecom extension added 44 eligible tasks across two publications. | 398 |
| SimScholar | The screens removed one single-hop task and 63 two-hop tasks at 8/8. | 912 |
| QASPER and HotpotQA | The [v2 screen](../mixed_rl/v2_release.py) removed 38 of 1,000 at 8/8. | 962 |
| AWM and TaskSync | Of 3,199 tasks, 23 passed 8/8 across the initial, repaired and repeated screens. Another 72 had incompatible or unresolved fixtures. | 3,104 |
| AppWorld | The native screen graded all 90 train tasks eight times. None passed 8/8. | 90 |

## Reproduce the v6 draw

The [v6 recipe](train.sh) uses the [sampler](../mixed_rl/pool.py) to draw 32 tasks per round with seed 42. It samples without replacement within each domain and round. A task may recur in later rounds. The domain receiving ten slots rotates through App, Research and Support. The other two each receive eleven.

The [router](../mixed_rl/routing.py) ranks the current 32 tasks together by measured reward. For each task, `q = (count below + 0.5 × count tied) / 32`. A seeded hash of the run seed, round index, task ID and the original routing salt gives a uniform value `u`. Sort by `0.2 × q + 0.7 × u` ascending, breaking ties by task ID. The first 20 tasks get two passes and the remaining 12 get one. Each task has eight fresh rollout attempts at its assigned depth. The group and rollout seeds include the policy identity. Screening seeds and training rollout seeds serve separate purposes.

| 43-round simulation | Easy | Medium | Hard | Total |
|---|---:|---:|---:|---:|
| Fresh, one pass | 124 | 183 | 209 | 516 |
| Fresh, two passes | 115 | 256 | 489 | 860 |
| Historical schedule, one pass | 123 | 184 | 209 | 516 |
| Historical schedule, two passes | 114 | 250 | 496 | 860 |

In 1,376 planned draws, the fresh schedule covers 1,059 distinct tasks with 14 TaskSync groups. The historical schedule covers 1,069 distinct tasks with 39 TaskSync groups. The simulation reproduces task IDs and depths with a placeholder policy. It makes no claim about completed training, generated tokens or grades. During training, [the grader](../mixed_rl/rewards.py) requires at least four graded rollouts with variation in both native and training rewards for a group to contribute an update.

## Dev v3.0 selection

[Dev v3.0](../dev_dataset.py) preserves the three agent subsets of Dev v2.0 in their original order. The selector ranks candidate keys by SHA-256 of `43/dev-v2.0/<key>` within each stratum. The selection seed stays fixed across evaluation repeats. The [evaluation runner](evaluate_v6.py) defaults to matched trial seeds 42, 43 and 44. Scores describe the selected development subsets.

| Benchmark | Selected IDs | Selection and evaluation |
|---|---:|---|
| [τ²](../agents/support.py) | 55 | Sierra base split, 10 airline, 23 retail and 22 telecom. Exclude reserved customer requests and objectives. The frozen panel records v5. New runs use support prompt v6. |
| [AgentHop](https://huggingface.co/datasets/nlpai-lab/agenthop/tree/24e7076425ead02de2f858d8963846dc981ef9e3) | 101 | 57 single-target and 44 multi-target with recall annotations. Exclude evidence shared with the reserved panel. Use the [upstream harness](https://github.com/JohnnyNLP/agenthop/tree/419407e1b06f95f6baa0a6d2c12da43fc53045c2) with a 30-point tool budget. |
| [AppWorld](../agents/app.py) | 58 | 17 test-normal and 41 test-challenge tasks from 20 scenarios. Select scenarios before taking tasks. Cap assistant output at 80,000 tokens per episode. |

Each domain's `ids_sha256` hashes the ordered JSON array of IDs encoded as compact UTF-8. The released panel fixes these IDs independently of the model being scored.

## Check train and evaluation overlap

The original dev selection recorded an earlier training release beginning `2c72ecdd`. The audit checks the **full current catalog**, including zero-reward rows, against the frozen dev IDs. It compares Sierra task parents within each domain, AppWorld scenario prefixes and AgentHop seed paper IDs against primary SimScholar papers.

For `--fixtures`, use the [full runtime setup](RUNTIME.md) to stage the pinned τ², AReaL, AgentHop and AppWorld assets first. This mode also checks the following.

- **Support** compares normalized requests, action signatures, state mutations, Telecom fault signatures and parent IDs across both training sources. The request test includes five-word shingles at Jaccard similarity 0.8 or higher.
- **Research** compares AgentHop questions against training prompts and overlap text with the [catalog matcher](../mixed_rl/pool.py). It checks seed, target and bridge IDs against primary SimScholar paper IDs and available QASPER and SimScholar-RL arXiv IDs.
- **App** compares the selected AppWorld instructions against all training app prompts using normalized equality and word-trigram Jaccard similarity of at least 0.8.

All eight checks returned zero matches on the pinned inputs. The tests cover specific identifiers and text patterns. They cannot rule out every semantic paraphrase, shared distractor or overlap in a model's pretraining data.
