# AgentHop research evaluation

## Section lookup

`agents/research.py run`, `oprd_quick_eval.py` and [Dev v3.0 evaluation](../reproduce/EVALUATION.md) default to `--research-section-mode label`. The adapter tries the original lookup first. If it fails, a complete label such as `(A) Introduction` also works when the alias and exact title identify the same section of the requested paper. Trajectories retain the model's original arguments. The prompt, tool costs, budgets and answer grading stay the same.

Use `--research-section-mode strict` to reproduce the upstream lookup. Keep separate output directories and identify the mode when reporting results. The adapter records `section_mode` in the protocol and scores. Modified runs write `label-report.json`. Strict runs write `official-report.json`. The historical 64-question comparisons in `agent_eval.py`, `run_selected_evals.py` and `oprd_mean_eval.py` retain strict lookup.

## Original 64-question study

The development panel contains 32 single-target and 32 multi-target questions. Another 32 of each are reserved for the final comparison. The selection ranks source IDs deterministically with seed 42 and reserves the seed, gold-target, and bridge paper identifiers of each accepted question. The panels share zero such papers. Both use the authors' published corpus and citation graph.

The adapter calls the pinned upstream `run_sample` and `build_evaluation` functions. The agent receives the original direct prompt, its starting paper, question, choices, and seven tool schemas. It can navigate references, search and read paper sections, deliberate, and submit one A/B/C/D answer. The primary metric is correct submissions divided by all 64 questions. A budget or turn timeout counts as incorrect. The report also includes the share that called `submit_answer`, generated tokens, and the authors' retrieval and tool-use breakdown. An endpoint failure interrupts the run for repair and resumption. [Official harness and resource caps](https://github.com/JohnnyNLP/agenthop/tree/419407e1b06f95f6baa0a6d2c12da43fc53045c2#resource-caps) · [Pinned data](https://huggingface.co/datasets/nlpai-lab/agenthop/tree/24e7076425ead02de2f858d8963846dc981ef9e3)

| Scope | Settings |
| --- | --- |
| One model call | One sampled answer, seed 42, temperature 1.0, top-p 0.95, top-k 64, native thinking enabled, up to 32,768 new tokens including thinking. The base run served 262,144 context tokens per request. The recorded `served_context_tokens` comes from the local endpoint. |
| One question | Up to 20 agent turns and 30 tool points. The original harness checks a cumulative 200,000-token allowance after each response. The OpenAI-compatible backend excludes prompt tokens reported as cache reads from this allowance. |
| Panel and outputs | One episode per question, with 16 independent episodes in flight. The adapter writes per-item trajectories and the native breakdown in `official-report.json`. `scores.json` appears after all 64 tasks finish. |

## Training overlap audit

A normalized full-question comparison and a five-word-shingle Jaccard test at 0.8 both returned zero matches for the 128 reserved questions against all 90,447 HotpotQA fullwiki training questions, 28,299 ChartQA training questions, and 871 SimpleDeepSearcher source questions. These checks cover the pinned source questions. Translations, rewrites, shared scientific facts, future synthesized prompts, and pretraining require separate consideration. Recheck the final RL and mining manifests once they exist. [HotpotQA source](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/fullwiki) · [ChartQA source](https://github.com/vis-nlp/ChartQA/tree/044eabfc306abfe9340c5741f0093aefc5973d06/ChartQA%20Dataset/train)

## Reproducing the setup

The runner uses Python 3.12 and the OpenAI client for the local endpoint. From the repository root:

```bash
ENV=private_record/phase1/agent-envs/research
uv --no-config venv --python python3.12 "$ENV"
uv --no-config pip install --python "$ENV/bin/python" 'openai==2.15.0'
"$ENV/bin/python" competition/gemma12b/agents/research.py setup
private_record/.venv/bin/python competition/gemma12b/agents/research_overlap.py
```

Setup checks the SHA-256 of each harness module and the dataset, including the released section-recall annotations. The overlap audit stores counts under `private_record/phase1/agenthop-overlap.json`. With the local Gemma endpoint running and `HALO_EVAL_CHECKPOINT_SHA256` set to the served weights' digest, run the following from the same checkout. Substitute the checkpoint's served model name for `$MODEL` and use a distinct output directory for each set of weights.

```bash
"$ENV/bin/python" competition/gemma12b/agents/research.py run \
    --research-section-mode strict \
    --model "$MODEL" --workers 16 --base-url http://127.0.0.1:18760/v1 \
    --output private_record/phase1/runs/base-agents/research
```

If a request fails during an episode and the upstream harness proceeds to a native answer or budget termination, the adapter preserves that original graded trajectory and its error counters. A terminal endpoint error leaves that item pending while other episodes finish. Resuming with the same protocol reuses every saved completed item.

## 2026-12-03 base run

The original Gemma checkpoint scored 34/64 (53.125%), with 18/32 correct on single-target questions and 16/32 on multi-target questions. It submitted an answer on 54/64 (84.375%) and reached the official cumulative token limit on the other ten. The 64 graded trajectories contain 503,736 generated tokens. One submitted trajectory included a request timeout followed by the harness's own recovery. Its original answer was retained. Five in-flight items had no persisted trajectory when the first client exited and restarted with the same seed, question, and tool configuration. Each of the 64 task IDs contributed exactly one completed trajectory to the score. The upstream report, per-item traces, and adapter recovery record are under `private_record/phase1/runs/base-5shot-b200-extended.agents/research/`.

In the authors' full 1,011-question evaluation, Gemma 4 26B-A4B scored 23.6%. The authors report that 37.0% of its runs hit the token limit, 6.9% hit the turn limit and 0.3% exhausted the tool budget. Together these account for 44.2% of tasks ending without a submission. The corresponding rate for Gemma 4 31B was 2.5%, with 64.8% overall accuracy. Our 12B submitted on 54/64 tasks and answered 34/54 of those correctly (62.96%). Its 53.13% overall accuracy is a development-panel measurement. The authors' public code and dataset did not provide the larger models' per-item predictions for a comparison on these specific 64 IDs. [AgentHop, Table 2](https://arxiv.org/html/2609.34428v1#S4.T2) · [Authors' repository](https://github.com/JohnnyNLP/agenthop) · [Released dataset](https://huggingface.co/datasets/nlpai-lab/agenthop)
