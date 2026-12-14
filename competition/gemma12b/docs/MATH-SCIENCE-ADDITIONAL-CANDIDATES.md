# Additional Math and Science RL candidates

The private candidate archive contains 1,200 additional questions, 600 per domain. The first draw supplied 450 per domain, and the second added 150 per domain. These are source-filtered candidates with reference answers. E4B rollout scores and measured difficulty labels are pending. The current No-SWE training release is `2c54e317e57c5d0c293fc1b300e11853085b1367e8bcfd72f51b35ec66aecbe4`. The candidate files are stored separately from its release catalog.

| Domain and subject | Additional questions | Integer answers | Choice-letter answers | Decimal answers |
|---|---:|---:|---:|---:|
| Math · DeepScaleR | 600 | 600 | 0 | 0 |
| Science · Biology | 200 | 0 | 133 | 67 |
| Science · Chemistry | 200 | 0 | 22 | 178 |
| Science · Physics | 200 | 0 | 8 | 192 |
| **Total** | **1,200** | **600** | **163** | **437** |

## Selection

- Math uses the [pinned DeepScaleR train source](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset/tree/b6ae8c60f5c1f2b594e2140b91c49c9ad0949e29). The original prep verified the 40,315-row source and recovered all 1,379 eligible questions, with the same filter and holdout counts as the original audit. The prep required a self-contained question and an integer answer from 0 through 999 confirmed by the final boxed value in the source solution. Removing all 600 initially sampled IDs left 779 eligible Math questions. The extension sorted those rows by original row index, shuffled them with `random.Random(43)` and retained the first 450 distinct candidates.
- Science uses the [pinned WebInstruct-verified train source](https://huggingface.co/datasets/TIGER-Lab/WebInstruct-verified/tree/3e8a350b3a935d68fe70bdf379692500abc9ff51). The original prep recovered the same eligibility counts of 795 Biology, 9,822 Chemistry and 26,140 Physics questions. It applied the existing answer-format, subject, external-context, duplicate and holdout filters. Extending the original seed-42 draw to 400 per subject reproduced all original IDs and supplied 200 additional candidates per subject. Within each subject, the extension sorted these 200 by source ID, shuffled them with `random.Random(f"43:{subject}")` and retained the first 150 distinct candidates.
- The second Math draw removed the initial pool's 600 IDs and the first extension's 450 IDs. It sorted the remaining 329 eligible rows by original row index, shuffled them with `random.Random(44)` and retained 150. The second Science draw extended the seed-42 source draw to 450 per subject and verified that it contained all 400 earlier rows per subject. Removing the original 200 and first extension's 150 left 100 candidates per subject. It sorted these by source ID, shuffled them with `random.Random(f"44:{subject}")` and retained 50 per subject.
- Both additional draws matched stems against the entire original 1,200-question archive and against previously selected candidates, processing Math, Biology, Chemistry and Physics in that order. They used the existing `Panel.match` normalized exact match, five-word shingle Jaccard threshold of 0.8 and embedded-stem rule. The first draw skipped one Biology candidate. The final 1,200 IDs are unique and share zero IDs with either the original archive or the current No-SWE release.

Both source preps verified the pinned file digests and reproduced the original holdout audits. These cover the frozen competition panels, AIME 2026 and MMLU-Pro validation and test. The Science prep also checks the WebInstruct test split. The original archive used for membership was `proposed-math-science-31b-difficulty.before-e4b-prune/candidates.jsonl` with SHA-256 `41288aa4bf517a2355dc341b19177f26609f62e051d1379dae18051d99c9328e`.

## Files

Files use the existing candidate JSONL schema and are sorted by task ID. Each row includes its source revision, source ID, prompt and private reference answer.

| File | Rows | SHA-256 |
|---|---:|---|
| [math.jsonl](../../../private_record/phase1/mixed-rl/math-science-additional-candidates/math.jsonl) | 600 | `5e6f67b0b4e3ac383c04a71f587f052e7327a2fa772e3b548ecffc340332d56e` |
| [science.jsonl](../../../private_record/phase1/mixed-rl/math-science-additional-candidates/science.jsonl) | 600 | `33a7001918f9fddce78e5cf3f3596eb180340030c4f6c2dcbe1e2f31e3de93f2` |
