# Looped Gemma 4 12B IT

## Inkling-style checkpoint

This experiment converts the original multimodal `google/gemma-4-12B-it` at revision `43c9d014b231474fa7212dbb48a762566c2b255d`. The conversion verifies the pinned files in [sources.json](../sources.json), copies the original weight shard byte for byte, and writes the 47,738,880 reader parameters in a separate shard. The tokenizer and thinking chat template come from the same release.

| Physical layers (one-based) | Visits | State |
| --- | ---: | --- |
| 1–12 | 1 | Save the output as the anchor. |
| 13–24, 25–36 | 1, 2 or 3 | Each pass restarts from the anchor and reuses the same 24 layers. |
| 37–48 | 1 | Consume the output of the last pass. |

Each core block of 12 layers produces one message per token by summing its post-norm attention and feed-forward residual updates in FP32. From pass two onward, every core layer has two readers, one before the attention pre-norm and one before the MLP pre-norm. Each uses a learned query and a softmax over the preceding pass's two messages at the same token position. The sublayer's residual bypass retains its original input. This two-reader architecture adapts [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) to Gemma.

For sublayer input `u` and the selected message mixture `m`, each reader computes:

```text
z = down(concat(rms_norm(u), rms_norm(m)))
input_to_pre_norm = (1 - tanh(forget(z))) * u + tanh(gain(z)) * m
```

The query starts at zero, yielding equal message weights. The rank-64 down projection uses Xavier uniform initialization (seed 42). Both output projections and their biases start at zero. The initial core therefore computes the original function at every pass. Gain and forget receive gradients on the first backward. The query and down projection can start learning once an output projection opens.

## Convert, verify and serve

Run from the Halo repository root with the experiment's Gemma-capable Transformers environment. The local defaults store weights under `private_record/models/`. The conversion refuses to overwrite an existing checkpoint.

```bash
python competition/gemma12b/looped/convert.py
export PYTHONPATH="$PWD:$PWD/competition/gemma12b${PYTHONPATH:+:$PYTHONPATH}"
python competition/gemma12b/looped/verify.py \
    private_record/models/gemma-4-12B-it private_record/models/looped-gemma-4-12B-it \
    --output private_record/looped-parity.json
python competition/gemma12b/looped/run_tau.py
```

Halo's `auto_load_model(path, trust_remote_code=True)` loads the custom multimodal model. Call `model.set_loop_passes(1)`, `(2)` or `(3)` before forward or generation. The saved default is three. Start each new depth with a fresh cache. A forward visits 48, 72 or 96 decoder layers and uses that many independent KV slots. The model retains 48 physical layers at every depth.

The GPU verification compares full-vocabulary logits against stock Gemma for text and image prompts, including a cached prefill and three cached decode tokens. It counts actual layer calls, inspects each logical cache slot, and takes one in-memory optimizer step on the readers. The evaluation consumes the saved step-zero checkpoint.

The τ² runner uses the local single-GPU BF16 vLLM plugin, with one candidate replica per depth and one frozen original 12B IT customer on a fourth GPU. Each depth receives the same airline (10), retail (19) and telecom (19) tasks, one scored trial each. The candidate uses thinking, temperature 1.0, top-p 0.95, top-k 64, a 262,144-token context and a 32,768-token generation cap per call. The customer uses greedy decoding and the existing confirmation instructions. Reports include task outcomes and the unweighted mean of the three domain success rates. The private output directory is `private_record/phase1/runs/looped-gemma12b-step0-tau/`.

## What the B200 verification measured

The text and image prompts occupied 24 and 283 tokens. All 18 comparisons (three depths, two inputs, three forward modes) had a maximum absolute difference of zero against stock BF16 logits. In a separate reader-only, unclipped SGD probe on one next-token target (learning rate 2.5e-6), the gain-weight gradient norms ranged from 40.05 to 2,850.95 and the forget-weight norms from 2.50 to 41.74. Query and down-projection gradients were zero at initialization. On the second backward, all 48 query gradients and all 48 down-projection gradients were finite and nonzero. After the single update, the maximum absolute logit change was 0 at one pass, 38.25 at two and 39.625 at three. These are sensitivity measurements on one input. Training and evaluation metrics require their own runs.

BF16 cached decoding and full recomputation use different kernel shapes. After that update their maximum within-model logit differences were 0.578, 3.563 and 1.703 at the three depths. Rechecking the same updated parameters in FP32 reduced all three differences to at most 0.000503. The original and looped checkpoints were compared within each execution mode for the step-zero parity check. The machine-readable report is at `private_record/phase1/jobs/looped-gemma12b/hf-parity.json`.

A separate 1,371-token prompt crossed the 1,024-token sliding window. At the two-token decode boundary, each sliding cache held 1,023 keys and each global cache held 1,373. All three depths still matched stock prefill and cached decode logits exactly.

## Dory-style Gemma and backward depth

Both variants preserve Gemma's tokenizer, multimodal frontend and 12–24–12 split. The Dory adaptation introduces zero parameters. Write `x` for the token state after layer 12 and `F` for the original layers 13–36. The first pass is exactly `h = F(x)`. On each additional pass compute the following in FP32, cast the fused state to the input dtype, then apply `F` again.

```text
direction = unit(x) + unit(h)
core_input = norm(x) * unit(direction)
h = F(core_input)
```

Here `norm` is per-token L2 length and `unit` divides by that length with epsilon 1e-12. Layers 37–48 receive the raw final `h`. NVIDIA Dory uses nGPT with unit normalization before and after every recurrent invocation, injects the input anchor at each loop, and shares all recurrent weights. In particular, the original Dory first pass takes unit(2x) as input and passes unit(F(unit(2x))) to its output block when the loop count is one. Gemma's pretrained residual stream carries a varying magnitude. A native first pass and anchor-scaled later inputs retain the original one-pass Gemma function while enabling directional refinement on later passes. This checkpoint uses independent KV histories at each depth. [Dory §§3.2–3.3](https://arxiv.org/html/2611.03998v1#S3.SS2)

```bash
python competition/gemma12b/looped/convert.py --variant dory
python competition/gemma12b/looped/verify.py \
    private_record/models/gemma-4-12B-it private_record/models/dory-gemma-4-12B-it \
    --output private_record/dory-parity.json
```

Use `loop_num_passes=k` for the selected group's forward depth. `loop_backprop_passes=0` tracks every pass; positive values track that many final shared-core invocations, up to `k`. Input and output blocks remain trainable. The settings can be passed per call, or persisted through `set_loop_passes(k)` and `set_loop_backprop_passes(n)`. Reuse a cache only with its original forward depth.

```python
# batch contains a single student depth, with student-only loss masking.
k = graded_group["loop_num_passes"]
output = model(**batch, loop_num_passes=k, use_cache=False)
# The GRPO or distillation objective consumes this depth's logits.
```

Inkling defaults to full backpropagation so the final loss can teach earlier passes what to write once the readers' gains open. The last-two option preserves the pass-2-to-pass-3 message gradient in a three-pass forward. With last-pass-only, the last reader still learns to use the preceding messages and its parameters are shared, but the loss has no derivative through the earlier invocation that produced them. At the zero-gain initialization even full backpropagation cannot carry a nonzero gradient along a closed message path. Dory defaults to last-pass-only; injecting the live prefix anchor into the final pass preserves a direct gradient to the first 12 layers. NVIDIA describes depth-one truncation in pretraining and SFT. [Dory §§3.3 and 4.1](https://arxiv.org/html/2611.03998v1#S3.SS3)

On a B200, the converted Dory-style 12B checkpoint matched the original BF16 full-vocabulary logits exactly at one pass on both the text and image inputs, across uncached forward, cached prefill and cached decode. Two and three passes produced different logits. In a three-pass text backward probe, the traced core visits were `[off, off, on]`, `[off, on, on]` and `[on, on, on]` for budgets 1, 2 and 0. All three gave identical forward logits and nonzero gradients in the prefix, core and suffix. The private report is `private_record/phase1/jobs/looped-gemma12b/dory-hf-parity.json`. No optimizer step was applied to either saved checkpoint.

### Serving precision at initialization

Within native vLLM BF16, stock and Dory one-pass agreed on 24/24 generated tokens and all 120 returned top-five log probabilities across three thinking chats. For the same 24 token histories, native vLLM BF16 generation and Hugging Face BF16 full-sequence replay chose the same next token on 24/24, 6/24 and 4/24 positions at depths one, two and three. These are numerical controls on the untrained recurrence. They do not measure task accuracy.

Even within Hugging Face, BF16 cached decoding and full replay agreed on 24/24, 12/24 and 5/24 positions. In FP32 with SDPA and highest matmul precision, they agreed on 24/24 at every depth. The maximum absolute difference in the sampled token's log probability in FP32 was 0.000004, 0.00594 and 0.1064, respectively. When individual layers received identical BF16 inputs in both engines, the minimum last-token output cosine similarity was 0.999987 on the traced chat. Small differences accumulate across untrained recurrent passes.

Use the same HF FP32 configuration on both sides for initial multi-pass Dory numerical experiments. Compare rollout and trainer sampled-token log probabilities on representative sequences before any on-policy run. The BF16 vLLM actor and HF trainer pair has a substantial discrepancy at depths two and three. The private measurements are in `private_record/phase1/jobs/dory-vllm/`, including `hf_precision_probe.json`, `matched-input-errors.json` and `trace-bf16-compare.json`.
