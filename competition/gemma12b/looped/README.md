# Looped Gemma 4

The [E4B section](#gemma-4-e4b-it) covers the agent experiments, including [v5](#inkling-architecture-v50) and [v6](#inkling-architecture-v60). The first section describes the earlier 12B checkpoint.

## Inkling-style checkpoint

This experiment converts the original multimodal `google/gemma-4-12B-it` at revision `43c9d014b231474fa7212dbb48a762566c2b255d`. The conversion verifies the pinned files in [sources.json](../sources.json), copies the original weight shard byte for byte, and writes 91,499,520 reader parameters in a separate shard for the default split-QKV layout. The tokenizer and thinking chat template come from the same release.

| Physical layers (one-based) | Visits | State |
| --- | ---: | --- |
| 1–12 | 1 | Save the output as the anchor. |
| 13–24, 25–36 | 1, 2 or 3 | Each pass restarts from the anchor and reuses the same 24 layers. |
| 37–48 | 1 | Consume the output of the last pass. |

Each core block of 12 layers produces one message per token by summing its post-norm attention and feed-forward residual updates in FP32. From pass two onward, the 20 sliding-attention layers each have independent Q, K, V and MLP readers. The four global-attention layers each have Q, shared KV and MLP readers. The global KV stream runs the original K projection once and feeds its raw output to the separate native K and V normalizations. The 92 readers share weights across visits to the same physical layer. Each learns a token-local query over the previous pass's two messages. The sublayer's residual bypass retains its original input. The earlier shared-attention layout has 48 readers and is available with `--reader-layout shared`. [Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/)

The training path batches the attention reader projections over a stream dimension and retains autograd through all streams. The vLLM plugin batches the scoring, RMS normalization and controller operations on the B200. It uses the original packed QKV weights for pass one. In later sliding passes it computes Q from its stream and batches the equal-width K and V projections across their own input streams. Later global passes use one projection each for Q and KV. The MLP reader runs after the attention residual. The paged attention operator and its per-visit KV slots retain the native Gemma layout.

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
    private_record/models/gemma-4-12B-it private_record/models/looped-gemma-4-12B-it-split-qkv \
    --output private_record/looped-parity.json
python competition/gemma12b/looped/run_tau.py --checkpoint private_record/models/looped-gemma-4-12B-it-split-qkv \
    --output private_record/phase1/runs/looped-gemma12b-split-qkv-step0-tau
```

Halo's `auto_load_model(path, trust_remote_code=True)` loads the custom multimodal model. Call `model.set_loop_passes(1)`, `(2)` or `(3)` before forward or generation. The saved default is three. Start each new depth with a fresh cache. A forward visits 48, 72 or 96 decoder layers and uses that many independent KV slots. The model retains 48 physical layers at every depth.

The GPU verification compares full-vocabulary logits against stock Gemma for text and image prompts, including a cached prefill and three cached decode tokens. It counts actual layer calls, inspects each logical cache slot, and takes one in-memory optimizer step on the readers. The evaluation consumes the saved step-zero checkpoint.

The τ² runner uses the local single-GPU BF16 vLLM plugin, with one candidate replica per depth and one frozen original 12B IT customer on a fourth GPU. Each depth receives the same airline (10), retail (19) and telecom (19) tasks, one scored trial each. The candidate uses thinking, temperature 1.0, top-p 0.95, top-k 64, a 262,144-token context and a 32,768-token generation cap per call. The customer uses greedy decoding and the existing confirmation instructions. Reports include task outcomes and the unweighted mean of the three domain success rates. The command above writes to `private_record/phase1/runs/looped-gemma12b-split-qkv-step0-tau/`. Historical shared-reader scores are under `private_record/phase1/runs/looped-gemma12b-step0-tau/`.

## Split-reader B200 validation

The BF16 Hugging Face model matched the original 12B IT logits exactly in 18 step-zero comparisons: one, two and three passes on text and image inputs, each with full forward, cached prefill and cached decode. A reader-only gradient probe opened all gain and forget heads on its first training step. The next backward produced gradients in every stream's query and down projection. Separate tests cover stream-specific projection inputs, tied global K/V, full backward, save and reload. The detailed HF results are in `private_record/phase1/jobs/looped-gemma12b/split-qkv-hf-parity.json`.

On one B200, a 3-pass local BF16 vLLM 0.26.0 server completed 16 concurrent prompts with 64 greedy output tokens each. Both layouts used the same GPU, a 512-token test context, eager execution, one warmup request batch and three timed batches using the same prompts. Median aggregate generation throughput was 274.3 tokens/s for shared attention readers and 304.3 tokens/s for split readers. For a 16-token layer input, packed versus sequential split-reader and projection time was 0.236 versus 0.652 ms for sliding attention and 0.218 versus 0.441 ms for global attention. The two measurements cover different workloads. Long-context agent throughput and task scores require separate evaluation. End-to-end timings are in `private_record/phase1/jobs/split-qkv/{shared3-bench,split3-bench}.json`.

One three-pass, reader-only AdamW update at LR 1e-6 on the full 12B model provided an early check of rollout and trainer probabilities. For 16 sampled vLLM actions on one prompt, HF replay gave a mean absolute log-probability difference of 0.0069 and a maximum of 0.0868. All 16 policy ratios were within the configured [0.80, 1.28] clipping range. The training launcher explicitly enables the full vocabulary. The measurement is in `private_record/phase1/jobs/split-qkv/early-replay.json`.

Larger gates can amplify BF16 implementation differences across repeated passes. With strong synthetic perturbations to every reader, the three-pass vLLM and HF greedy continuations diverged, and the maximum forced-action log-probability difference reached 25.21. A sequential vLLM reader implementation also diverged from HF. On identical layer inputs the batched versus sequential readers and sliding K/V projections had relative RMS differences below 0.0003 in this probe. Compare rollout and trainer action probabilities again at trained checkpoints. The stress reports are in `private_record/phase1/jobs/split-qkv-serving/`.

## Earlier shared-reader B200 verification

The text and image prompts occupied 24 and 283 tokens. All 18 comparisons (three depths, two inputs, three forward modes) had a maximum absolute difference of zero against stock BF16 logits. In a separate reader-only, unclipped SGD probe on one next-token target (learning rate 2.5e-6), the gain-weight gradient norms ranged from 40.05 to 2,850.95 and the forget-weight norms from 2.50 to 41.74. Query and down-projection gradients were zero at initialization. On the second backward, all 48 query gradients and all 48 down-projection gradients were finite and nonzero. After the single update, the maximum absolute logit change was 0 at one pass, 38.25 at two and 39.625 at three. These are sensitivity measurements on one input. Training and evaluation metrics require their own runs.

BF16 cached decoding and full recomputation use different kernel shapes. After that update their maximum within-model logit differences were 0.578, 3.563 and 1.703 at the three depths. Rechecking the same updated parameters in FP32 reduced all three differences to at most 0.000503. The original and looped checkpoints were compared within each execution mode for the step-zero parity check. The machine-readable report is at `private_record/phase1/jobs/looped-gemma12b/hf-parity.json`.

A separate 1,371-token prompt crossed the 1,024-token sliding window. At the two-token decode boundary, each sliding cache held 1,023 keys and each global cache held 1,373. All three depths still matched stock prefill and cached decode logits exactly.

## Backward depth

Use `loop_num_passes=k` for the selected group's forward depth. `loop_backprop_passes=0` tracks every pass; positive values track that many final shared-core invocations, up to `k`. Input and output blocks remain trainable. The settings can be passed per call, or persisted through `set_loop_passes(k)` and `set_loop_backprop_passes(n)`. Reuse a cache only with its original forward depth.

```python
# batch contains a single student depth, with student-only loss masking.
k = graded_group["loop_num_passes"]
output = model(**batch, loop_num_passes=k, use_cache=False)
# The GRPO or distillation objective consumes this depth's logits.
```

Inkling defaults to full backpropagation so the final loss can teach earlier passes what to write once the readers' gains open. The last-two option preserves the pass-2-to-pass-3 message gradient in a three-pass forward. With last-pass-only, the last reader still learns to use the preceding messages and its parameters are shared, but the loss has no derivative through the earlier invocation that produced them. At the zero-gain initialization even full backpropagation cannot carry a nonzero gradient along a closed message path.

Thinking Machines reports three-pass RL for its variable-loop research checkpoint, after midtraining at depths one through five. The Transformers implementation passes prior-loop states to its message readers with an intact autograd graph. The release does not specify the private RL trainer's backward depth. [Inkling release](https://thinkingmachines.ai/news/inkling-2-mini/) · [Transformers loop forward](https://github.com/huggingface/transformers/blob/main/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py)

## Gemma 4 E4B IT

### Inkling architecture v1.0

The E4B conversion uses the 42 physical text layers from [the pinned E4B release](e4b_source.json). Layers 1–12 produce a common anchor. On each pass, layers 13–18 and 19–24 run from that anchor as two consecutive blocks. Each block sums the post-norm attention and FFN residual contributions into one FP32 message. Beginning with pass two, the next pass's readers consume both messages. Layers 25–42 run once on the final state. Selecting one, two or three passes executes 42, 54 or 66 decoder layers.

All 12 recurrent layers have separate Q, K, V and MLP readers, including the two global attention layers where E4B has independent K and V weights. These 48 readers add 31,825,920 trainable parameters. The rank-64 and zero-gain initialization matches the split-reader 12B setup. E4B computes the 256-dimensional per-token input for each physical layer once per forward. Each visit recomputes that layer's original PLE gate from its current hidden state. Earlier passes get independent KV cache slots. The final pass writes the native slots of layers 23 and 24. The last 18 layers reuse those respective sliding and global keys and values.

From the Halo repository root, use the Gemma-capable Python environment. The checkpoint defaults to three passes. Set `model.set_loop_passes(1)` or supply `loop_num_passes=2` for a forward or generation call. Start a fresh cache when switching depth. Training defaults to full loop backpropagation. Set `loop_backprop_passes=1` to run earlier passes under `torch.no_grad()` and feed their messages into the final pass's trainable readers. The final visit retains a live prefix anchor and writes the shared K/V used by the suffix. Use the default non-reentrant activation checkpointing to retain gradients through shared K/V.

```bash
python competition/gemma12b/looped/convert.py --model e4b
python -m competition.gemma12b.looped.verify_e4b private_record/models/gemma-4-E4B-it \
    private_record/models/looped-gemma-4-E4B-it --output private_record/phase1/jobs/looped-e4b/hf-parity.json
bash competition/gemma12b/looped/vllm_serve.sh private_record/models/looped-gemma-4-E4B-it looped-e4b 8100 0 3
```

On a B200, the converted BF16 checkpoint matched the stock full-vocabulary logits exactly on text, image and audio inputs at all three depths. This covered full forward, cached prefill and three incremental decode tokens. After one in-memory reader update, all 18 suffix attention layers read the final pass's shared K/V, and gradients reached the readers in both later passes.

The local BF16 vLLM 0.26.0 server also matched stock E4B at three passes for two text prompts with four greedy decode tokens each. All eight selected token IDs and log probabilities matched. The comparison is recorded in `private_record/phase1/jobs/looped-e4b/vllm-step0.json`.

### Inkling architecture v2.0

Layers 1–6 form the anchor, layers 7–24 run twice, and layers 25–42 run once. On the first pass, layers 7–15 and 16–24 each sum their residual updates into one message. All 18 core layers have Q, K, V and MLP readers for both messages on the second pass. The suffix reads the final visit's shared K/V from layers 23 and 24. Two passes execute 60 layer visits and use 42 independent KV slots.

Convert the original E4B snapshot with `--inkling-arch-version 2.0` to create `private_record/models/looped-gemma-4-E4B-it-arch-v2`. The checkpoint defaults to two passes and supports a one-pass override. In OPRD, `--student-model e4b-inkling-arch-v2` defaults to assigning every group to two passes. Use `--depth-counts 16 16 0` to train and evaluate at both depths.

### Inkling architecture v3.0

Layers 7–24 share their Q, K, V and output projections, FFNs, and attention/FFN norms. The second visit has its own PLE token lookup, input projection and RMSNorm, and its own PLE gate, output projection and output RMSNorm per layer. Conversion copies the corresponding pretrained slices into 1,243,395,328 independent parameters. The two messages and their readers use the v2.0 layout, with zero gain and forget heads at initialization.

```bash
private_record/.venv-b200/bin/python competition/gemma12b/looped/convert.py --model e4b --inkling-arch-version 3.0
```

The output is `private_record/models/looped-gemma-4-E4B-it-arch-v3`. Select it in OPRD with `--student-model e4b-inkling-arch-v3`, and use `--depth-counts 12 20 0` to assign groups to both depths. The vLLM launcher takes the depth as its last argument. The `inkling_pass_specific_ple` checkpoint flag selects this layout and a separate `arch-v3-ple` run directory. Earlier v3.0 checkpoints still use their saved second-pass attention projections.

### Inkling architecture v4.0

v4.0 adds pass-specific Q/K/V/O projections and six RMSNorm scales to the v3.0 PLE architecture. In layers 7–24, the second visit's attention input norm, Q/K head norms, post-attention norm, and pre/post-FFN norms are copied from the first visit and train independently. Both visits use the same FFN projections. The PLE banks and readers initialize as in v3.0.

Convert with `--model e4b --inkling-arch-version 4.0` to create `private_record/models/looped-gemma-4-E4B-it-arch-v4`. Select it in OPRD with `--student-model e4b-inkling-arch-v4`.

### Inkling architecture v5.0

Layers 7–24 share the FFN and PLE across visits. The second visit reads the first visit's messages and has its own Q/K/V/O projections and all six attention and block RMSNorm scales. Its attention weights and RMSNorm scales start as copies of the corresponding first-visit parameters.

Convert with `--model e4b --inkling-arch-version 5.0` to create `private_record/models/looped-gemma-4-E4B-it-arch-v5`. Select it in OPRD with `--student-model e4b-inkling-arch-v5`.

### Inkling architecture v6.0

On the second visit to layers 7–24, v6 pairs each reader-conditioned query with a reference query from this visit's pre-reader residual. The reference uses the original input norm, Q projection and Q norm. Interleaving the two sets of heads before RoPE lets one 16Q/2KV attention call serve both reads. The two heads in a pair see the same mask and the same second-visit K/V. The suffix continues to read the final visit's native slots.

Each layer computes `lambda = sigmoid(lambda_proj(input_norm2(residual)) - log(3))`. The eight-head output projection takes the FP32 combination `(new - lambda * reference) / 0.75` after conversion back to the model dtype. vLLM fuses the sigmoid and subtraction into the output cast. The 18 zero-initialized projections add 368,640 weights to v5 with the same 42 active KV slots at two passes. Training uses full backpropagation through both visits, including the original Q weights.

CUDA Flash SDPA may select different split-KV reductions for 8 and 16 heads. On an unmasked sliding prefill in eager PyTorch, when the normalized queries match exactly and the gate logits are all zero, the model evaluates their common value once at the native 8-head width. The expression `q2 + (q2 - qref) / 3` preserves the two local query gradients at that point. Both branches still contribute to the gate derivative. Distinct queries take the interleaved path. The vLLM and packed replay paths use 16 heads directly.

From the checkout root, convert the pinned E4B IT snapshot once. Use an empty destination path. The parity check takes the original and converted checkpoints in the Gemma training environment.

```bash
python competition/gemma12b/looped/convert.py --model e4b --inkling-arch-version 6.0
model=private_record/models/looped-gemma-4-E4B-it-arch-v6
python -m competition.gemma12b.looped.verify_e4b private_record/models/gemma-4-E4B-it "$model" \
  --output private_record/phase1/jobs/inkling-e4b-arch-v6/hf-parity.json
bash competition/gemma12b/looped/vllm_serve.sh "$model" inkling-v6 8100 0 2
```

Set the last serving argument to `1` for the original-depth path. Use a fresh cache for each depth. In OPRD, select `--student-model e4b-inkling-arch-v6`. Preview the 50-update run with `bash competition/gemma12b/mixed_rl/run_inkling_e4b_arch_v6_agent_12_20.sh --plan`. Running the same launcher without `--plan` starts or resumes training in a separate v6 checkpoint directory. Each round uses 12 one-pass and 20 two-pass problems with eight attempts each. OPRD guidance drops linearly from 0.5 at update 1 to zero at update 30. The launcher enables [shared rollout](../docs/SHARED-ROLLOUT.md) by default. On the auxiliary host, run the same launcher with `--worker`.

Run `python -m competition.gemma12b.looped.benchmark_differential` on one idle GPU to compare two SDPA calls, one interleaved call, and one interleaved call with the serving Triton kernel. The JSON reports BF16 output differences, CUDA event timings and peak extra tensor memory for distinct queries. It covers head packing, attention and output combination. It excludes linear projections, reader costs, paged KV access and generation overhead.

### Dory E4B v1.0 checkpoint

The Dory E4B checkpoint uses the same 12–12–18 split, tied core visits and native PLE and shared K/V. It adds a single trainable scalar `g` initialized to zero. For each token, `x` is the raw prefix output, `r` is its L2 length, and `unit` divides by the L2 length.

```text
pass 1 input: x
pass 2 input: r * unit(x + (0.5 * tanh(g)) * r * unit(pass_1_raw_output))
pass 3 input: r * unit(x + (0.5 * tanh(g)) * r * unit(pass_2_raw_output))
```

The boundary calculation runs in FP32 and cancels the anchor's normalization round-trip error at zero gate. The first-pass input keeps its native scale. Later inputs use the same per-token L2 length as the anchor. The suffix receives the last visit's raw output and that visit's native shared K/V.

`loop_backprop_passes=0` is the checkpoint default and tracks every executed pass. Set `loop_backprop_passes=1` to backpropagate through the last core pass. Earlier visits run under `torch.no_grad()` and provide the previous state to the next visit's input. The final mix uses the live prefix anchor, and the suffix uses the final visit's live shared K/V. Positive values track up to that many final visits. Use `model.set_loop_backprop_passes(1)` to store the choice in the model config.

Load an existing checkpoint with the repository model class to use the new forward option with its saved weights.

```python
from competition.gemma12b.looped.modeling_looped_e4b import LoopedGemma4E4BForConditionalGeneration

model = LoopedGemma4E4BForConditionalGeneration.from_pretrained("private_record/models/dory-gemma-4-E4B-it")
output = model(**batch, loop_num_passes=3, loop_backprop_passes=1, use_cache=False)
```

```bash
python competition/gemma12b/looped/convert.py --model e4b --variant dory
bash competition/gemma12b/looped/vllm_serve.sh private_record/models/dory-gemma-4-E4B-it dory-e4b 8100 0 3
```

On CPU, the converted BF16 checkpoint matched the stock logits exactly at all three depths on a text prompt and in three-pass cached decoding. Use `verify_e4b.py` with this checkpoint to check zero-gate parity and first-step gate gradients on a GPU. [OPRD training entry point](../docs/OPRD100.md#dory-e4b-run)
