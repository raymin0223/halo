"""Time BF16 query packing, SDPA and differential output on one GPU, excluding linear projections."""

import json
import math
import sys
from statistics import median
from types import SimpleNamespace

import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from competition.gemma12b.looped.loop_readers import differential_output, interleave_queries
from competition.gemma12b.looped.vllm_plugin.split_reader_kernels import serve_differential_output


@torch.inference_mode()
def measure(dim, tokens, kv_length):
    def sample(length, heads):
        return torch.randn(1, length, heads, dim, dtype=torch.bfloat16, device="cuda")

    q, ref = sample(tokens, 8), sample(tokens, 8)
    k, v = (sample(kv_length, 2).transpose(1, 2) for _ in range(2))
    logits = torch.randn(1, tokens, 8, dtype=q.dtype, device=q.device)
    native = SimpleNamespace(num_key_value_groups=4, is_causal=True)
    paired = SimpleNamespace(num_key_value_groups=8, is_causal=True)
    mask = None
    if dim == 256:
        keys = torch.arange(kv_length, device=q.device)
        queries = torch.arange(kv_length - tokens, kv_length, device=q.device)
        offsets = keys[None, :] - queries[:, None]
        mask = ((offsets <= 0) & (offsets > -512))[None, None]

    def attend(module, query):
        return sdpa_attention_forward(module, query.transpose(1, 2), k, v, mask, scaling=1.0)[0]

    def two_calls():
        new, old = attend(native, q), attend(native, ref)
        gain = torch.sigmoid(logits.float() - math.log(3)).unsqueeze(-1)
        return (torch.addcmul(new.float(), gain, old.float(), value=-1) / 0.75).to(q.dtype)

    def one_call():
        return differential_output(attend(paired, interleave_queries(q, ref)), logits)

    def one_call_fused():
        out = attend(paired, interleave_queries(q, ref))
        return serve_differential_output(out.view(tokens, -1), logits[0], dim).view_as(q)

    variants = [two_calls, one_call, one_call_fused]
    samples = {fn.__name__: [] for fn in variants}
    peak_kib = {}
    expected = two_calls()
    errors = {fn.__name__: (fn() - expected).abs().max().item() for fn in variants}
    for _ in range(5):
        for fn in variants:
            fn()
    torch.cuda.synchronize()
    repeats = 80 if tokens == 1 else 30
    for run in range(9):
        offset = run % len(variants)
        for fn in variants[offset:] + variants[:offset]:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start.record()
            for _ in range(repeats):
                fn()
            end.record()
            end.synchronize()
            peak_kib[fn.__name__] = (torch.cuda.max_memory_allocated() - base) / 1024
            samples[fn.__name__].append(start.elapsed_time(end) * 1000 / repeats)
    return {
        "head_dim": dim,
        "tokens": tokens,
        "kv_length": kv_length,
        "max_abs_vs_two_calls": errors,
        "median_us": {name: median(times) for name, times in samples.items()},
        "peak_extra_kib": peak_kib,
        "samples_us": samples,
    }


if __name__ == "__main__":
    torch.manual_seed(90)
    shapes = [(256, 1, 512), (256, 128, 128), (512, 1, 2048), (512, 128, 128)]
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "dtype": "bfloat16",
        "cases": [measure(*shape) for shape in shapes],
    }
    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write("\n")
