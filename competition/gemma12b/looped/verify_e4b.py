"""Compare stock E4B and the looped checkpoint, then exercise recurrent feedback in memory."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from transformers import AutoProcessor

from competition.gemma12b.looped.inkling_layout import e4b_loop_layout
from competition.gemma12b.looped.verify import extended_inputs, inputs_for, max_abs, reader_grad_norms
from halo.model_loading.model_preparation import auto_load_model


def model_loop_layout(model):
    config = model.config
    return e4b_loop_layout(
        getattr(config, "inkling_arch_version", "1.0"),
        getattr(config, "loop_variant", "inkling"),
        pass_specific_ple=getattr(config, "inkling_pass_specific_ple", False),
    )


@torch.no_grad()
def readouts(model, prompt, suffix, passes):
    full = model(**extended_inputs(prompt, suffix), use_cache=False).logits
    prefill = model(**prompt, use_cache=True)
    cache = prefill.cache
    expected_slots = 42 + model_loop_layout(model).core_layers * (passes - 1)
    assert len(cache.layers) == expected_slots
    decoded = []
    length = prompt["input_ids"].shape[1]
    for token in suffix.unbind(1):
        length += 1
        out = model(
            input_ids=token[:, None],
            attention_mask=prompt["attention_mask"].new_ones((1, length)),
            cache=cache,
            use_cache=True,
        )
        cache = out.cache
        decoded.append(out.logits)
    active = [i for i in range(expected_slots) if i < 24 or i >= 42]
    assert all(cache.layers[i].keys is None for i in range(24, 42))
    for i in active:
        assert cache.get_seq_length(i) == length
    for field in ("keys", "values"):
        pointers = {getattr(cache.layers[i], field).data_ptr() for i in active}
        assert len(pointers) == len(active)
    return {"full": full, "prefill": prefill.logits, "decode": torch.cat(decoded, dim=1)}


@torch.no_grad()
def observe_shared_kv(model, prompt):
    """Record native suffix inputs with recurrent feedback active and the cache populated."""
    text = model.model.language_model
    layers = text.layers
    layout = model_loop_layout(model)
    core_start = layout.core_start
    passes = model.config.loop_num_passes
    separate_ple = layout.pass_specific_ple and passes == 2
    stored = {"sliding_attention": [], "full_attention": []}
    visits = [0] * len(layers)
    consumed = []
    ple_vectors = []
    gate_inputs = []
    projected = []

    def record_kv(attention, _, kwargs, _output):
        stored[attention.layer_type].append(kwargs["shared_kv_states"][attention.layer_type])

    def consume(attention, args, kwargs):
        kind = attention.layer_type
        states = kwargs["shared_kv_states"][kind]
        assert len(stored[kind]) == passes
        for actual, final in zip(states, stored[kind][-1], strict=True):
            assert actual.data_ptr() == final.data_ptr()
        consumed.append(attention.layer_idx)

    def observe_input(_module, args, kwargs):
        ple = kwargs.get("per_layer_input")
        ple_vectors.append(ple if ple is not None else args[1])

    with ExitStack() as hooks:
        for i, layer in enumerate(layers):

            def bump(_module, _args, _output, index=i):
                visits[index] += 1

            hooks.enter_context(layer.per_layer_input_gate.register_forward_hook(bump))
            if separate_ple and core_start <= i < 24:
                hooks.enter_context(layer.second_pass_ple.per_layer_input_gate.register_forward_hook(bump))
        for i in (22, 23):
            hooks.enter_context(layers[i].self_attn.register_forward_hook(record_kv, with_kwargs=True))
        for layer in layers[24:]:
            hooks.enter_context(layer.self_attn.register_forward_pre_hook(consume, with_kwargs=True))
        hooks.enter_context(layers[13].register_forward_pre_hook(observe_input, with_kwargs=True))
        gates = [layers[13].per_layer_input_gate]
        projections = [text.per_layer_model_projection]
        if separate_ple:
            gates.append(layers[13].second_pass_ple.per_layer_input_gate)
            projections.append(text.second_pass_per_layer_model_projection)
        for gate in gates:
            hooks.enter_context(gate.register_forward_pre_hook(lambda _module, args: gate_inputs.append(args[0])))
        for projection in projections:
            hooks.enter_context(projection.register_forward_hook(lambda _module, _args, _output: projected.append(1)))
        model(**prompt, use_cache=True)
    assert visits == [1] * core_start + [passes] * (24 - core_start) + [1] * 18
    assert consumed == list(range(24, 42))
    ple_banks = 2 if separate_ple else 1
    assert len({v.data_ptr() for v in ple_vectors}) == ple_banks and len(ple_vectors) == passes
    assert len(projected) == ple_banks and len(gate_inputs) == passes
    assert not torch.equal(gate_inputs[0], gate_inputs[-1])
    for pairs in stored.values():
        assert len(pairs) == passes
        for stream in (0, 1):
            assert not torch.equal(pairs[0][stream], pairs[-1][stream])
    return {"physical_gate_calls": visits, "suffix_consumers_verified": len(consumed)}


def reader_probe(model, prompt, suffix):
    model.eval().requires_grad_(False)
    text = model.model.language_model
    core = text.layers[model_loop_layout(model).core_start : 24]
    readers = [reader for layer in core for reader in (layer.attention_readers, layer.mlp_reader)]
    for reader in readers:
        reader.requires_grad_(True)
    optimizer = torch.optim.SGD([p for reader in readers for p in reader.parameters()], lr=2.5e-6)
    gradients = {}
    reader_outputs = []

    def keep_output(_module, _args, output):
        output.retain_grad()
        reader_outputs.append(output)

    for iteration in (0, 1):
        reader_outputs.clear()
        with core[0].attention_readers.register_forward_hook(keep_output):
            output = model(**prompt, use_cache=False, logits_to_keep=1)
            F.cross_entropy(output.logits[:, -1].float(), suffix[:, 0]).backward()
        assert len(reader_outputs) == model.config.loop_num_passes - 1
        if iteration == 1:
            assert all(t.grad is not None and t.grad.abs().max() > 0 for t in reader_outputs)
        gradients[iteration] = {}
        for name in ("gain", "forget", "query", "down"):
            norms = reader_grad_norms(readers, name)
            assert len(norms) == 4 * text.loop_layout.core_layers
            if iteration == 0 and name in ("query", "down"):
                assert max(norms) == 0
            else:
                assert min(norms) > 0
            gradients[iteration][name] = [min(norms), max(norms)]
        if iteration == 0:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return {"gradient_norm_ranges": gradients, **observe_shared_kv(model, prompt)}


def dory_probe(model, prompt, suffix):
    model.eval().requires_grad_(False)
    gate = model.model.language_model.loop_gate.requires_grad_(True)
    assert gate.item() == 0
    output = model(**prompt, loop_num_passes=3, use_cache=False, logits_to_keep=1)
    loss = F.cross_entropy(output.logits[:, -1].float(), suffix[:, 0])
    (gradient,) = torch.autograd.grad(loss, gate)
    assert gradient.isfinite() and gradient.abs() > 0
    with torch.no_grad():
        gate.fill_(0.8)
    return {"initial_gate_gradient": gradient.item(), **observe_shared_kv(model, prompt)}


def verify(base, checkpoint):
    config = json.loads((Path(checkpoint) / "config.json").read_bytes())
    if config.get("loop_variant") == "dory" and config.get("loop_boundary", "anchor_gated") != "anchor_gated":
        raise ValueError("E4B Dory requires the anchor_gated loop boundary.")
    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    cases = {"text": inputs_for(processor), "image": inputs_for(processor, Image.new("RGB", (96, 64), "red"))}
    audio_prompt = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "Describe this sound."}]}],
        tokenize=False,
        enable_thinking=True,
        add_generation_prompt=True,
    )
    wave = np.sin(np.arange(16000, dtype=np.float32) * (440 * 2 * np.pi / 16000))
    cases["audio"] = processor(
        text=audio_prompt, audio=wave, sampling_rate=16000, add_special_tokens=False, return_tensors="pt"
    ).to("cuda", torch.bfloat16)
    assert "input_features" in cases["audio"] and "pixel_values" in cases["image"]
    suffix = processor.tokenizer(" Next step.", add_special_tokens=False, return_tensors="pt")["input_ids"].cuda()
    assert suffix.size(1) >= 2
    options = {
        "local_files_only": True,
        "dtype": torch.bfloat16,
        "device_map": {"": "cuda:0"},
        "attn_implementation": {"text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"},
    }
    stock = auto_load_model(str(base), **options).eval()
    expected = {name: readouts(stock, prompt, suffix, 1) for name, prompt in cases.items()}
    del stock
    model = auto_load_model(str(checkpoint), trust_remote_code=True, **options).eval()
    errors = {}
    for depth in range(1, model_loop_layout(model).max_passes + 1):
        model.set_loop_passes(depth)
        for name, prompt in cases.items():
            actual = readouts(model, prompt, suffix, depth)
            differences = {mode: max_abs(ref, actual[mode]) for mode, ref in expected[name].items()}
            assert all(value == 0 for value in differences.values()), (name, depth, differences)
            errors[f"{name}-{depth}"] = differences
    report = {
        "device": torch.cuda.get_device_name(),
        "dtype": "bfloat16",
        "backend": options["attn_implementation"],
        "prompt_tokens": {name: p["input_ids"].size(1) for name, p in cases.items()},
        "suffix_tokens": suffix.tolist()[0],
        "max_abs_vs_stock": errors,
    }
    if model.config.loop_variant == "dory":
        report["dory_probe"] = dory_probe(model, cases["text"], suffix)
    else:
        report["reader_probe"] = reader_probe(model, cases["text"], suffix)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.base, args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
