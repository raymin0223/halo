"""Check the converted checkpoint against the stock model and exercise its first reader update on a GPU."""

# ruff: noqa: T201
import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F
from transformers import AutoProcessor

from halo.model_loading.model_preparation import auto_load_model


def inputs_for(processor, image=None):
    content = ([{"type": "image"}] if image is not None else []) + [
        {"type": "text", "text": "Which side is blue?" if image is not None else "What is the next number after six?"}
    ]
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, enable_thinking=True, add_generation_prompt=True
    )
    return processor(text=prompt, images=image, return_tensors="pt", add_special_tokens=False).to(
        "cuda", torch.bfloat16
    )


def extended_inputs(inputs, suffix):
    width = suffix.shape[1]
    return {
        **inputs,
        "input_ids": torch.cat([inputs["input_ids"], suffix], dim=1),
        "attention_mask": F.pad(inputs["attention_mask"], (0, width), value=1),
        "mm_token_type_ids": F.pad(inputs["mm_token_type_ids"], (0, width), value=0),
    }


def check_slots(cache, length, passes, *, identical):
    expected = 48 + 24 * (passes - 1)
    assert len(cache.layers) == expected
    for field in ("keys", "values"):
        tensors = [getattr(layer, field) for layer in cache.layers]
        assert len({t.data_ptr() for t in tensors}) == expected
        assert all(int(cache.get_seq_length(i)) == length for i in range(expected))
        if identical:
            for slot in range(48, expected):
                torch.testing.assert_close(tensors[slot], tensors[12 + (slot - 48) % 24], rtol=0, atol=0)


@torch.no_grad()
def readouts(model, inputs, suffix, passes, *, identical=True):
    full = model(**extended_inputs(inputs, suffix), use_cache=False).logits
    prefill = model(**inputs, use_cache=True)
    cache = prefill.cache
    length = inputs["input_ids"].shape[1]
    check_slots(cache, length, passes, identical=identical)
    decoded = []
    for token in suffix.unbind(dim=1):
        length += 1
        output = model(
            input_ids=token[:, None],
            attention_mask=torch.ones_like(inputs["input_ids"][:, :1]).expand(-1, length).contiguous(),
            cache=cache,
            use_cache=True,
        )
        decoded.append(output.logits)
        cache = output.cache
        check_slots(cache, length, passes, identical=identical)
    return {"no_cache": full, "prefill": prefill.logits, "decode": torch.cat(decoded, dim=1)}


def max_abs(a, b):
    return (a.float() - b.float()).abs().max().item()


def reader_grad_norms(readers, name):
    """Return one gradient norm for each logical reader, including packed attention streams."""
    norms = []
    for reader in readers:
        if hasattr(reader, "up_weight"):
            if name in ("gain", "forget"):
                grad = reader.up_weight.grad
                assert grad is not None
                grad = grad.chunk(2, dim=1)[int(name == "forget")]
            else:
                param = reader.query if name == "query" else reader.down_weight
                grad = param.grad
            assert grad is not None and torch.isfinite(grad).all()
            norms.extend(grad.float().flatten(1).norm(dim=1).tolist())
        else:
            field = getattr(reader, name)
            param = field if isinstance(field, torch.nn.Parameter) else field.weight
            assert param.grad is not None and torch.isfinite(param.grad).all()
            norms.append(param.grad.float().norm().item())
    return norms


def check_update(model, inputs, suffix, baseline):
    # Use an in-memory copy of the freshly loaded checkpoint. Only the reader weights receive an optimizer step.
    model.train().requires_grad_(False)
    readers = [
        reader
        for layer in model.model.language_model.layers[12:36]
        for reader in (
            layer.attention_readers if hasattr(layer, "attention_readers") else layer.attention_reader,
            layer.mlp_reader,
        )
    ]
    for reader in readers:
        reader.requires_grad_(True)
    params = [p for reader in readers for p in reader.parameters()]
    probe_lr = 2.5e-6
    optimizer = torch.optim.SGD(params, lr=probe_lr)
    model.set_loop_passes(3)
    outputs = model(**inputs, use_cache=False, logits_to_keep=1)
    loss = F.cross_entropy(outputs.logits[:, -1].float(), suffix[:, 0])
    loss.backward()
    gradients = {}
    for name in ("gain", "forget", "down", "query"):
        norms = reader_grad_norms(readers, name)
        if name in ("gain", "forget"):
            assert min(norms) > 0, (name, min(norms))
        else:
            assert max(norms) == 0, (name, max(norms))
        gradients[name] = {"min": min(norms), "max": max(norms)}
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    second = model(**inputs, use_cache=False, logits_to_keep=1)
    F.cross_entropy(second.logits[:, -1].float(), suffix[:, 0]).backward()
    second_gradients = {}
    for name in ("down", "query"):
        norms = reader_grad_norms(readers, name)
        assert min(norms) > 0, (name, min(norms))
        second_gradients[name] = {"min": min(norms), "max": max(norms)}
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    changed = {}
    previous = None
    with torch.no_grad():
        for passes in (1, 2, 3):
            model.set_loop_passes(passes)
            outputs = readouts(model, inputs, suffix, passes, identical=False)
            full, decode = outputs["no_cache"], outputs["decode"]
            diff = max_abs(full, baseline["no_cache"])
            assert torch.isfinite(full).all()
            if passes == 1:
                assert diff == 0
            else:
                assert diff > 0 and max_abs(full, previous) > 0
            previous = full
            # BF16 single-token and multi-token attention use different matrix shapes.
            drift = max_abs(decode, full[:, -suffix.shape[1] :])
            changed[passes] = {"logit_change": diff, "cache_vs_recompute_max_abs": drift}
    # In BF16, small rounding differences upstream can change the recurrent messages.
    # Check cache semantics independently using the same updated parameters at higher precision.
    model.float()
    torch.set_float32_matmul_precision("highest")
    for passes in (1, 2, 3):
        model.set_loop_passes(passes)
        outputs = readouts(model, inputs, suffix, passes, identical=False)
        fp32_drift = max_abs(outputs["decode"], outputs["no_cache"][:, -suffix.shape[1] :])
        changed[passes]["fp32_cache_vs_recompute_max_abs"] = fp32_drift
        assert fp32_drift < 0.01, (passes, fp32_drift)
    return {
        "sgd_lr": probe_lr,
        "cross_entropy": loss.item(),
        "first_grad_norms": gradients,
        "second_grad_norms": second_gradients,
        "after_reader_step": changed,
    }


def dory_backward_probe(model, inputs, suffix):
    """Measure the true shared-core graph and gradients without updating checkpoint weights."""
    model.train()
    layers = model.model.language_model.layers
    previous = None
    report = {}
    for backprop in (1, 2, 0):
        observed = []
        hook = layers[12].post_attention_layernorm.register_forward_hook(
            lambda _module, _args, out, flags=observed: flags.append(out.requires_grad)
        )
        try:
            with torch.enable_grad():
                output = model(
                    **inputs, loop_num_passes=3, loop_backprop_passes=backprop, use_cache=False, logits_to_keep=1
                )
                logits = output.logits[:, -1].float()
                if previous is not None:
                    torch.testing.assert_close(logits.detach(), previous, rtol=0, atol=0)
                previous = logits.detach()
                grads = torch.autograd.grad(
                    F.cross_entropy(logits, suffix[:, 0]), [layers[i].input_layernorm.weight for i in (0, 12, 36)]
                )
        finally:
            hook.remove()
        expected = [True] * 3 if not backprop else [False] * (3 - backprop) + [True] * backprop
        assert observed == expected, (observed, expected)
        norms = [g.float().norm().item() for g in grads]
        assert all(0 < n < float("inf") for n in norms), norms
        report[str(backprop)] = {"core_has_grad_graph": observed, "prefix_core_suffix_grad_norm": norms}
    return report


def verify(base, converted):
    load = {
        "local_files_only": True,
        "dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "device_map": {"": "cuda:0"},
    }
    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    image = Image.new("RGB", (96, 64), "red")
    ImageDraw.Draw(image).rectangle((48, 0, 95, 63), fill="blue")
    cases = {"text": inputs_for(processor), "image": inputs_for(processor, image)}
    suffix = processor.tokenizer(" Next step.", add_special_tokens=False, return_tensors="pt")["input_ids"].cuda()
    assert suffix.shape[1] >= 2 and cases["image"].get("pixel_values") is not None
    stock = auto_load_model(str(base), **load).eval()
    expected = {k: readouts(stock, inputs, suffix, 1) for k, inputs in cases.items()}
    del stock
    torch.cuda.empty_cache()
    model = auto_load_model(str(converted), trust_remote_code=True, **load).eval()
    assert len(model.model.language_model.layers) == 48
    dory = getattr(model.config, "loop_variant", "inkling") == "dory"
    results = {}
    counts = {}
    for passes in (1, 2, 3):
        model.set_loop_passes(passes)
        for key, inputs in cases.items():
            calls = [0] * 48

            def count_layer(index, layer_counts):
                def count(_module, _args, _output):
                    layer_counts[index] += 1

                return count

            handles = [
                layer.post_attention_layernorm.register_forward_hook(count_layer(i, calls))
                for i, layer in enumerate(model.model.language_model.layers)
            ]
            try:
                result = readouts(model, inputs, suffix, passes, identical=not dory)
            finally:
                for handle in handles:
                    handle.remove()
            forwards = 2 + suffix.shape[1]
            assert calls == [forwards] * 12 + [passes * forwards] * 24 + [forwards] * 12
            counts[passes] = sum(calls) // forwards
            errors = {mode: max_abs(x, expected[key][mode]) for mode, x in result.items()}
            if not dory or (passes == 1 and getattr(model.config, "loop_boundary", None) != "l2"):
                assert all(x == 0 for x in errors.values()), (passes, key, errors)
            else:
                assert all(0 < x < float("inf") for x in errors.values()), (passes, key, errors)
            results[f"{key}-{passes}"] = errors
    return {
        "device": torch.cuda.get_device_name(),
        "dtype": "bfloat16",
        "suffix_tokens": suffix.tolist()[0],
        "prompt_tokens": {k: v["input_ids"].shape[1] for k, v in cases.items()},
        "logical_cache_layers": [48, 72, 96],
        "observed_layer_calls_per_forward": counts,
        "max_abs_difference_vs_stock": results,
        "variant": "dory" if dory else "inkling",
        "loop_boundary": getattr(model.config, "loop_boundary", None),
        "loop_reader_layout": getattr(model.config, "loop_reader_layout", "shared") if not dory else None,
        "backprop_probe" if dory else "update_probe": dory_backward_probe(model, cases["text"], suffix)
        if dory
        else check_update(model, cases["text"], suffix, expected["text"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.base, args.checkpoint)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
