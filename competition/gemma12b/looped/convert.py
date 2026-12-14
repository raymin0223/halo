"""Convert a pinned Gemma 4 12B or E4B IT snapshot to a shared-core HF checkpoint."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from inkling_layout import (
    ATTENTION_NORMS,
    ATTENTION_PROJECTIONS,
    BLOCK_NORMS,
    DIFFERENTIAL_CONFIG,
    E4B_CORE_END,
    E4B_LOOP_LAYOUTS,
    INKLING_V1_CORE_START,
    PLE_INPUT_MODULES,
    PLE_LAYER_MODULES,
    e4b_loop_layout,
)
from loop_readers import MessageReader, PackedMessageReaders
from safetensors import safe_open
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
MODELS = HERE.parents[2] / "private_record/models"
BACKBONE = "model-00001-of-00002.safetensors"
LOOP_WEIGHTS = "model-00002-of-00002.safetensors"


def _write_loop_weights(stage, weights):
    with safe_open(stage / BACKBONE, "pt", device="cpu") as tensors:
        index = dict.fromkeys(tensors.keys(), BACKBONE)
    index.update(dict.fromkeys(weights, LOOP_WEIGHTS))
    save_file(weights, stage / LOOP_WEIGHTS, metadata={"format": "pt"})
    # The shard headers include metadata outside the tensor payload.
    total = 0
    for name in (BACKBONE, LOOP_WEIGHTS):
        with (stage / name).open("rb") as handle:
            header = int.from_bytes(handle.read(8), "little")
        total += (stage / name).stat().st_size - header - 8
    (stage / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": index}, indent=2, sort_keys=True) + "\n"
    )


def _inkling_reader_weights(text, seed, layout, core_start, core_end):
    reader_weights = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        # Initialize the original readers first so their seeds match across E4B versions.
        for i in (*range(INKLING_V1_CORE_START, core_end), *range(core_start, INKLING_V1_CORE_START)):
            hidden, eps = text["hidden_size"], text["rms_norm_eps"]
            if layout == "split_qkv":
                tied_kv = text["attention_k_eq_v"] and text["layer_types"][i] == "full_attention"
                streams = 2 if tied_kv else 3
                attention = ("attention_readers", PackedMessageReaders(hidden, streams, rank=64, eps=eps))
            else:
                attention = ("attention_reader", MessageReader(hidden, 64, eps))
            for name, reader in (attention, ("mlp_reader", MessageReader(hidden, 64, eps))):
                for key, tensor in reader.to(torch.bfloat16).state_dict().items():
                    full_name = f"model.language_model.layers.{i}.{name}.{key}"
                    reader_weights[full_name] = tensor
    return reader_weights


def _second_pass_ple_weights(backbone, core_start, ple_size):
    prefix = "model.language_model"
    columns = slice(core_start * ple_size, E4B_CORE_END * ple_size)
    with safe_open(backbone, "pt", device="cpu") as tensors:
        weights = {}
        slices = ((slice(None), columns), columns, Ellipsis)
        for module, indices in zip(PLE_INPUT_MODULES, slices, strict=True):
            source = module.removeprefix("second_pass_")
            weight = tensors.get_tensor(f"{prefix}.{source}.weight")[indices]
            weights[f"{prefix}.{module}.weight"] = weight.clone(memory_format=torch.contiguous_format)
        for i in range(core_start, E4B_CORE_END):
            layer = f"{prefix}.layers.{i}"
            for module in PLE_LAYER_MODULES:
                name = f"{module}.weight"
                weights[f"{layer}.second_pass_ple.{name}"] = tensors.get_tensor(f"{layer}.{name}").clone()
    return weights


def _second_pass_attention_weights(backbone, layout):
    weights = {}
    attention_modules = ATTENTION_PROJECTIONS + (ATTENTION_NORMS if layout.separate_second_pass_norms else ())
    block_norms = BLOCK_NORMS if layout.separate_second_pass_norms else ()
    with safe_open(backbone, "pt", device="cpu") as tensors:
        for i in range(layout.core_start, E4B_CORE_END):
            layer = f"model.language_model.layers.{i}"
            attention = f"{layer}.self_attn"
            for module in attention_modules:
                name = f"{module}.weight"
                weights[f"{attention}.second_pass_projections.{name}"] = tensors.get_tensor(
                    f"{attention}.{name}"
                ).clone()
            for module in block_norms:
                name = f"{module}.weight"
                weights[f"{layer}.second_pass_norms.{name}"] = tensors.get_tensor(f"{layer}.{name}").clone()
    return weights


def convert(source, target, seed=42, variant="inkling", reader_layout=None, model="12b", *, inkling_arch_version=None):
    if model not in ("12b", "e4b"):
        raise ValueError(f"Unknown base model: {model}")
    if variant not in ("inkling", "dory"):
        raise ValueError(f"Unknown loop_variant: {variant!r}")
    if variant == "dory" and model != "e4b":
        raise ValueError("Dory conversion requires --model e4b.")
    e4b_inkling = model == "e4b" and variant == "inkling"
    if inkling_arch_version is not None and not e4b_inkling:
        raise ValueError("An Inkling architecture version requires --model e4b --variant inkling.")
    version = "1.0" if inkling_arch_version is None else inkling_arch_version
    e4b_layout = e4b_loop_layout(version, variant, pass_specific_ple=version == "3.0") if model == "e4b" else None
    pass_specific_ple = e4b_layout is not None and e4b_layout.pass_specific_ple
    if variant == "inkling":
        reader_layout = "split_qkv" if reader_layout is None else reader_layout
        if reader_layout not in ("split_qkv", "shared"):
            raise ValueError(f"Unknown Inkling reader layout: {reader_layout}")
        if model == "e4b" and reader_layout != "split_qkv":
            raise ValueError("E4B Inkling uses split Q/K/V readers.")
    elif reader_layout is not None:
        raise ValueError("Only Inkling uses message readers")
    source, target = source.resolve(strict=True), target.resolve()
    if target.exists():
        raise FileExistsError(f"{target} already exists")
    target.parent.mkdir(parents=True, exist_ok=True)
    e4b = model == "e4b"
    if e4b:
        release = json.loads((HERE / "e4b_source.json").read_bytes())
    else:
        release = json.loads((HERE.parent / "sources.json").read_bytes())["model"]
    module = "modeling_looped_e4b" if e4b else "modeling_looped_gemma"
    architecture = "LoopedGemma4E4BForConditionalGeneration" if e4b else "LoopedGemmaForConditionalGeneration"
    with TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / target.name
        stage.mkdir()
        for filename, expected in release["files"].items():
            path = source / filename
            copied = stage / (BACKBONE if filename == "model.safetensors" else filename)
            shutil.copyfile(path, copied)
            if "sha256" in expected:
                with copied.open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if actual != expected["sha256"]:
                    raise ValueError(f"Pinned revision mismatch for {filename}")
            elif "git_blob" in expected:
                blob = copied.read_bytes()
                if hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest() != expected["git_blob"]:
                    raise ValueError(f"Pinned git object mismatch for {filename}")
        config = json.loads((stage / "config.json").read_bytes())
        text = config["text_config"]
        base_arch = "Gemma4ForConditionalGeneration" if e4b else "Gemma4UnifiedForConditionalGeneration"
        if text["num_hidden_layers"] != (42 if e4b else 48) or config["architectures"] != [base_arch]:
            raise ValueError(f"Expected the original {release['repo']} checkpoint.")
        config.update(
            architectures=[architecture],
            loop_num_passes=e4b_layout.max_passes if e4b else 3,
            loop_variant=variant,
            loop_backprop_passes=0,
            loop_base_revision=release["revision"],
            auto_map={"AutoModelForImageTextToText": f"{module}.{architecture}"},
        )
        if variant == "inkling":
            config.update(loop_gate_rank=64, loop_init_seed=seed, loop_reader_layout=reader_layout)
            if e4b_inkling:
                config["inkling_arch_version"] = version
            if pass_specific_ple:
                config["inkling_pass_specific_ple"] = True
            if e4b and e4b_layout.differential_attention:
                config.update(DIFFERENTIAL_CONFIG)
        else:
            config.update(loop_boundary="anchor_gated", dory_version="1.0")
        (stage / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        model_files = (f"{module}.py", "loop_readers.py")
        if e4b:
            model_files += ("inkling_layout.py",)
        for name in model_files:
            shutil.copyfile(HERE / name, stage / name)
        if variant == "inkling":
            core_start = e4b_layout.core_start if e4b else INKLING_V1_CORE_START
            weights = _inkling_reader_weights(
                text,
                seed,
                reader_layout,
                core_start,
                E4B_CORE_END if e4b else 36,
            )
            if pass_specific_ple:
                weights.update(_second_pass_ple_weights(stage / BACKBONE, core_start, text["hidden_size_per_layer_input"]))
            if e4b and e4b_layout.separate_second_pass_attention:
                weights.update(_second_pass_attention_weights(stage / BACKBONE, e4b_layout))
            if e4b and e4b_layout.differential_attention:
                for i in range(core_start, E4B_CORE_END):
                    prefix = f"model.language_model.layers.{i}.self_attn.second_pass_projections"
                    weights[f"{prefix}.lambda_proj.weight"] = torch.zeros(
                        text["num_attention_heads"], text["hidden_size"], dtype=torch.bfloat16
                    )
            _write_loop_weights(stage, weights)
        else:
            _write_loop_weights(stage, {"model.language_model.loop_gate": torch.zeros((), dtype=torch.bfloat16)})
        stage.rename(target)
    return target


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", choices=["12b", "e4b"], default="12b")
    cli.add_argument("--source", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--variant", choices=["inkling", "dory"], default="inkling")
    cli.add_argument("--reader-layout", choices=["split_qkv", "shared"], help="Inkling only, defaults to split_qkv")
    cli.add_argument(
        "--inkling-arch-version", choices=tuple(E4B_LOOP_LAYOUTS), help="E4B Inkling only, defaults to 1.0"
    )
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    base_name = "gemma-4-E4B-it" if args.model == "e4b" else "gemma-4-12B-it"
    prefix = "looped" if args.variant == "inkling" else "dory"
    default_name = f"{prefix}-{base_name}"
    if args.model == "12b" and args.variant == "inkling" and args.reader_layout != "shared":
        default_name += "-split-qkv"
    if args.inkling_arch_version not in (None, "1.0"):
        default_name += f"-arch-v{args.inkling_arch_version.split('.')[0]}"
    convert(
        args.source or MODELS / base_name,
        args.output or MODELS / default_name,
        args.seed,
        args.variant,
        args.reader_layout,
        args.model,
        inkling_arch_version=args.inkling_arch_version,
    )
