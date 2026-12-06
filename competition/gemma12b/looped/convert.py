"""Convert a pinned Gemma 4 12B or E4B IT snapshot to a shared-core HF checkpoint."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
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


def _write_inkling_readers(stage, text, seed, layout, core_end):
    reader_weights = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for i in range(12, core_end):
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
    _write_loop_weights(stage, reader_weights)


def convert(source, target, seed=42, variant="inkling", reader_layout=None, model="12b"):
    if model not in ("12b", "e4b"):
        raise ValueError(f"Unknown base model: {model}")
    if variant not in ("inkling", "dory"):
        raise ValueError(f"Unknown loop_variant: {variant!r}")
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
    sharded = variant == "inkling" or e4b
    with TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / target.name
        stage.mkdir()
        for filename, expected in release["files"].items():
            path = source / filename
            copied = stage / (BACKBONE if filename == "model.safetensors" and sharded else filename)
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
            loop_num_passes=3,
            loop_variant=variant,
            loop_backprop_passes=int(variant == "dory" and not e4b),
            loop_base_revision=release["revision"],
            auto_map={"AutoModelForImageTextToText": f"{module}.{architecture}"},
        )
        if variant == "inkling":
            config.update(loop_gate_rank=64, loop_init_seed=seed, loop_reader_layout=reader_layout)
        else:
            config["loop_boundary"] = "anchor_gated" if e4b else "l2"
        (stage / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        for name in (f"{module}.py", "loop_readers.py"):
            shutil.copyfile(HERE / name, stage / name)
        if variant == "inkling":
            _write_inkling_readers(stage, text, seed, reader_layout, 24 if e4b else 36)
        elif e4b:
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
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    base_name = "gemma-4-E4B-it" if args.model == "e4b" else "gemma-4-12B-it"
    prefix = "looped" if args.variant == "inkling" else "dory"
    default_name = f"{prefix}-{base_name}"
    if args.model == "12b" and args.variant == "inkling" and args.reader_layout != "shared":
        default_name += "-split-qkv"
    convert(
        args.source or MODELS / base_name,
        args.output or MODELS / default_name,
        args.seed,
        args.variant,
        args.reader_layout,
        args.model,
    )
