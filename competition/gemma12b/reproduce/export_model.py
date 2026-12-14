"""Copy only the inference files from a completed v6 update to a local directory."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from competition.gemma12b.looped.inkling_layout import DIFFERENTIAL_CONFIG

MODULES = ("modeling_looped_e4b.py", "loop_readers.py", "inkling_layout.py")
FILES = (
    *MODULES,
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors",
)
MODULE_ROOT = Path(__file__).resolve().parents[1] / "looped"


def verify(run, update):
    checkpoints = run / "checkpoints"
    source = checkpoints / f"update-{update}"
    if update < 1 or not source.is_dir() or source.is_symlink():
        raise ValueError(f"No completed checkpoint directory at {source}")
    report = json.loads((source / "oprd_update.json").read_bytes())
    if report["update"] != update or report["updated"] is not True or report["trainer"] != "halo-environmental-grpo":
        raise ValueError("Expected a completed Halo optimizer step at the requested update")
    history = checkpoints / "history" / f"round-{report['round']}.json"
    record = json.loads(history.read_bytes())
    if record["next_update"] != update or record["metrics"] != report:
        raise ValueError("Checkpoint does not match the recorded training history")
    for name in FILES:
        path = source / name
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or invalid inference file {name}")
    config = json.loads((source / "config.json").read_bytes())
    expected = {"inkling_arch_version": "6.0", "loop_num_passes": 2, "loop_reader_layout": "split_qkv"}
    if any(config.get(k) != v for k, v in (expected | DIFFERENTIAL_CONFIG).items()):
        raise ValueError("Expected a two-pass Inkling v6 checkpoint")
    for name in MODULES:
        if (source / name).read_bytes() != (MODULE_ROOT / name).read_bytes():
            raise ValueError(f"Checkpoint code differs from the checked-out {name}")
    weights = source / "model.safetensors"
    with weights.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size <= 100_000_000:
            raise ValueError("Invalid safetensors header size")
        header = json.loads(stream.read(size))
    header.pop("__metadata__", None)
    gates = {
        f"model.language_model.layers.{i}.self_attn.second_pass_projections.lambda_proj.weight" for i in range(6, 24)
    }
    if (
        not gates.issubset(header)
        or max(t["data_offsets"][1] for t in header.values()) + size + 8 != weights.stat().st_size
    ):
        raise ValueError("Incomplete v6 weight file")
    return source


def export(source, target):
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Choose a new destination: {target}")
    if target.resolve().is_relative_to(source.resolve().parent):
        raise ValueError("Choose an output outside the trainer's checkpoint tree")
    target.parent.mkdir(exist_ok=True, parents=True)
    hashes = {}
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "model"
        stage.mkdir()
        for name in FILES:
            digest = hashlib.sha256()
            with (source / name).open("rb") as reader, (stage / name).open("xb") as writer:
                while chunk := reader.read(8 * 1024 * 1024):
                    writer.write(chunk)
                    digest.update(chunk)
            hashes[name] = digest.hexdigest()
        stage.rename(target)
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--update", type=int, default=43)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--check-only", action="store_true", help="Check history, configuration, files and header")
    actions.add_argument("--output", type=Path, help="New local model directory")
    args = parser.parse_args()
    source = verify(args.run, args.update)
    result = {"update": args.update, "files": list(FILES)}
    if not args.check_only:
        result["sha256"] = export(source, args.output)
    print(json.dumps(result, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
