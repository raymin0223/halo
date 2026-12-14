"""Recognize a stock Gemma 4 E4B checkpoint in serving, replay and evaluation."""

import json

STOCK_E4B_ARCHITECTURE = "Gemma4ForConditionalGeneration"


def is_stock_e4b(config):
    """Identify the native E4B checkpoint by its registered architecture and text dimensions."""
    text = config.get("text_config", {})
    return (
        not config.get("auto_map")
        and config.get("model_type") == "gemma4"
        and config.get("architectures") == [STOCK_E4B_ARCHITECTURE]
        and (text.get("num_hidden_layers"), text.get("hidden_size"), text.get("hidden_size_per_layer_input"))
        == (42, 2560, 256)
    )


def preserve_stock_e4b_shared_kv(source, target):
    """Carry the official shared-layer placeholders required by the vLLM loader."""
    from safetensors import safe_open  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415

    def weight_files(checkpoint):
        files = {}
        for shard in sorted(checkpoint.glob("*.safetensors")):
            with safe_open(shard, framework="pt", device="cpu") as weights:
                files.update(dict.fromkeys(weights.keys(), shard.name))
        return files

    config = json.loads((target / "config.json").read_bytes())["text_config"]
    end = config["num_hidden_layers"]
    start = end - config["num_kv_shared_layers"]
    placeholders = {
        f"model.language_model.layers.{layer}.self_attn.{name}.weight"
        for layer in range(start, end)
        for name in ("k_proj", "v_proj", "k_norm")
    }
    saved = weight_files(target)
    missing = placeholders - saved.keys()
    if not missing:
        return
    originals = weight_files(source)
    if missing - originals.keys():
        raise ValueError("Expected the official stock checkpoint's shared-layer KV placeholders.")
    by_shard = {}
    for name in sorted(missing):
        by_shard.setdefault(originals[name], []).append(name)
    tensors = {}
    for filename, names in by_shard.items():
        with safe_open(source / filename, framework="pt", device="cpu") as weights:
            tensors.update({name: weights.get_tensor(name) for name in names})
    filename = "model-shared-kv.safetensors"
    save_file(tensors, target / filename, metadata={"format": "pt"})
    saved.update(dict.fromkeys(tensors, filename))
    index = {"metadata": {}, "weight_map": saved}
    (target / "model.safetensors.index.json").write_text(json.dumps(index, sort_keys=True) + "\n")
