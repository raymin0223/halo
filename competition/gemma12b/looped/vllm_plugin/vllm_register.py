"""Lazy model registration in the API, engine and GPU worker processes."""


def register():
    from vllm import ModelRegistry

    ModelRegistry.register_model(
        "LoopedGemmaForConditionalGeneration",
        "vllm_looped_gemma:LoopedGemmaForConditionalGeneration",
    )
