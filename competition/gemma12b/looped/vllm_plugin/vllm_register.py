"""Lazy model registration in the API, engine and GPU worker processes."""


def register():
    from vllm import ModelRegistry  # noqa: PLC0415

    ModelRegistry.register_model(
        "LoopedGemmaForConditionalGeneration",
        "vllm_looped_gemma:LoopedGemmaForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "LoopedGemma4E4BForConditionalGeneration",
        "vllm_looped_gemma:LoopedGemma4E4BForConditionalGeneration",
    )
