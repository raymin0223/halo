"""Per-trajectory training deduction from the student's generated token counts per call."""

from collections.abc import Sequence

FREE_OUTPUT_TOKENS = 28_672
MAX_OUTPUT_TOKENS = 32_768
MAX_LENGTH_DEDUCTION = 0.5


def output_length_penalty(assistant_output_tokens: Sequence[int]) -> float:
    if not isinstance(assistant_output_tokens, Sequence) or not assistant_output_tokens:
        raise ValueError("A valid rollout requires server-recorded lengths for its sampled student responses.")
    excess = 0
    for count in assistant_output_tokens:
        if type(count) is not int or not 0 <= count <= MAX_OUTPUT_TOKENS:
            raise ValueError(f"Each student output length must be an integer in [0, {MAX_OUTPUT_TOKENS}].")
        excess += max(0, count - FREE_OUTPUT_TOKENS)
    ramp = MAX_OUTPUT_TOKENS - FREE_OUTPUT_TOKENS
    return MAX_LENGTH_DEDUCTION * min(excess, ramp) / ramp
