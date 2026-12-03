"""Compute the SWE specialist's training reward from a native verdict and per-call sampled lengths."""

import argparse
from collections.abc import Sequence

FREE_OUTPUT_TOKENS = 28_672
MAX_OUTPUT_TOKENS = 32_768
MAX_LENGTH_DEDUCTION = 0.5


def training_reward(resolved: int, assistant_output_tokens: Sequence[int]) -> float:
    """Score one valid rollout after mixed-group selection on the raw binary verdicts.

    >>> training_reward(1, [28_672] * 50)
    1.0
    >>> training_reward(1, [30_720])
    0.75
    >>> training_reward(0, [30_720, 30_720, 32_768])
    -0.5
    """
    if resolved not in (0, 1) or not isinstance(resolved, int):
        raise ValueError("A valid native SWE verdict must be zero or one.")
    if not assistant_output_tokens:
        raise ValueError("The rollout must contain a sampled assistant response.")

    excess_tokens = 0
    for count in assistant_output_tokens:
        if type(count) is not int or not 0 <= count <= MAX_OUTPUT_TOKENS:
            raise ValueError(f"Each assistant output length must be an integer in [0, {MAX_OUTPUT_TOKENS}].")
        excess_tokens += max(0, count - FREE_OUTPUT_TOKENS)
    ramp = MAX_OUTPUT_TOKENS - FREE_OUTPUT_TOKENS
    deduction = MAX_LENGTH_DEDUCTION * min(excess_tokens, ramp) / ramp
    return resolved - deduction


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolved", type=int, required=True, choices=(0, 1))
    parser.add_argument("assistant_output_tokens", type=int, nargs="+", help="Generated tokens in each model call")
    args = parser.parse_args()
    print(training_reward(args.resolved, args.assistant_output_tokens))  # noqa: T201
