"""Compute the SWE specialist's training reward from a native verdict and per-call sampled lengths."""

import argparse
from collections.abc import Sequence

if __package__:
    from .mixed_rl.length_reward import output_length_penalty
else:
    from mixed_rl.length_reward import output_length_penalty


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
    return resolved - output_length_penalty(assistant_output_tokens)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolved", type=int, required=True, choices=(0, 1))
    parser.add_argument("assistant_output_tokens", type=int, nargs="+", help="Generated tokens in each model call")
    args = parser.parse_args()
    print(training_reward(args.resolved, args.assistant_output_tokens))  # noqa: T201
