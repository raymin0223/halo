"""Order mixed SFT rows for four data-parallel ranks at microbatch size one."""

import random
from hashlib import sha256

from halo.data.pipeline.map_cache_key import carry_cache_key


def order_for_four_gpus(dataset, *, seed, max_length, max_steps):
    """Keep each shuffled 32-row update together and group similar lengths within it.

    With a sequential sampler, Accelerate gives four consecutive rows to four
    ranks in a microstep. The lengths include image tokens from the processor.
    """
    rows_per_update = 32
    expected_rows = rows_per_update * max_steps
    if len(dataset) != expected_rows:
        raise ValueError(
            f"{max_steps} updates require {expected_rows} selected training sequences, got {len(dataset)}."
        )
    lengths = list(dataset["rendered_length"])
    for index, length in enumerate(lengths):
        if isinstance(length, bool) or not isinstance(length, int) or not 0 < length <= max_length:
            raise ValueError(f"Training row {index} has rendered_length={length!r}, expected 1 through {max_length}.")

    rng = random.Random(seed)
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    order = []
    for start in range(0, len(indices), rows_per_update):
        update = sorted(indices[start : start + rows_per_update], key=lengths.__getitem__)
        for offset in range(0, len(update), 4):
            microstep = update[offset : offset + 4]
            rng.shuffle(microstep)
            order.extend(microstep)
    order_id = sha256(",".join(map(str, order)).encode("ascii")).hexdigest()
    return carry_cache_key(dataset, dataset.select(order), f"gemma_sft_order_{order_id}")
