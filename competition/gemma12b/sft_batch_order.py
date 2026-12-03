"""Sample complete Gemma SFT epochs in length-balanced four-rank microsteps."""

import random

from torch.utils.data import Sampler


class FourRankEpochSampler(Sampler[int]):
    """Shuffle all rows once per epoch, then balance the four ranks within each 32-row update."""

    def __init__(self, lengths, seed, max_length):
        self.lengths = list(lengths)
        if not self.lengths or len(self.lengths) % 32:
            raise ValueError("Each Gemma epoch must contain complete 32-sequence optimizer updates.")
        for index, length in enumerate(self.lengths):
            if type(length) is not int or not 0 < length <= max_length:
                raise ValueError(f"Training row {index} has invalid rendered_length={length!r}.")
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.lengths)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self)))
        rng.shuffle(indices)
        for start in range(0, len(indices), 32):
            update = sorted(indices[start : start + 32], key=self.lengths.__getitem__)
            for offset in range(0, 32, 4):
                microstep = update[offset : offset + 4]
                rng.shuffle(microstep)
                yield from microstep
