"""Recreate the first v6 draw on CPU and verify the original manifest and actor inputs."""

import argparse
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from competition.gemma12b.mixed_rl import oprd100
from competition.gemma12b.reproduce import dataset

EXPECTED = {
    "round.json": "7d08a3a58b541b018c4aab3dda93dd636155c55b161369e353054e7366018289",
    "actor.jsonl": "05f5be4124b8a82ae8c64450214ef873323eac889c6915ebb03255f40b714468",
}
HISTORICAL = {
    "round.json": "23932c3f7ef22b96d9d98a2911b3f2020b50a108a637436e8f9574aabf130400",
    "actor.jsonl": "3701007549d17e19e3a1867561006802029df36c4e325c54e872644f5627924f",
}


def verify(student, *, historical=False):
    expected = HISTORICAL if historical else EXPECTED
    state = SimpleNamespace(next_round=0, student=student, update=0, records={})
    with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        root = Path(tmp)
        oprd100.draw_next(
            state,
            root,
            student_model=oprd100.E4B_INKLING_ARCH_V6_MODEL,
            problems_per_round=32,
            exclude_zero_of_eight=True,
            tasksync_min_one_from_round=19 if historical else 1,
            no_swe=True,
            no_swe_release=dataset.RELEASE,
            depth_counts=(12, 20, 0),
            depth_difficulty_weight=0.2,
        )
        for name, digest in expected.items():
            dataset.checked(name, (root / "rounds/round-0" / name).read_bytes(), digest)
    return expected.copy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", action="store_true", help="Check the original run's first draw")
    hashes = verify(dataset.RECORD / "models/looped-gemma-4-E4B-it-arch-v6", historical=parser.parse_args().historical)
    print(json.dumps(hashes, indent=2))  # noqa: T201
