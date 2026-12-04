"""Select every declared native test when the fixture has verified subset controls."""

import json
import os
from collections import Counter
from pathlib import Path

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, session, items):
    spec = json.loads(Path(os.environ["HALO_SWE_GATE_SPEC"]).read_bytes())
    required = set(spec["fail_to_pass"]) | set(spec["pass_to_pass"])
    seen = Counter(item.nodeid for item in items)
    if session.testsfailed or not required or any(seen[node] != 1 for node in required):
        return
    dropped = [item for item in items if item.nodeid not in required]
    items[:] = [item for item in items if item.nodeid in required]
    if dropped:
        config.hook.pytest_deselected(items=dropped)
