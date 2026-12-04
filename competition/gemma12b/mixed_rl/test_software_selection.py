"""Ensure a source-native subset drops only unscored tests with complete, unique required IDs."""

import json
from types import SimpleNamespace

import pytest

from competition.gemma12b.mixed_rl.software_pytest_required import pytest_collection_modifyitems
from competition.gemma12b.mixed_rl.software_selection import observed


@pytest.mark.parametrize(
    "nodes, expected",
    [
        (["p2p", "extra", "f2p"], ["p2p", "f2p"]),
        (["extra", "f2p"], ["extra", "f2p"]),
        (["p2p", "extra", "f2p", "f2p"], ["p2p", "extra", "f2p", "f2p"]),
    ],
)
def test_unique_required_nodes(tmp_path, monkeypatch, nodes, expected):
    file = tmp_path / "gate.json"
    file.write_text(json.dumps({"fail_to_pass": ["f2p"], "pass_to_pass": ["p2p"]}))
    monkeypatch.setenv("HALO_SWE_GATE_SPEC", str(file))
    items = [SimpleNamespace(nodeid=k) for k in nodes]
    config = SimpleNamespace(hook=SimpleNamespace(pytest_deselected=lambda items: None))
    pytest_collection_modifyitems(config, SimpleNamespace(testsfailed=0), items)
    assert [i.nodeid for i in items] == expected


def test_comparison_needs_all_phases():
    row = {"FAIL_TO_PASS": ["bug"], "PASS_TO_PASS": []}
    report = {
        "gate": {"observed": {"bug": {"setup": "passed", "call": "failed"}}},
        "native": {
            "tests_status": {
                "FAIL_TO_PASS": {"success": [], "failure": ["bug"]},
                "PASS_TO_PASS": {"success": [], "failure": []},
            }
        },
    }
    with pytest.raises(ValueError, match="Incomplete phase"):
        observed(report, row)
