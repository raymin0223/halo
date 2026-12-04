"""Exercise both native graders and probe the workspace kernel's isolation."""

# ruff: noqa: T201

import json
import tempfile
from pathlib import Path
from time import monotonic

try:
    from .app_program import app_program
    from .app_reward import POOL, app_action, app_tools, fixture, grade_app, start_app, worker
except ImportError:
    from app_program import app_program
    from app_reward import POOL, app_action, app_tools, fixture, grade_app, start_app, worker


def smoke():
    output = {}
    with tempfile.TemporaryDirectory() as parent:
        root = Path(parent)
        for source, group in (("awm", "e_commerce_33"), ("tasksync", "ad_inventory_pricing_optimization")):
            row = {"source": source, "fixture": group, "verifier": "verify-3.py"}
            ep = start_app(row, root / source)
            ev = {"episode_dir": str(ep), "final_answer": ""}
            t = monotonic()
            initial = grade_app(row, ev)
            grading_seconds = monotonic() - t
            if source == "awm":
                cell = """
from pathlib import Path
try:
    Path("../state.db").read_bytes()
except PermissionError:
    print("isolated")
route = "/api/user/addresses"
assert route in apis.list()
assert "operation" in apis.describe(route, "post")
initial_request = apis.request("GET",route)
assert initial_request["status"] == 200
updated = apis.request("POST",route,body={"line1":"1234 Elm Street","line2":"Apt 5B",
    "city":"Springfield","state":"IL","postal_code":"62704","set_as_default_shipping":True})
after = apis.request("GET",route)
assert after["status"] == 200 and "1234 Elm Street" in str(after["body"])
print(updated["status"])
"""
                assert app_program(row, ep, cell).strip() == "isolated\n200"
                output["awm_python_cell"] = {"http_calls": ["GET", "POST", "GET"], "same_episode": True}
                final = grade_app(row, ev)
            else:
                program = """
from pathlib import Path
first = apis.call("list_shows", page=1, page_size=1)
second = apis.call("list_shows", page=2, page_size=1)
assert first and second and first != second
Path("cell-check.txt").write_text("ready")
print("two pages")
"""
                assert app_program(row, ep, program).strip() == "two pages"
                assert (ep / "workspace/cell-check.txt").read_text() == "ready"
                output["tasksync_python_cell"] = {"tool_calls": 2, "workspace_write": True}
                assert "list_shows" in app_tools(row, ep)
                shows = app_action(row, ep, name="list_shows", arguments={"page": 1, "page_size": 1})
                assert shows
                probe = """
import os, socket
from pathlib import Path
checks = []
for fn in [lambda: Path('../state.db').read_bytes(), lambda: Path('/etc/passwd').read_bytes(),
           lambda: socket.socket(), lambda: os.fork()]:
    try:
        fn()
    except PermissionError:
        checks.append(True)
    else:
        checks.append(False)
print(checks)
"""
                isolation = app_action(row, ep, name="workspace_python", arguments={"python": probe})
                assert isolation.strip() == "[True, True, True, True]"
                final = worker("sync_positive_control", ep, fixture(row), fixture(row) / "env.py")
            assert initial == 0 and final == 1
            output[source] = {
                "fixture": group,
                "noop": initial,
                "solved": final,
                "cold_grade_wall_seconds": round(grading_seconds, 3),
            }
        output["workspace_isolation"] = [
            "private database read denied",
            "host file read denied",
            "network socket denied",
            "fork denied",
        ]
    (POOL / "smoke.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output))


if __name__ == "__main__":
    smoke()
