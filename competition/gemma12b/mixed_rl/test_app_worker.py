"""Native App errors distinguish malformed submissions from worker failures."""

import json
import sqlite3
import sys
from textwrap import dedent

import pytest

from competition.gemma12b.mixed_rl import app_reward
from competition.gemma12b.mixed_rl.app_program import app_program


@pytest.fixture
def tasksync_episode(monkeypatch, tmp_path):
    monkeypatch.setenv("HALO_APP_RL_PYTHON", sys.executable)
    monkeypatch.setattr(app_reward, "POOL", tmp_path)
    row = {"source": "tasksync", "fixture": "sample"}
    fixture = tmp_path / "fixtures/tasksync/sample"
    (fixture / "workspace").mkdir(parents=True)
    (fixture / "initial.db").touch()
    (fixture / "env.py").write_text(
        dedent("""\
        class Task_Env:
            def __init__(self, db, workspace):
                pass

            def list_clients(self, page, page_size=20):
                return {"page": page, "page_size": page_size}

            list_clients._tool_info = {"description": "List clients"}
        """)
    )
    return row, app_reward.start_app(row, tmp_path / "episode")


def test_tasksync_call_errors_are_returned_and_a_valid_retry_works(tasksync_episode):
    row, episode = tasksync_episode
    output = app_program(
        row,
        episode,
        "import json\n"
        "print(json.dumps(apis.call('list_clients')))\n"
        "print(json.dumps(apis.call('list_clients', page=1, client_ids=[7])))\n"
        "print(json.dumps(apis.call('missing_tool')))\n"
        "print(json.dumps(apis.call('list_clients', page=1)))\n",
    )
    missing, unexpected, unknown, valid = map(json.loads, output.splitlines())
    assert "missing a required argument: 'page'" in missing["error"]
    assert "unexpected keyword argument 'client_ids'" in unexpected["error"]
    assert "Unknown public TaskSync tool" in unknown["error"]
    assert valid == {"page": 1, "page_size": 20}


def test_awm_automation_grader_skips_non_object_configs(monkeypatch, tmp_path):
    monkeypatch.setenv("HALO_APP_RL_PYTHON", sys.executable)
    monkeypatch.setattr(app_reward, "POOL", tmp_path)
    row = {"source": "awm", "fixture": "task_management_15", "verifier": "verify-5.py"}
    fixture = app_reward.fixture(row)
    fixture.mkdir(parents=True)
    with sqlite3.connect(fixture / "initial.db") as db:
        db.execute("CREATE TABLE rules (trigger_config TEXT, action_config TEXT)")
    (fixture / row["verifier"]).write_text(
        dedent("""\
        import json
        import sqlite3

        def verify_task_completion(initial_db_path, final_db_path, final_answer):
            hired_list_id = 1
            employee_label_id = 2
            with sqlite3.connect(f"file:{final_db_path}?mode=ro", uri=True) as db:
                for trigger, action in db.execute("SELECT * FROM rules ORDER BY rowid"):
                    trigger_config = json.loads(trigger)
                    if trigger_config.get('list_id') != hired_list_id:
                        continue
                    action_config = json.loads(action)
                    if action_config.get('add_label_id') != employee_label_id:
                        continue
                    return {"result": "complete"}
            return {"result": "others"}
        """)
    )
    episode = app_reward.start_app(row, tmp_path / "episode")
    evidence = {"episode_dir": str(episode)}
    with sqlite3.connect(episode / "state.db") as db:
        db.executemany(
            "INSERT INTO rules VALUES (?, ?)",
            [("null", '{"add_label_id": 2}'), ('{"list_id": 1}', "[]")],
        )
    assert app_reward.grade_app(row, evidence) == 0.0

    with sqlite3.connect(episode / "state.db") as db:
        db.execute("INSERT INTO rules VALUES (?, ?)", ('{"list_id": 1}', '{"add_label_id": 2}'))
    assert app_reward.grade_app(row, evidence) == 1.0


def test_awm_appointment_grader_accepts_sqlite_timestamps(monkeypatch, tmp_path):
    monkeypatch.setenv("HALO_APP_RL_PYTHON", sys.executable)
    monkeypatch.setattr(app_reward, "POOL", tmp_path)
    row = {"source": "awm", "fixture": "booking_and_scheduling_13", "verifier": "verify-2.py"}
    fixture = app_reward.fixture(row)
    fixture.mkdir(parents=True)
    with sqlite3.connect(fixture / "initial.db") as db:
        db.execute("CREATE TABLE appointments (start_time TEXT, end_time TEXT)")
    (fixture / row["verifier"]).write_text(
        dedent("""\
        import sqlite3
        from datetime import datetime

        def verify_task_completion(initial_db_path, final_db_path, final_answer):
            with sqlite3.connect(f"file:{final_db_path}?mode=ro", uri=True) as db:
                start_time, end_time = db.execute("SELECT * FROM appointments").fetchone()
            try:
                start = datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S")
                end = datetime.strptime(end_time, "%Y-%m-%d %H:%M:%S")
            except ValueError:
                return {"result": "others"}
            return {"result": "complete" if start < end else "others"}
        """)
    )
    episode = app_reward.start_app(row, tmp_path / "episode")
    evidence = {"episode_dir": str(episode)}
    with sqlite3.connect(episode / "state.db") as db:
        db.execute(
            "INSERT INTO appointments VALUES (?, ?)", ("2026-03-15 09:00:00.000000", "2026-03-15 11:00:00.000000")
        )
    assert app_reward.grade_app(row, evidence) == 1.0

    with sqlite3.connect(episode / "state.db") as db:
        db.execute("UPDATE appointments SET end_time = start_time")
    assert app_reward.grade_app(row, evidence) == 0.0


def test_alert_queue_grader_reads_frozen_inputs_and_submitted_deliverables(monkeypatch, tmp_path):
    monkeypatch.setenv("HALO_APP_RL_PYTHON", sys.executable)
    monkeypatch.setattr(app_reward, "POOL", tmp_path)
    row = {"source": "tasksync", "fixture": "brand_reputation_alert_queue"}
    fixture = app_reward.fixture(row)
    (fixture / "workspace").mkdir(parents=True)
    (fixture / "initial.db").write_text("initial database")
    (fixture / "workspace/brand_tier_1.csv").write_text("monitoring_tier\nstandard\n")
    (fixture / "env.py").write_text(
        dedent("""\
        import csv
        from pathlib import Path

        class Task_Env:
            def __init__(self, db, workspace):
                self.db = Path(db)
                self.workspace = Path(workspace)

            def step(self, answer):
                tiers = []
                for path in sorted(self.workspace.glob("brand_tier_*.csv")):
                    with path.open() as stream:
                        tiers += [row["monitoring_tier"] for row in csv.DictReader(stream)]
                assert tiers == ["standard"]
                assert self.db.read_text() == "episode database"
                assert answer == "final answer"
                assert (self.workspace / "alert_queue.csv").read_text() == "submitted CSV"
                assert (self.workspace / "brand_risk_summary.json").read_text() == "submitted JSON"
                return 0.75, {}
        """)
    )
    episode = app_reward.start_app(row, tmp_path / "episode")
    workspace = episode / "workspace"
    (episode / "state.db").write_text("episode database")
    (workspace / "brand_tier_1.csv").write_text("monitoring_tier\nmodified\n")
    (workspace / "brand_tier_assignments.csv").write_text("tier\nstandard\n")
    (workspace / "alert_queue.csv").write_text("submitted CSV")
    (workspace / "brand_risk_summary.json").write_text("submitted JSON")

    assert app_reward.grade_app(row, {"episode_dir": str(episode), "final_answer": "final answer"}) == 0.75
    assert (workspace / "brand_tier_assignments.csv").read_text() == "tier\nstandard\n"
    assert (workspace / "brand_tier_1.csv").read_text() == "monitoring_tier\nmodified\n"
