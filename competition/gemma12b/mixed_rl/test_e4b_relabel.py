"""Two queue consumers must grade every seed and only retry ungraded work."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock

import pytest

from competition.gemma12b.mixed_rl import e4b_relabel, pool


def test_readers_share_queue_lock_and_block_publication(tmp_path):
    lock = tmp_path / ".run.lock"
    with e4b_relabel.claim(lock, shared=True) as first, e4b_relabel.claim(lock, shared=True) as second:
        assert first and second
        with e4b_relabel.claim(lock) as publisher:
            assert not publisher
    with e4b_relabel.claim(lock) as publisher:
        assert publisher
        with e4b_relabel.claim(lock, shared=True) as worker:
            assert not worker


def test_shared_workers_score_all_seeds_and_retry_only_missing_grades(tmp_path):
    tasks = (("all_wrong", "app"), ("all_correct", "support"), ("mixed", "app"), ("retry", "support"))
    entries = [
        {"row": {"id": uid, "domain": domain, "source": domain}, "prior_level": "easy", "origin": "retained"}
        for uid, domain in tasks
    ]
    payload = b"".join(pool.canonical(entry) + b"\n" for entry in entries)
    (tmp_path / "queue.jsonl").write_bytes(payload)
    e4b_relabel.write(
        tmp_path / "plan.json",
        {
            "release": "fixture",
            "entries_sha256": pool.digest(payload),
            "seeds": sorted(e4b_relabel.SEEDS),
            "domains": dict(Counter(domain for _, domain in tasks)),
        },
    )
    calls = Counter()
    lock = Lock()
    simultaneous = Barrier(8)

    def evaluate(row, seed, folder):
        uid = row["id"]
        with lock:
            calls[uid, seed] += 1
            count = calls[uid, seed]
        if uid == "all_wrong":
            simultaneous.wait(timeout=5)
        if uid == "retry" and seed == 42 and count == 1:
            raise RuntimeError("temporary grader failure")
        return {"reward": int(uid == "all_correct" or (uid in ("mixed", "retry") and seed < 46))}

    with ThreadPoolExecutor(2) as peers:
        first = peers.submit(e4b_relabel.work, tmp_path, evaluate, workers=8)
        second = peers.submit(e4b_relabel.work, tmp_path, evaluate, workers=8)
        first.result()
        second.result()
    e4b_relabel.work(tmp_path, evaluate, workers=8)
    assert calls == {(uid, seed): 1 for uid, _ in tasks for seed in e4b_relabel.SEEDS}
    e4b_relabel.report(tmp_path)
    reports = {row["id"]: row for row in pool.lines(tmp_path / "by-task.jsonl")}
    assert reports["all_wrong"]["status"] == "exclude_0_of_8"
    assert reports["all_correct"]["status"] == "exclude_8_of_8"
    assert reports["mixed"]["difficulty"] == "medium"
    assert reports["retry"]["graded"] == 7
    assert reports["retry"]["status"] == "ungraded"
    assert reports["retry"]["difficulty"] is None

    e4b_relabel.work(tmp_path, evaluate, workers=8, attempt=2)
    assert calls["retry", 42] == 2
    assert sum(calls.values()) == 33
    e4b_relabel.report(tmp_path)
    reports = {row["id"]: row for row in pool.lines(tmp_path / "by-task.jsonl")}
    assert reports["retry"]["graded"] == 8
    assert reports["retry"]["difficulty"] == "medium"


def test_single_seed_retries_can_fill_all_rollout_workers(tmp_path, monkeypatch):
    rows = [{"id": f"support-{index}", "domain": "support"} for index in range(8)]
    monkeypatch.setattr(e4b_relabel, "load", lambda queue: ({}, [{"row": row} for row in rows], "plan"))
    for row in rows:
        folder = e4b_relabel.task_dir(tmp_path, row)
        for seed in sorted(e4b_relabel.SEEDS - {42}):
            e4b_relabel.write(folder / f"{seed}.json", {"reward": 0})
        e4b_relabel.write(folder / "42-error-1.json", {"error_type": "Timeout"})

    simultaneous = Barrier(8)

    def evaluate(row, seed, folder):
        assert seed == 42
        simultaneous.wait(timeout=5)
        return {"reward": 1}

    e4b_relabel.work(tmp_path, evaluate, workers=8, attempt=2)
    for row in rows:
        receipt = e4b_relabel.task_dir(tmp_path, row) / "42.json"
        assert e4b_relabel.read(receipt)["reward"] == 1


@pytest.mark.parametrize(
    ("graded", "wins", "status", "difficulty"),
    [
        (6, 4, "eligible", "easy"),
        (7, 0, "exclude_0_of_7", "hard"),
        (7, 7, "exclude_7_of_7", None),
        (5, 3, "exclude_too_few_grades", None),
    ],
)
def test_label_uses_valid_denominator_after_skipping_length_limits(tmp_path, graded, wins, status, difficulty):
    row = {"id": "support", "domain": "support", "source": "areal-tau2"}
    entry = {"row": row, "prior_level": "medium", "origin": "retained"}
    folder = e4b_relabel.task_dir(tmp_path, row)
    for i, seed in enumerate(sorted(e4b_relabel.SEEDS)):
        if i < graded:
            e4b_relabel.write(
                folder / f"{seed}.json",
                {"id": "support", "domain": "support", "seed": seed, "plan_sha256": "plan", "reward": int(i < wins)},
            )
        else:
            e4b_relabel.write(
                folder / f"{seed}-error-1.json",
                {"error_type": "CustomerLengthLimit", "error": "Customer reached max output tokens"},
            )
    actual = e4b_relabel.score_task(tmp_path, "plan", entry)
    assert (actual["graded"], actual["successes"], actual["status"], actual["difficulty"]) == (
        graded,
        wins,
        status,
        difficulty,
    )
    assert set(actual["skipped_seeds"].values()) == {"customer_length_limit"}
    assert actual["ungraded_seeds"] == []
    assert e4b_relabel.seeds_to_run(folder, 2) == []


def test_retry_distinguishes_legacy_context_error_from_transient_failure(tmp_path):
    context_error = (
        "Traceback (most recent call last):\n"
        '  File "eval.py", line 1, in evaluate\n'
        "litellm.exceptions.ContextWindowExceededError: Prompt too long.\n"
        "Additional details.\n"
    )
    timeout = (
        context_error
        + "\nDuring handling of the above exception, another exception occurred:\n\n"
        + "Traceback (most recent call last):\nlitellm.exceptions.Timeout: Request timed out.\n"
    )
    e4b_relabel.write(tmp_path / "42-error-1.json", {"exception": context_error})
    e4b_relabel.write(tmp_path / "43-error-1.json", {"exception": timeout})
    assert e4b_relabel.saved_failure(tmp_path, 42) == "context_window_exceeded"
    assert e4b_relabel.seeds_to_run(tmp_path, 2) == list(range(43, 50))

    for seed in (44, 45):
        e4b_relabel.write(tmp_path / f"{seed}-error-1.json", {"error_type": "CustomerLengthLimit"})
    assert e4b_relabel.seeds_to_run(tmp_path, 2) == []
    e4b_relabel.write(tmp_path / "46-error-2.json", {"error_type": "CustomerLengthLimit"})
    assert not e4b_relabel.can_run(tmp_path, 46, 1)


@pytest.mark.parametrize(
    ("retry_error", "expected_status", "failed_seeds"),
    [("Timeout", "exclude_retry_failed", [49]), ("CustomerLengthLimit", "eligible", [])],
)
def test_failed_retry_excludes_task_but_generation_limit_uses_valid_grades(
    tmp_path, retry_error, expected_status, failed_seeds
):
    row = {"id": "support", "domain": "support", "source": "areal-tau2"}
    entry = {"row": row, "prior_level": "medium", "origin": "retained"}
    folder = e4b_relabel.task_dir(tmp_path, row)
    for seed in range(42, 49):
        e4b_relabel.write(
            folder / f"{seed}.json",
            {"id": "support", "domain": "support", "seed": seed, "plan_sha256": "plan", "reward": int(seed < 45)},
        )
    e4b_relabel.write(folder / "49-error-1.json", {"error_type": "Timeout"})
    assert e4b_relabel.seeds_to_run(folder, 2) == [49]

    e4b_relabel.write(folder / "49-error-2.json", {"error_type": retry_error})
    report = e4b_relabel.score_task(tmp_path, "plan", entry)
    assert report["status"] == expected_status
    assert report["failed_retry_seeds"] == failed_seeds
    assert e4b_relabel.seeds_to_run(folder, 3) == []
