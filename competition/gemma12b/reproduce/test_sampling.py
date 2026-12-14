"""Test the reporting boundary between the original run and a clean v6 replay."""

from types import SimpleNamespace

import pytest

from competition.gemma12b.mixed_rl import pool
from competition.gemma12b.reproduce import audit_data as audit


def test_task_counts_separate_partial_from_zero_exclusions():
    screen = {"attempts": 8, "successes": 0}
    rows = [{"id": uid, "metadata": {"difficulty_measurement": screen}} for uid in ("zero", "partial", "boundary")]
    labels = SimpleNamespace(levels={r["id"]: "hard" for r in rows})
    scores = SimpleNamespace(excluded={"zero"}, tasksync_below_one={"zero", "partial"})
    early = audit.screen_counts(rows, labels, scores, strict=False)
    strict = audit.screen_counts(rows, labels, scores)
    assert early["eligible"] == early["eligible_on_partial_credit_only"] == 2
    assert strict["eligible"] == strict["eligible_on_partial_credit_only"] == 1
    assert strict["zero_reward_excluded"] == strict["additional_tasksync_excluded"] == 1
    assert strict["excluded"] == 2


def test_observed_filter_requires_a_saved_draw_and_update(tmp_path, monkeypatch):
    def draw(rows, labels, scores, step, first_strict_round, policy):
        manifest = {
            "step": step,
            "policy": policy,
            "groups": [{"id": "kept" if step + 1 >= first_strict_round else "weak"}],
        }
        if step + 1 >= first_strict_round:
            manifest["tasksync_min_one_from_round"] = first_strict_round
        return manifest

    rows = [{"id": key, "source": "tasksync"} for key in ("weak", "kept")]
    scores = SimpleNamespace(tasksync_below_one={"weak"})
    monkeypatch.setattr(audit, "draw", draw)
    monkeypatch.setattr(pool, "actor_rows", lambda *_: [])

    def report():
        return audit.verify_history(tmp_path, rows, None, scores, 19)

    history = tmp_path / "checkpoints/history"
    history.mkdir(parents=True)
    for step in range(19):
        folder = tmp_path / "rounds" / f"round-{step}"
        folder.mkdir(parents=True)
        saved = draw(rows, None, scores, step, 19, "actor")
        saved["support_role_guidance"] = dict.fromkeys(
            audit.support_prompt.SUPPORT_DOMAINS,
            "v5" if step < 18 else audit.support_prompt.SUPPORT_ROLE_GUIDANCE_VERSION,
        )
        raw = pool.canonical(saved)
        (folder / "round.json").write_bytes(raw)
        (folder / "actor.jsonl").write_bytes(b"")
        if step == 17:
            assert report()["first_observed_strict_round"] is None
        if step == 18:
            assert report()["first_observed_strict_round"] == 19
            assert report()["first_completed_strict_update"] is None
        # Simulate a round with no training signal. Round and update counters can differ.
        (history / f"round-{step}.json").write_bytes(
            pool.canonical(
                {
                    "round": step,
                    "metrics": {"updated": step != 0},
                    "next_update": step,
                    "manifest_sha256": pool.digest(raw),
                }
            )
        )
    result = report()
    assert result["tasksync_below_one_groups"] == 18
    assert result["first_completed_strict_update"] == 18
    with pytest.raises(ValueError, match="filter differs"):
        audit.verify_history(tmp_path, rows, None, scores, 1)
    (tmp_path / "rounds/round-18/actor.jsonl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Actor inputs"):
        report()
