"""Paired mean@4 over complete task episodes at one fixed recurrent depth."""

import copy

import pytest

from competition.gemma12b import oprd_quick_eval as quick


@pytest.fixture
def trials(monkeypatch):
    panel = {domain: [{"id": "a"}, {"id": "b"}] for domain in quick.DOMAINS}
    monkeypatch.setattr(quick, "panel", lambda: panel)
    return {str(seed): {domain: {"a": 0, "b": 1} for domain in panel} for seed in quick.TRIAL_SEEDS}


def test_paired_official_means(trials):
    after = copy.deepcopy(trials)
    after["42"]["app"]["a"] = 1
    result = quick.comparison(trials, after)
    assert result["app"]["trials_per_checkpoint"] == 8
    assert result["app"]["per_task_mean_at_4"]["a"]["step20"] == 0.25
    assert result["app"]["mean_at_4"] == {"step0": 0.5, "step20": 0.625, "delta": 0.125}
    assert result["support"]["mean_at_4"]["delta"] == 0


def test_incomplete_trial_is_never_averaged(trials):
    trials["45"]["research"].pop("a")
    with pytest.raises(ValueError, match="incomplete"):
        quick.comparison(trials, trials)
    trials.pop("45")
    with pytest.raises(ValueError, match="seeds"):
        quick.validate_trials(trials)
