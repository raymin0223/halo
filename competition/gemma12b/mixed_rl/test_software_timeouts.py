"""Verify that a bound SWE deadline is inconclusive for exactly its original round."""

import json
from pathlib import Path

import pytest

from competition.gemma12b.mixed_rl import patches, rewards
from competition.gemma12b.mixed_rl.oprd_replay import SWE_TEST_TIMEOUT
from competition.gemma12b.mixed_rl.pool import DOMAINS, digest, draw
from competition.gemma12b.mixed_rl.routing import RouteLabels

TASK = {"id": "issue", "source": "swe_smith", "env": {"dataset_revision": "revision"}}


def setup_fixture(tmp_path, monkeypatch):
    pin = {"dataset_revision": "revision", "fixture_sha256": "fixture"}
    monkeypatch.setattr(patches, "BASE", tmp_path)
    monkeypatch.setattr(patches, "native_inputs", lambda _: ({}, pin))
    monkeypatch.setattr(patches, "grade", lambda _, record: record["raw"])
    return pin


def timed_out(receipt, patch, pin):
    logs = receipt.with_name(f"logs-{receipt.stem}")
    logs.mkdir()
    (logs / "native-receipt.json").write_text(
        json.dumps(
            {"status": "timeout", "source_timeout": 240, "binding": pin, "patch_sha256": digest(patch.encode())}
        )
    )


def test_patch_reuses_only_diagnostics_with_a_valid_native_verdict(tmp_path, monkeypatch):
    pin = setup_fixture(tmp_path, monkeypatch)
    key = digest(patches.canonical([TASK["id"], "revision", patches.NATIVE_TEST_SECONDS]))
    cache = tmp_path / "software" / "patch-cache" / key
    for text, valid in (("bound patch", True), ("wrong binding", False)):
        patch_hash = digest(text.encode())
        target = cache / "diagnostics" / patch_hash / "native-receipt.json"
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps({"binding": pin if valid else {}, "patch_sha256": patch_hash}))

    def grade(task, evidence):
        report = evidence["report"]
        if report["binding"] != pin or report["patch_sha256"] != evidence["patch_sha256"]:
            raise ValueError("Unbound native report")
        return 0

    def run(uid, spec, timeout, *, guest_socket):
        jobs = [json.loads(line) for line in spec.read_text().splitlines()]
        assert len(jobs) == 1
        job = jobs[0]
        text = Path(job["patch"]).read_text()
        assert text == "wrong binding"
        patch_hash = digest(text.encode())
        evidence = {"patch": text, "patch_sha256": patch_hash, "report": {"binding": pin, "patch_sha256": patch_hash}}
        Path(job["receipt"]).write_text(json.dumps(evidence))
        return 0

    monkeypatch.setattr(patches, "grade", grade)
    monkeypatch.setattr(patches, "run_worker", run)
    assert patches.grade_patches(TASK, ["bound patch", "wrong binding"]) == [0, 0]
    assert (cache / (digest(b"bound patch") + ".json")).is_file()


def test_native_timeout_skips_the_final_retry_and_can_be_graded_in_future_rounds(tmp_path, monkeypatch):
    pin = setup_fixture(tmp_path, monkeypatch)
    batches = []

    def run(uid, spec, timeout, *, guest_socket):
        entries = [json.loads(line) for line in spec.read_text().splitlines()]
        diffs = [Path(entry["patch"]).read_text() for entry in entries]
        batches.append(diffs)
        for entry, diff in zip(entries, diffs, strict=True):
            receipt = Path(entry["receipt"])
            if diff in {"slow", "slower"} and len(batches) == 1:
                timed_out(receipt, diff, pin)
            else:
                receipt.write_text(json.dumps({"patch": diff, "raw": int(diff == "fast")}))
        return int(len(batches) == 1)

    monkeypatch.setattr(patches, "run_worker", run)
    first = tmp_path / "round-1"
    diffs = ["slow", "fast", "slower", "fail", "slow"]
    with pytest.raises(patches.SWETestTimeout, match=r"source_test deadline \(240 s\)"):
        patches.grade_patches(TASK, diffs, guest_socket="warm", round_folder=first)
    snapshots = list((first / "swe-timeouts").glob("*/*.json"))
    assert len(snapshots) == 2
    # Final grading can read timeouts written in either the current or the legacy format.
    proof = snapshots[0]
    proof.rename(proof.parent.with_suffix(".json"))
    with pytest.raises(patches.SWETestTimeout):
        patches.grade_patches(TASK, diffs, round_folder=first)
    assert patches.grade_patches(TASK, diffs, round_folder=first, allow_timeouts=True) == [None, 1, None, 0, None]
    assert batches == [diffs[:-1]]
    assert patches.grade_patches(TASK, diffs, round_folder=tmp_path / "round-2") == [0, 1, 0, 0, 0]
    assert batches == [diffs[:-1], ["slow", "slower"]]


@pytest.mark.parametrize("status, complete_peer", [(1, False), (137, True)])
def test_bound_timeout_does_not_hide_infrastructure_failure(tmp_path, monkeypatch, status, complete_peer):
    pin = setup_fixture(tmp_path, monkeypatch)

    def run(uid, spec, timeout, *, guest_socket):
        slow, peer = [json.loads(line) for line in spec.read_text().splitlines()]
        timed_out(Path(slow["receipt"]), "slow", pin)
        if complete_peer:
            Path(peer["receipt"]).write_text(json.dumps({"patch": "peer", "raw": 1}))
        return status

    monkeypatch.setattr(patches, "run_worker", run)
    with pytest.raises(RuntimeError, match="Native SWE batch incomplete"):
        patches.grade_patches(TASK, ["slow", "peer"], round_folder=tmp_path, allow_timeouts=True)


def test_incomplete_native_batch_preserves_verified_peer_scores(tmp_path, monkeypatch):
    pin = setup_fixture(tmp_path, monkeypatch)

    def run(uid, spec, timeout, *, guest_socket):
        for line in spec.read_text().splitlines():
            job = json.loads(line)
            patch, receipt = Path(job["patch"]).read_text(), Path(job["receipt"])
            if patch == "slow":
                timed_out(receipt, patch, pin)
            elif patch == "bad-receipt":
                receipt.write_text(json.dumps({"patch": "different", "raw": 1}))
            elif patch in {"right", "wrong"}:
                receipt.write_text(json.dumps({"patch": patch, "raw": int(patch == "right")}))
        return 1

    monkeypatch.setattr(patches, "run_worker", run)
    tasks = [{**TASK, "domain": "software"}, *[{"id": d, "domain": d} for d in DOMAINS if d != "software"]]
    labels = RouteLabels.from_levels(tasks, {t["id"]: "medium" for t in tasks})
    diffs = ["bad-receipt", "right", "slow", "wrong", "missing", "right"]
    manifest = draw("release", tasks, "policy", 0, each=1, generations=len(diffs), difficulty=labels)
    group = next(g for g in manifest["groups"] if g["domain"] == "software")
    manifest["groups"] = [group]
    receipts = [
        {
            "step": 0,
            "release": "release",
            "policy": "policy",
            "id": group["id"],
            "group": group["group"],
            "loop_num_passes": group["loop_num_passes"],
            **rollout,
            "evidence": {"patch": patch, "assistant_output_tokens": [1]},
        }
        for rollout, patch in zip(group["rollouts"], diffs, strict=True)
    ]
    (graded,) = rewards.adjudicate(manifest, tasks, receipts, workers=1, round_folder=tmp_path / "round")
    assert graded["status"] == "update"
    bad, right, slow, wrong, missing, duplicate = graded["outcomes"]
    assert right == duplicate == {"raw": 1, "reward": 1, "advantage": 1 - 2 / 3}
    assert wrong == {"raw": 0, "reward": 0, "advantage": -2 / 3}
    assert slow == {"error": SWE_TEST_TIMEOUT}
    assert bad == missing == {"error": "RuntimeError: Native SWE batch incomplete for issue (worker exit 1)"}


@pytest.mark.parametrize("binding, patch", [({"dataset_revision": "other"}, "slow"), (None, "another patch")])
def test_unbound_timeout_can_still_retry(tmp_path, monkeypatch, binding, patch):
    pin = setup_fixture(tmp_path, monkeypatch)
    calls = []

    def run(uid, spec, timeout, *, guest_socket):
        calls.append(True)
        receipt = Path(json.loads(spec.read_text())["receipt"])
        timed_out(receipt, patch, pin if binding is None else binding)
        return 1

    monkeypatch.setattr(patches, "run_worker", run)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="Native SWE batch incomplete"):
            patches.grade_patches(TASK, ["slow"], round_folder=tmp_path / "round")
    assert len(calls) == 2
    assert not (tmp_path / "round/swe-timeouts").exists()
