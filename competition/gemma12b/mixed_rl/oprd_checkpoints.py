"""Rotate owned OPRD checkpoints after publishing a complete successor and its round record."""

import fcntl
import json
import shutil
import warnings
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from competition.gemma12b.mixed_rl.pool import atomic, canonical, digest
from competition.gemma12b.native_e4b import is_stock_e4b

RECOVERY_UPDATE_INTERVAL = 2
PERMANENT_UPDATE_INTERVAL = 20


def _read(path):
    return json.loads(path.read_bytes())


def modeling_file(config):
    """Return the local model module declared by the checkpoint config."""
    if is_stock_e4b(config):
        return None
    target = config.get("auto_map", {}).get("AutoModelForImageTextToText", "")
    module, _, class_name = target.partition(".")
    if module not in {"modeling_looped_gemma", "modeling_looped_e4b"} or not class_name.isidentifier():
        raise ValueError("Expected a local Inkling Gemma model in AutoModelForImageTextToText")
    return f"{module}.py"


def _check_files(path):
    config = path / "config.json"
    if path.is_symlink() or config.is_symlink() or not config.is_file() or not config.stat().st_size:
        raise ValueError(f"Incomplete OPRD model or optimizer in {path}")
    files = [
        "optimizer.pt",
        "oprd_update.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "processor_config.json",
    ]
    metadata = _read(config)
    module = modeling_file(metadata)
    if module is not None:
        files.extend(("loop_readers.py", module))
        if module == "modeling_looped_e4b.py" and (
            "inkling_arch_version" in metadata or (path / "inkling_layout.py").exists()
        ):
            files.append("inkling_layout.py")
    index = path / "model.safetensors.index.json"
    if index.exists():
        if index.is_symlink():
            raise ValueError(f"Unexpected symlink in weight index: {index}")
        shards = set(_read(index)["weight_map"].values())
        if not shards or any(Path(s).name != s or not s.endswith(".safetensors") for s in shards):
            raise ValueError(f"Invalid weight index in {path}")
        files.extend(shards)
    else:
        files.append("model.safetensors")
    if any((path / f).is_symlink() or not (path / f).is_file() or not (path / f).stat().st_size for f in files):
        raise ValueError(f"Incomplete OPRD model or optimizer in {path}")


class CheckpointRun:
    """The caller holds the run lock from selecting the student through atomic checkpoint publication."""

    def __init__(
        self,
        root,
        base,
        recipe_id,
        *,
        recovery_interval=RECOVERY_UPDATE_INTERVAL,
        milestone_evaluated=None,
        keep_eval_checkpoints=False,
        archive_model_every=None,
        latest_optimizer_only=False,
    ):
        self.root, self.base = root, base
        self.recovery_interval = recovery_interval
        self.milestone_evaluated = milestone_evaluated
        owner = root / "owner.json"
        new_owner = not owner.exists()
        if new_owner:
            if any(root.iterdir()):
                raise ValueError(f"Checkpoint directory already contains unowned files: {root}")
            info = {"recipe": recipe_id, "base": str(base), "id": uuid4().hex}
        else:
            info = _read(owner)
        if (info["recipe"], info["base"]) != (recipe_id, str(base)):
            raise ValueError("Checkpoint run belongs to a different base or recipe")
        enable_milestone_retention = keep_eval_checkpoints and not info.get("keep_eval_checkpoints", False)
        if enable_milestone_retention:
            info["keep_eval_checkpoints"] = True
        if archive_model_every is not None and archive_model_every < 1:
            raise ValueError("The model archive interval must be positive")
        change_archive_interval = archive_model_every is not None and archive_model_every != info.get("archive_model_every")
        if change_archive_interval:
            info["archive_model_every"] = archive_model_every
        enable_latest_optimizer_only = latest_optimizer_only and not info.get("latest_optimizer_only", False)
        if enable_latest_optimizer_only:
            info["latest_optimizer_only"] = True
        if new_owner or enable_milestone_retention or change_archive_interval or enable_latest_optimizer_only:
            atomic(owner, canonical(info))
        self.owner_id = info["id"]
        self.keep_eval_checkpoints = info.get("keep_eval_checkpoints", False)
        self.archive_model_every = info.get("archive_model_every")
        self.latest_optimizer_only = info.get("latest_optimizer_only", False)
        self.history = root / "history"
        if self.history.is_symlink():
            raise ValueError("Unexpected symlink in checkpoint history")
        self.history.mkdir(exist_ok=True)
        self.records = {}
        self.update = 0
        logs = sorted(self.history.glob("round-*.json"), key=lambda p: int(p.stem.removeprefix("round-")))
        for number, log in enumerate(logs):
            record = _read(log)
            if (
                log.name != f"round-{number}.json"
                or record["round"] != number
                or record["next_update"] != self.update + 1
            ):
                raise ValueError(f"Checkpoint history is out of sequence at {log}")
            self.records[number] = record
            if record["metrics"]["updated"]:
                self.update += 1
        self.next_round = len(self.records)
        pending = self.root / "pending.json"
        if pending.exists():
            p = _read(pending)
            if p["round"] in self.records:
                if self.records[p["round"]]["manifest_sha256"] != p["manifest_sha256"]:
                    raise ValueError("Conflicting published and pending round")
                pending.unlink()
            elif self.path(p["next_update"]).exists():
                self.finish_round()
        if self.update:
            latest = next(r for r in reversed(self.records.values()) if r["metrics"]["updated"])
            self._check_owned(self.student, latest)
            _check_files(self.student)
            self._prune()

    def path(self, update):
        return self.root / f"update-{update}"

    @property
    def student(self):
        return self.path(self.update) if self.update else self.base

    def begin_round(self, manifest):
        step = manifest["step"]
        identity = digest(canonical(manifest))
        if step in self.records:
            if self.records[step]["manifest_sha256"] != identity:
                raise ValueError("This round was already completed with a different manifest")
            return None
        if step != self.next_round:
            raise ValueError(f"Expected rollout round {self.next_round}, got {step}")
        p = {"round": step, "policy": manifest["policy"], "manifest_sha256": identity, "next_update": self.update + 1}
        journal = self.root / "pending.json"
        target = self.path(p["next_update"])
        if journal.exists() and _read(journal) != p:
            raise ValueError("Retry the pending round with its original manifest")
        if target.exists() or target.is_symlink():
            raise ValueError(f"Checkpoint path already exists: {target}")
        atomic(journal, canonical(p))
        return target

    def finish_round(self):
        """Call after a successful updater exit. A skipped optimizer step leaves no target directory."""
        journal = self.root / "pending.json"
        p = _read(journal)
        number = p["next_update"]
        if p["round"] != self.next_round or number != self.update + 1:
            raise ValueError("Pending round sequence is inconsistent")
        target = self.path(number)
        if target.is_symlink():
            raise ValueError(f"Refusing a symlink checkpoint: {target}")
        if target.exists():
            _check_files(target)
            report = _read(target / "oprd_update.json")
            if report["updated"] is not True or (report["update"], report["round"], report["policy"]) != (
                number,
                p["round"],
                p["policy"],
            ):
                raise ValueError("New checkpoint does not belong to the pending update")
            atomic(target / ".oprd-owner", self._tag(p))
        else:
            report = {"updated": False, "tokens": 0}
        record = {**p, "metrics": report}
        if report["updated"]:
            record["checkpoint_inode"] = target.stat().st_ino
        atomic(self.history / f"round-{p['round']}.json", canonical(record))
        self.records[p["round"]] = record
        self.next_round += 1
        self.update += report["updated"]
        journal.unlink()
        self._prune()
        return record

    def _tag(self, record):
        return canonical([self.owner_id, record["manifest_sha256"]])

    def _check_owned(self, path, record):
        tag = path / ".oprd-owner"
        if (
            path.is_symlink()
            or not tag.is_file()
            or tag.read_bytes() != self._tag(record)
            or _read(path / "oprd_update.json") != record["metrics"]
        ):
            raise ValueError(f"Unrecognized checkpoint: {path}")

    def _prune(self):
        recovery = None
        if not self.keep_eval_checkpoints and not self.latest_optimizer_only:
            recovery = self.update // self.recovery_interval * self.recovery_interval
        for r in self.records.values():
            n = r["next_update"]
            if not r["metrics"]["updated"] or n in (recovery, self.update):
                continue
            if not self.latest_optimizer_only and n % PERMANENT_UPDATE_INTERVAL == 0 and (
                self.keep_eval_checkpoints or self.milestone_evaluated is None or not self.milestone_evaluated(n)
            ):
                continue
            path = self.path(n)
            trash = self.root / f".retired-{self.owner_id}-{n}"
            if path.exists() or path.is_symlink():
                try:
                    self._check_owned(path, r)
                except (ValueError, OSError):
                    warnings.warn(f"Leaving a modified checkpoint at {path}", stacklevel=2)
                    continue
                if self.archive_model_every and n % self.archive_model_every == 0:
                    (path / "optimizer.pt").unlink(missing_ok=True)
                    continue
                if trash.exists() or trash.is_symlink():
                    warnings.warn(f"Leaving occupied retirement path {trash}", stacklevel=2)
                    continue
                path.rename(trash)
            if trash.exists() and not trash.is_symlink() and trash.stat().st_ino == r["checkpoint_inode"]:
                shutil.rmtree(trash)


@contextmanager
def checkpoint_run(
    run_dir: Path,
    base: Path,
    recipe_id: str,
    *,
    recovery_interval=RECOVERY_UPDATE_INTERVAL,
    milestone_evaluated=None,
    keep_eval_checkpoints=False,
    archive_model_every=None,
    latest_optimizer_only=False,
):
    """Open or resume the experiment's isolated checkpoint ledger; serialize duplicate invocations."""
    run_dir, base = run_dir.resolve(), base.resolve()
    root = run_dir / "checkpoints"
    if root.is_symlink() or root.is_relative_to(base) or base.is_relative_to(root):
        raise ValueError("The run checkpoint tree and initial model must be disjoint")
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".oprd-checkpoints.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        root.mkdir(exist_ok=True)
        yield CheckpointRun(
            root,
            base,
            recipe_id,
            recovery_interval=recovery_interval,
            milestone_evaluated=milestone_evaluated,
            keep_eval_checkpoints=keep_eval_checkpoints,
            archive_model_every=archive_model_every,
            latest_optimizer_only=latest_optimizer_only,
        )
