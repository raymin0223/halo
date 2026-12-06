"""Append grading failures to the run's diagnostic journal as they occur."""

import fcntl
import logging
import os
import traceback
from datetime import UTC, datetime
from uuid import uuid4

from competition.gemma12b.mixed_rl.pool import canonical


class GradingDiagnostics:
    def __init__(self, round_path, receipts_path):
        round_path = round_path.resolve()
        folder = round_path.parent
        if folder.name.startswith("round-") and folder.parent.name == "rounds":
            folder = folder.parent.parent
        self.path = (folder / "grading-errors.jsonl").resolve()
        self.context = {
            "attempt": uuid4().hex,
            "manifest": str(round_path),
            "receipts": str(receipts_path.resolve()),
        }

    def record(self, event, *, exception=None, **context):
        entry = {**self.context, **context, "event": event, "time": datetime.now(UTC).isoformat()}
        if exception is not None:
            entry["traceback"] = [
                {"file": frame.filename, "line": frame.lineno, "function": frame.name}
                for frame in traceback.extract_tb(exception.__traceback__)
            ]
        message = canonical(entry) + b"\n"
        try:
            with os.fdopen(os.open(self.path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600), "ab") as journal:
                fcntl.flock(journal, fcntl.LOCK_EX)
                journal.write(message)
        except OSError:
            logging.getLogger(__name__).exception("Could not append grading journal %s. %s", self.path, entry)
