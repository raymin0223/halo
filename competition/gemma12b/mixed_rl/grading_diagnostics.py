"""Append grading failures to the run's diagnostic journal as they occur."""

import fcntl
import logging
import os
import socket
import traceback
from datetime import UTC, datetime
from uuid import uuid4

from competition.gemma12b.mixed_rl.pool import canonical


class GradingDiagnostics:
    def __init__(self, round_path, receipts_path):
        round_path = round_path.resolve()
        self.round_dir = round_path.parent
        folder = self.round_dir
        if folder.name.startswith("round-") and folder.parent.name == "rounds":
            folder = folder.parent.parent
        self.path = (folder / "grading-errors.jsonl").resolve()
        self.context = {
            "attempt": uuid4().hex,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "manifest": str(round_path),
            "receipts": str(receipts_path.resolve()),
        }

    def record(self, event, *, exception=None, **context):
        entry = {**self.context, **context, "event": event, "time": datetime.now(UTC).isoformat()}
        if exception is not None:
            entry["exception_type"] = type(exception).__name__
            entry["exception_message"] = str(exception)[:2048]
            entry["traceback"] = [
                {"file": frame.filename, "line": frame.lineno, "function": frame.name}
                for frame in traceback.extract_tb(exception.__traceback__)
            ]
            cause = exception.__cause__ or (None if exception.__suppress_context__ else exception.__context__)
            if cause is not None:
                entry["cause"] = {"type": type(cause).__name__, "message": str(cause)[:2048]}
        message = canonical(entry) + b"\n"
        try:
            with os.fdopen(os.open(self.path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600), "ab") as journal:
                fcntl.flock(journal, fcntl.LOCK_EX)
                journal.write(message)
        except OSError:
            logging.getLogger(__name__).exception("Could not append grading journal %s. %s", self.path, entry)
