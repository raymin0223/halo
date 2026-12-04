"""Lifecycle of a localhost vLLM server on explicitly assigned devices."""

import os
import signal
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import requests

CONTEXT = 262144


@contextmanager
def server(checkpoint, model, port, devices, logfile, *, images, sequences_per_replica=32, launch_command=None):
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Port {port} is already in use. Stop the conflicting server before resuming.")
    url = f"http://127.0.0.1:{port}/v1"
    with logfile.open("ab") as log, requests.Session() as session:
        session.trust_env = False
        proc = subprocess.Popen(
            launch_command or ["bash", str(Path(__file__).with_name("serve.sh")), str(checkpoint), model, str(port), devices],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={
                **os.environ,
                "HALO_EVAL_REPLICAS": str(len(devices.split(","))),
                "HALO_EVAL_BATCH": str(sequences_per_replica),
                "HALO_EVAL_IMAGES": str(int(images)),
                "HALO_EVAL_CONTEXT": str(CONTEXT),
            },
        )
        try:
            deadline = time.monotonic() + 1200
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Local model server exited with {proc.returncode}. See {logfile}")
                try:
                    reply = session.get(url + "/models", timeout=3)
                    if reply.ok and any(
                        m["id"] == model and m.get("max_model_len") == CONTEXT for m in reply.json()["data"]
                    ):
                        break
                except (requests.ConnectionError, requests.Timeout):
                    pass
                time.sleep(2)
            else:
                raise TimeoutError(f"Model server readiness timed out. See {logfile}")
            yield url
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
