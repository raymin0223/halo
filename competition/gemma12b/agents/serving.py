"""Lifecycle of a localhost vLLM server on explicitly assigned devices."""

import json
import os
import signal
import socket
import subprocess
import time
from concurrent.futures import CancelledError
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread

import httpx
import requests

CONTEXT = 262144


def selected_eval_lock_path(runs):
    return runs / f".selected-eval-resources.{socket.gethostname()}.lock"


def checkpoint_context(checkpoint):
    config = json.loads((Path(checkpoint) / "config.json").read_bytes())
    context = config.get("text_config", config)["max_position_embeddings"]
    if type(context) is not int or context <= 0:
        raise ValueError("Checkpoint max_position_embeddings must be a positive integer")
    return context


@contextmanager
def server(
    checkpoint,
    model,
    port,
    devices,
    logfile,
    *,
    images,
    sequences_per_replica=32,
    launch_command=None,
    cancel=None,
    separate_session=True,
):
    context = checkpoint_context(checkpoint)
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Port {port} is already in use. Stop the conflicting server before resuming.")
    url = f"http://127.0.0.1:{port}/v1"
    with logfile.open("ab") as log, requests.Session() as session:
        session.trust_env = False
        proc = subprocess.Popen(
            launch_command
            or ["bash", str(Path(__file__).with_name("serve.sh")), str(checkpoint), model, str(port), devices],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=separate_session,
            env={
                **os.environ,
                "HALO_EVAL_REPLICAS": str(len(devices.split(","))),
                "HALO_EVAL_BATCH": str(sequences_per_replica),
                "HALO_EVAL_IMAGES": str(int(images)),
                "HALO_EVAL_CONTEXT": str(context),
            },
        )
        try:
            deadline = time.monotonic() + 1200
            while time.monotonic() < deadline:
                if cancel is not None and cancel.is_set():
                    raise CancelledError("Rollout work finished during replica startup")
                if proc.poll() is not None:
                    raise RuntimeError(f"Local model server exited with {proc.returncode}. See {logfile}")
                try:
                    reply = session.get(url + "/models", timeout=3)
                except (requests.ConnectionError, requests.Timeout):
                    reply = None
                if reply is not None and reply.ok:
                    served = {m["id"]: m.get("max_model_len") for m in reply.json()["data"]}
                    if served.get(model) != context:
                        raise RuntimeError(
                            f"Expected {model} with a {context}-token context, got {served}. See {logfile}"
                        )
                    break
                time.sleep(2)
            else:
                raise TimeoutError(f"Model server readiness timed out. See {logfile}")
            yield url
        finally:
            if proc.poll() is None:
                # Auxiliary replicas share their supervisor's process group for preemption.
                if separate_session:
                    os.killpg(proc.pid, signal.SIGTERM)
                else:
                    proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    if separate_session:
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                    proc.wait()


class ReplicaRoutes:
    """Count active HTTP requests and route each request only among equivalent model endpoints."""

    def __init__(self, primaries):
        self.by_depth = {depth: {url: 0} for depth, url in primaries.items()}
        self.lock = Lock()

    def add(self, depth, url):
        with self.lock:
            self.by_depth[depth][url] = 0

    def remove(self, depth, url):
        with self.lock:
            self.by_depth[depth].pop(url, None)

    def release_idle_replica(self, depth, url):
        """Atomically stop new calls to a spare without disturbing an in-flight request."""
        with self.lock:
            peers = self.by_depth[depth]
            if len(peers) > 1 and peers.get(url) == 0:
                del peers[url]
                return True
            return False

    @contextmanager
    def request(self, depth):
        with self.lock:
            peers = self.by_depth[depth]
            if not peers:
                raise ConnectionError(f"No active rollout server for depth {depth}")
            url = min(peers, key=peers.get)
            # Reinsert at the end to alternate peers with equal in-flight counts.
            peers[url] = peers.pop(url) + 1
        try:
            yield url
        finally:
            with self.lock:
                if url in peers:
                    peers[url] -= 1


@contextmanager
def route_students(primaries):
    """Forward original request bodies and raw response bytes to same-depth localhost vLLM replicas."""
    routes = ReplicaRoutes(primaries)
    with httpx.Client(trust_env=False, timeout=httpx.Timeout(3600, connect=10)) as client:

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def forward(self):
                # Controllers use only model discovery and non-streaming OpenAI chat inference.
                if (self.command, self.path) not in {("GET", "/v1/models"), ("POST", "/v1/chat/completions")}:
                    self.send_error(404)
                    return
                depth = self.server.depth
                body = self.rfile.read(int(self.headers.get("Content-Length", 0))) or None
                sent = False
                try:
                    with (
                        routes.request(depth) as url,
                        client.stream(
                            self.command,
                            url + self.path.removeprefix("/v1"),
                            content=body,
                            headers={"Content-Type": "application/json", "Accept-Encoding": "identity"},
                        ) as upstream,
                    ):
                        self.send_response(upstream.status_code)
                        self.send_header("Content-Type", upstream.headers.get("Content-Type", "application/json"))
                        if "Content-Length" in upstream.headers:
                            self.send_header("Content-Length", upstream.headers["Content-Length"])
                        else:
                            self.close_connection = True
                            self.send_header("Connection", "close")
                        self.end_headers()
                        sent = True
                        for part in upstream.iter_raw():
                            self.wfile.write(part)
                except (OSError, httpx.HTTPError) as exc:
                    self.close_connection = True
                    if not sent:
                        self.send_error(502, f"Local vLLM request failed ({type(exc).__name__})")

            do_GET = do_POST = forward

        class RolloutHTTPServer(ThreadingHTTPServer):
            request_queue_size = 128

        with ExitStack() as stack:
            endpoints = {}
            for depth in primaries:
                router = stack.enter_context(RolloutHTTPServer(("127.0.0.1", 0), Handler))
                router.depth = depth
                thread = Thread(target=router.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
                thread.start()
                stack.callback(thread.join)
                stack.callback(router.shutdown)
                endpoints[depth] = f"http://127.0.0.1:{router.server_port}/v1"
            yield routes, endpoints
