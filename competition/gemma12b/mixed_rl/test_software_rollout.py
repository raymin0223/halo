"""Exercise training-time token capture through the actual OpenHands/LiteLLM request path."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


@pytest.mark.parametrize("served_context", [131072, 262144])
def test_sdk_preserves_sampled_tool_actions(tmp_path, served_context):
    pytest.importorskip("openhands.sdk")
    from competition.gemma12b.agents.swe_openhands_sdk import run_issue  # noqa: PLC0415
    from competition.gemma12b.mixed_rl.software_rollout import replay_llm  # noqa: PLC0415

    calls = []

    class Endpoint(BaseHTTPRequestHandler):
        def reply(self, data):
            body = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            self.reply({"data": [{"id": "student-p3", "max_model_len": served_context}]})

        def do_POST(self):  # noqa: N802
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(request)
            index = len(calls)
            name, args = ("read_file", {"path": "README.md"}) if index == 1 else ("finish", {"message": "Done."})
            call = {"id": f"c{index}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
            self.reply(
                {
                    "id": f"chatcmpl-{index}",
                    "created": 0,
                    "object": "chat.completion",
                    "model": request["model"],
                    "prompt_token_ids": [42, index],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "token_ids": [7],
                            "message": {"role": "assistant", "content": None, "tool_calls": [call]},
                            "logprobs": {"content": [{"token": "token_id:7", "logprob": -0.5, "top_logprobs": []}]},
                        }
                    ],
                    "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
                }
            )

    class Fixture:
        @staticmethod
        def execute(command, timeout):
            return 0, "Repository file."

    turns = []
    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            result = run_issue(
                {"id": "test", "problem_statement": "Correct the label."},
                Fixture(),
                f"http://127.0.0.1:{server.server_port}/v1",
                "student-p3",
                12,
                tmp_path,
                training_llm=replay_llm(turns),
                context_tokens=None,
            )
        finally:
            server.shutdown()
    assert result["stop_reason"] == "finish_tool" and result["turns"] == 2
    protocol = json.loads((tmp_path / "sdk-events.jsonl").read_text().splitlines()[0])
    assert protocol["context"] == served_context
    assert [turn["prompt_token_ids"] for turn in turns] == [[42, 1], [42, 2]]
    assert all(t["token_ids"] == [7] and t["token_logprobs"] == [-0.5] for t in turns)
    assert all(r["top_k"] == -1 and r["top_p"] == 1 and r["temperature"] == 1 and r["seed"] == 12 for r in calls)
    assert all(r["logprobs"] and r["return_token_ids"] and r["return_tokens_as_token_ids"] for r in calls)


def test_missing_pytest_artifact_preserves_native_timeout():
    docker = pytest.importorskip("docker")
    from competition.gemma12b.mixed_rl import software_evidence  # noqa: PLC0415

    class Interrupted:
        @staticmethod
        def get_archive(path):
            raise docker.errors.NotFound(path)

    assert software_evidence.get_json(Interrupted(), "/tmp/halo-swe-gate-result.json") == {}
    assert (
        software_evidence.failures(software_evidence.actual(Interrupted(), "expected-deployment"), "expected") == set()
    )


def test_fixture_timeout_requires_matching_fresh_control(tmp_path, monkeypatch):
    from competition.gemma12b.mixed_rl import software_gym  # noqa: PLC0415
    from competition.gemma12b.mixed_rl.pool import digest  # noqa: PLC0415
    from competition.gemma12b.mixed_rl.prepare_round import control_disposition  # noqa: PLC0415

    task = {"id": "repo__package-1", "source": "swe_gym", "env": {"dataset_revision": "r"}}
    pin = {"dataset_revision": "r", "image_digest": "img", "positive_diff_sha256": "fix"}
    monkeypatch.setattr(software_gym, "source", lambda _: ({}, pin))
    monkeypatch.setattr(software_gym, "directory", lambda _: tmp_path)
    path = tmp_path / "logs-negative/native-receipt.json"
    path.parent.mkdir()
    record = {"status": "timeout", "source_timeout": 240, "binding": pin, "patch_sha256": digest(b"")}
    path.write_text(json.dumps(record))
    assert control_disposition(task, fresh_since=0)
    assert control_disposition(task) is None
    assert control_disposition(task, fresh_since=path.stat().st_mtime_ns + 1) is None
    path.write_text(json.dumps({**record, "source_timeout": 290}))
    assert control_disposition(task, fresh_since=0) is None
    path.write_text(json.dumps({**record, "binding": {**pin, "image_digest": "other"}}))
    assert control_disposition(task, fresh_since=0) is None
