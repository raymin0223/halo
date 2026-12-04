"""Verify that offline test data serves only a pinned download and preserves urllib semantics."""

import json
from urllib.request import Request, build_opener

from competition.gemma12b.mixed_rl.software_pytest_offline import FixtureHandler


def test_pinned_fixture(tmp_path):
    url = "https://datasets.invalid/sample.dcm"
    (tmp_path / "sample.dcm").write_bytes(b"sample")
    (tmp_path / "urls.json").write_text(json.dumps({url: "sample.dcm"}))
    handler = FixtureHandler(tmp_path)
    with build_opener(handler).open(url) as reply:
        assert (reply.geturl(), reply.status, reply.info()["Content-Length"], reply.read()) == (
            url,
            200,
            "6",
            b"sample",
        )
    assert handler.https_open(Request(url + "?unmapped")) is None
    assert handler.https_open(Request(url, method="POST")) is None
