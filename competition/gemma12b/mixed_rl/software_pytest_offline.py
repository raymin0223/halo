"""Serve only the upstream fixture URLs provided in the pinned grading archive."""

import json
import urllib.request
from email.message import Message
from pathlib import Path
from urllib.response import addinfourl


class FixtureHandler(urllib.request.BaseHandler):
    handler_order = 100

    def __init__(self, root):
        self.root = root
        self.urls = json.loads((root / "urls.json").read_bytes())

    def https_open(self, request):
        name = self.urls.get(request.full_url)
        if name is None or request.get_method() != "GET":
            return None
        path = self.root / name
        headers = Message()
        headers["Content-Length"] = str(path.stat().st_size)
        headers["Content-Type"] = "application/octet-stream"
        response = addinfourl(path.open("rb"), headers, request.full_url, code=200)
        response.msg = "OK"
        return response


def pytest_configure(config):
    opener = urllib.request.build_opener(FixtureHandler(Path("/opt/halo-offline-data")))
    urllib.request.install_opener(opener)
