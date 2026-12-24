"""Shared by the tests of the page: a server on a workspace of its own, and a browser."""

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


class Page:
    def __init__(self, port, width=1500, height=950):
        self.port, self.size = port, {"width": width, "height": height}

    def __enter__(self):
        from playwright.sync_api import sync_playwright

        self.tmp = tempfile.TemporaryDirectory(prefix="shoal-test-")
        self.root = Path(self.tmp.name) / "workspace"
        subprocess.run([sys.executable, str(HERE / "tools" / "make_starter.py"), str(self.root)], check=True, stdout=subprocess.DEVNULL)
        self.server = subprocess.Popen([sys.executable, str(HERE / "start.py"), "--port", str(self.port), "--workspace", str(self.root)], stdout=subprocess.DEVNULL, env={**os.environ, "SHOAL_CLUSTERS": str(HERE / "clusters.example.json")})
        for _ in range(80):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/", timeout=1)
                break
            except OSError:
                time.sleep(0.1)
        self.play = sync_playwright().start()
        self.browser = self.play.chromium.launch()
        self.page = self.browser.new_page(viewport=self.size)
        self.page.set_default_timeout(5000)
        self.errors = []
        self.page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.page.on("console", lambda m: self.errors.append(m.text) if m.type == "error" and "status of" not in m.text else None)
        self.page.on("response", lambda r: self.errors.append(f"{r.status} {r.url} {r.request.post_data} {r.text()[:200]}") if r.status >= 400 else None)
        return self

    def __exit__(self, *a):
        self.browser.close()
        self.play.stop()
        self.server.terminate()
        self.server.wait()
        self.tmp.cleanup()

    def open(self, path=""):
        self.page.goto(f"http://127.0.0.1:{self.port}/#/" + "/".join(urllib.parse.quote(p) for p in path.split("/")))
        self.page.wait_for_selector(".title h1" if path else ".start h1")

    def act(self, name, **a):
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/do/{name}", json.dumps(a).encode(), {"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(r, timeout=60).read())

    def json(self, path):
        return json.loads((self.root / path).read_text())

    def until(self, what, seconds=4):
        """Wait until something holds, and say whether it does."""
        end = time.time() + seconds
        while time.time() < end:
            try:
                if what():
                    return True
            except (OSError, ValueError, KeyError, IndexError):
                pass
            self.page.wait_for_timeout(50)
        return False


class Report:
    def __init__(self):
        self.bad = 0

    def __call__(self, name, ok, more=""):
        self.bad += not ok
        print(("ok    " if ok else "FAILED"), name, "" if ok else more, flush=True)

    def end(self):
        print("all passed" if not self.bad else f"{self.bad} failed")
        sys.exit(bool(self.bad))
