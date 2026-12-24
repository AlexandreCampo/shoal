"""The web server: the page, the actions, and the door for an AI. It listens on this computer only."""

import gzip
import hashlib
import json
import mimetypes
import re
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from . import mcp
from .actions import Actions, for_page
from .assistant import Assistant
from .language import ProgramError
from .workspace import Conflict, Refused

UI = Path(__file__).resolve().parents[1] / "ui" / "dist"


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, workspace, port):
        super().__init__(("127.0.0.1", port), Handler)
        self.actions = Actions(workspace)
        self.assistant = Assistant(self.actions, port)
        self.hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        # the page is read once: building it again does not change it under a program that is running
        self.page = {p.name: p.read_bytes() for p in UI.iterdir() if p.is_file()}
        self.version = hashlib.blake2b(b"".join(self.page[n] for n in sorted(self.page)) + b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py"))), digest_size=8).hexdigest()
        self.page["index.html"] = self.page["index.html"].replace(b"</head>", f'<meta name="shoal" content="{self.version}"></head>'.encode(), 1)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 120

    def log_message(self, *a):
        pass

    def send(self, body, kind="application/json", status=200, **headers):
        body = body if isinstance(body, bytes) else body.encode()
        self.send_response(status)
        if len(body) > 2000 and "gzip" in self.headers.get("Accept-Encoding", "") and not kind.startswith("image/png"):
            body = gzip.compress(body, 4)
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in headers.items():
            self.send_header(k.replace("_", "-"), v)
        self.end_headers()
        self.wfile.write(body)

    def allowed(self):
        """Only pages of this server may talk to it: another site open in the browser may not."""
        origin = self.headers.get("Origin")
        ok = self.headers.get("Host") in self.server.hosts and (not origin or urlsplit(origin).netloc in self.server.hosts)
        if not ok:
            self.send('{"error": "refused"}', status=403)
        return ok

    def do_GET(self):  # noqa: N802
        if not self.allowed():
            return
        u = urlsplit(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/api/news":
                return self.send(json.dumps({"seen": self.server.actions.w.wait(int(q.get("seen", -1))), "version": self.server.version}))
            if u.path == "/api/figure":
                return self.figure(q)
            if u.path == "/api/picture":
                return self.send(self.server.assistant.picture(q.get("name", "")), "image/png")
            if u.path == "/mcp":
                return self.send("", status=405)
            name = "index.html" if u.path == "/" else u.path.lstrip("/")
            if name in self.server.page:
                return self.send(self.server.page[name], (mimetypes.guess_type(name)[0] or "application/octet-stream") + ("; charset=utf-8" if name.endswith((".html", ".js", ".css")) else ""))
            self.send("not found", "text/plain", 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (Refused, ValueError) as e:
            self.send(str(e), "text/plain; charset=utf-8", 400)

    def figure(self, q):
        """One figure as a file: /api/figure?path=…&n=0&form=pdf."""
        a, path, form = self.server.actions, q["path"], q.get("form", "svg")
        if form not in ("svg", "pdf", "png"):
            raise Refused("svg, pdf or png")
        doc = a.w.read(path)
        spec = json.loads(doc["settings"] if a.w.section(path) == "models" else doc["text"])["plots"][int(q.get("n", 0))]
        r = a.call("plot", {"path": path, "figure": spec, "form": form}, "user")
        data = r["picture"].data
        name = re.sub(r"[^\w -]+", "", f"{path.rsplit('/', 1)[-1]} - {spec.get('title') or 'figure ' + str(int(q.get('n', 0)) + 1)}")
        self.send(data, {"svg": "image/svg+xml", "pdf": "application/pdf", "png": "image/png"}[form], Content_Disposition=f'attachment; filename="{name}.{form}"')

    def do_POST(self):  # noqa: N802
        if not self.allowed():
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 50_000_000 or not (self.headers.get("Content-Type") or "").startswith("application/json"):
                return self.send('{"error": "refused"}', status=400)
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/mcp":
                many = isinstance(body, list)
                out = [r for r in (mcp.answer(self.server.actions, b) for b in (body if many else [body])) if r]
                return self.send(json.dumps(out if many else out[0])) if out else self.send("", status=202)
            if self.headers.get("Origin") and self.headers.get("X-Shoal") != self.server.version:
                # a page opened before the program changed may write documents in an older form
                return self.send(json.dumps({"error": "Shoal was updated since this page was opened. Refresh the page to go on.", "outdated": True}), status=409)
            if self.path.startswith("/api/do/"):
                r = self.server.actions.call(self.path[8:], body, "user")
                return self.send(json.dumps(for_page(r), ensure_ascii=False))
            if self.path.startswith("/api/assistant/"):
                return self.send(json.dumps(self.talk(self.path[15:], body), ensure_ascii=False))
            self.send('{"error": "not found"}', status=404)
        except Conflict as e:
            self.send(json.dumps({"error": str(e), "conflict": True}), status=409)
        except ProgramError as e:
            self.send(json.dumps({"error": str(e), "line": e.line}), status=400)
        except (Refused, ValueError) as e:
            self.send(json.dumps({"error": str(e)}, ensure_ascii=False), status=400)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # noqa: BLE001 - the page says what happened, the terminal says where
            traceback.print_exc()
            self.send(json.dumps({"error": f"something went wrong in the program: {type(e).__name__}: {e}"}), status=500)

    def talk(self, what, body):
        a = self.server.assistant
        if what == "ask":
            return a.ask(body.get("text", ""), body.get("model", ""), body.get("view", ""), body.get("path", ""), body.get("refs") or [])
        if what == "stop":
            a.stop()
        elif what == "fresh":
            a.fresh()
        elif what != "read":
            raise Refused("unknown request")
        return a.conversation()
