"""The assistant beside the page: Claude Code, given this workspace and nothing else.

There is one conversation for the whole workspace. Each message comes with what the user has on the screen, and with what
they point at: an element, or a rectangle with its picture. A message starts `claude -p` with only the actions of Shoal: it
cannot run commands, open other files or reach the network. The instructions it gets are in reference/assistant.md, which
the user can change. Another AI can do the same work through /mcp.
"""

import base64
import json
import os
import re
import subprocess
import threading
import time
import uuid

from .actions import REFERENCE
from .workspace import Refused, digest

MODELS = ("", "opus", "sonnet", "haiku", "fable")
PNG = "data:image/png;base64,"


class Assistant:
    def __init__(self, actions, port):
        self.w, self.port = actions.w, port
        self.root = self.w.own / "assistant"
        self.file, self.pictures = self.root / "conversation.json", self.root / "pictures"
        self.process, self.lock = None, threading.RLock()
        self._make_one()

    def _make_one(self):
        """In early versions each document had a conversation of its own. They become one, in the order things were
        said. The assistant goes on with the memory of the latest, and is given the text of the others."""
        old = [(p, json.loads(p.read_text())) for p in self.root.glob("*.json") if p != self.file]
        old = sorted((q for q in old if q[1].get("messages")), key=lambda q: q[1]["messages"][-1]["time"])
        if not old or self.file.exists():
            return
        said = []
        for _, d in old:
            about = d.get("about") or ""
            for was, now in self.w._moves():
                about = now + about[len(was):] if about == was or about.startswith(was + "/") else about
            for m in d["messages"]:
                if m["from"] == "user" or not said:
                    said.append((m["time"], []))
                said[-1][1].append({**m, "path": about})
        d = {"session": old[-1][1].get("session"), "messages": [m for _, ms in sorted(said, key=lambda s: s[0]) for m in ms]}
        others = [f"[about {q.get('about') or 'the workspace'}]\n" + "\n".join(f"{'Researcher' if m['from'] == 'user' else 'You'}: {m['text']}" for m in q["messages"]) for _, q in old[:-1]]
        if others:
            d["carry"] = "\n\n".join(others)
        self._save(d)
        for p, _ in old:
            p.rename(p.with_suffix(".old"))

    def conversation(self):
        d = json.loads(self.file.read_text()) if self.file.exists() else {"session": None, "messages": []}
        d["busy"] = self.process is not None
        return d

    def _save(self, d):
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: v for k, v in d.items() if k != "busy"}, ensure_ascii=False))
        tmp.replace(self.file)
        self.w.touch()

    def fresh(self):
        """Start again with an empty memory. The old conversation is kept beside it."""
        with self.lock:
            if self.process:
                raise Refused("the assistant is still answering")
            if self.file.exists():
                self.file.rename(self.file.with_suffix(f".{int(time.time())}.old"))
            self.w.touch()

    def _pointed(self, refs):
        """What the user points at, checked, with its pictures put in files."""
        out = []
        if len(refs) > 12:
            raise Refused("that is a lot to point at: 12 things at most")
        for r in refs:
            names = []
            for url in (r.get("pictures") or [])[:2]:
                if not url.startswith(PNG) or len(url) > 7_000_000:
                    raise Refused("a picture cannot be read, or is too large")
                data = base64.b64decode(url[len(PNG):], validate=True)
                name = digest(url) + ".png"
                self.pictures.mkdir(exist_ok=True)
                (self.pictures / name).write_bytes(data)
                names.append(name)
            out.append({"label": str(r.get("label") or "something")[:120], "text": str(r.get("text") or "")[:6000], "path": str(r.get("path") or "")[:400], **({"pictures": names} if names else {})})
        return out

    def picture(self, name):
        p = self.pictures / name
        if not re.fullmatch(r"[0-9a-f]+\.png", name) or not p.is_file():
            raise Refused("no such picture")
        return p.read_bytes()

    @staticmethod
    def words(text, view, refs, carry=""):
        """The message as the assistant gets it."""
        out, n = [], 0
        if carry:
            out.append(f"<earlier_conversations>\n{carry}\n</earlier_conversations>")
        if view:
            out.append(f"<on_the_screen>\n{view}\n</on_the_screen>")
        if refs:
            lines = []
            for i, r in enumerate(refs, 1):
                k = len(r.get("pictures", []))
                seen = f" See picture {n + 1}." if k == 1 else f" Picture {n + 1} shows the page with the area framed in magenta, picture {n + 2} the inside of the frame enlarged." if k else ""
                n += k
                lines.append(f"{i}. {r['label']}: {r['text']}{seen}")
            out.append("<pointed_at>\n" + "\n".join(lines) + "\n</pointed_at>")
        return "\n\n".join([*out, text])

    def ask(self, text, model="", view="", path="", refs=()):
        text = text.strip()
        if not text:
            raise Refused("write what you want")
        if model not in MODELS:
            raise Refused("unknown model")
        with self.lock:
            if self.process:
                raise Refused("the assistant is still answering; stop it first, or wait")
            refs = self._pointed(refs)
            d = self.conversation()
            d["messages"].append({"from": "user", "text": text, "time": time.time(), "path": path, **({"refs": refs} if refs else {})})
            d["messages"].append({"from": "assistant", "text": "", "steps": [], "time": time.time()})
            new = d["session"] is None
            d["session"] = d["session"] or str(uuid.uuid4())
            content = [{"type": "text", "text": self.words(text, view[:8000], refs, d.pop("carry", ""))}]
            for r in refs:
                for name in r.get("pictures", []):
                    content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(self.picture(name)).decode()}})
            config = {"mcpServers": {"shoal": {"type": "http", "url": f"http://127.0.0.1:{self.port}/mcp"}}}
            args = [
                "claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose", "--restricted", "--strict-mcp-config", "--mcp-config", json.dumps(config), "--tools", "",
                "--allowedTools", "mcp__shoal", "--permission-mode", "dontAsk", "--system-prompt", (REFERENCE / "assistant.md").read_text(),
                *(["--session-id", d["session"]] if new else ["--resume", d["session"]]), *(["--model", model] if model else []),
            ]
            home = self.root / "home"
            home.mkdir(exist_ok=True)
            env = {k: v for k, v in os.environ.items() if not k.startswith(("CLAUDE", "ANTHROPIC_MODEL", "MCP_"))}
            try:
                p = subprocess.Popen(args, cwd=home, env={**env, "MCP_TOOL_TIMEOUT": "600000"}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            except FileNotFoundError:
                raise Refused("Claude Code is not installed on this computer") from None
            self.process = p
            self._save(d)
        threading.Thread(target=self._follow, args=(d, p, json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"), daemon=True).start()
        return self.conversation()

    def _follow(self, d, p, message):
        """Hand the message over, then write the answer down as it comes: words, and the actions done in between."""
        try:
            p.stdin.write(message)
            p.stdin.close()
        except BrokenPipeError:
            pass  # it stopped at once: its reason is read below
        m, texts, last = d["messages"][-1], [], 0
        for line in p.stdout:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("type") == "assistant":
                for c in e["message"].get("content", []):
                    if c.get("type") == "text" and c["text"].strip():
                        texts.append(c["text"].strip())
                        m["steps"].append({"text": c["text"].strip()})
                    elif c.get("type") == "tool_use":
                        a = c.get("input") or {}
                        m["steps"].append({"action": c["name"].removeprefix("mcp__shoal__"), "on": a.get("path") or a.get("network") or (a.get("controller") or {}).get("path") if isinstance(a.get("controller", {}), dict) else "", "id": c.get("id")})
            elif e.get("type") == "user":
                for c in e["message"].get("content", []) if isinstance(e["message"].get("content"), list) else []:
                    if c.get("type") == "tool_result" and c.get("is_error"):
                        for s in m["steps"]:
                            if s.get("id") == c.get("tool_use_id"):
                                t = c.get("content")
                                s["error"] = t if isinstance(t, str) else " ".join(x.get("text", "") for x in t or [])
            elif e.get("type") == "result":
                m["text"] = (e.get("result") or "").strip()
                if e.get("is_error"):
                    m["error"] = m["text"] or "the assistant stopped"
            m["text"] = m["text"] or (texts[-1] if texts else "")
            if time.time() - last > 0.4:
                self._save(d)
                last = time.time()
        err = p.stderr.read()
        p.wait()
        if p.returncode and not m.get("error"):
            m["error"] = "Stopped." if p.returncode in (-15, -9, 143) else (err.strip()[-400:] or f"the assistant stopped with code {p.returncode}")
        m["ended"] = time.time()
        with self.lock:
            self.process = None
            self._save(d)

    def stop(self):
        p = self.process
        if p:
            p.terminate()
