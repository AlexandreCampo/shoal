"""The user's documents on disk, their versions, the trash and the log.

The folder tree of the page is the folder tree of the disk, below one root. Nothing outside the root can be named.

    controllers/   NAME.py (states), NAME.network.json, NAME.assembly.json
    tasks/         NAME.json
    experiments/   NAME/experiment.json, with the results beside it
    models/        NAME/model.tex and NAME/model.json

Configurations belong to their document and go where it goes: NAME.configurations/OTHER.json beside a controller or a
task, configurations/OTHER.json inside a model.

    .shoal/        versions, trash, log, conversations: kept by the program

A commit gives a number to the state of all documents. Contents are stored once, compressed, under their fingerprint.
Results name the fingerprints of what was run, committed or not.
"""

import difflib
import hashlib
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

import zstandard

SECTIONS = ("controllers", "tasks", "experiments", "models")
CONFIGURATIONS = "configurations"
FOLDER_DOCUMENTS = {"experiments": ("experiment.json",), "models": ("model.tex", "model.json")}
NAME = re.compile(r"[^\W_][\w .,()+=-]{0,79}", re.UNICODE)
LOCK = threading.RLock()


class Refused(ValueError):
    """A request that cannot be done, with a reason the user can read."""


class Conflict(Refused):
    """The document changed since it was read."""


def digest(text):
    return hashlib.sha256(text.encode() if isinstance(text, str) else text).hexdigest()[:24]


def pretty(value, indent=0, width=100):
    """JSON that a person can read: short lists and objects stay on one line."""
    flat = json.dumps(value, ensure_ascii=False)
    if not isinstance(value, (dict, list)) or not value or (len(flat) + indent <= width and not any(isinstance(v, (dict, list)) and v and isinstance(v, dict) for v in (value.values() if isinstance(value, dict) else value))):
        return flat
    pad = " " * (indent + 2)
    if isinstance(value, dict):
        rows = [f"{pad}{json.dumps(k, ensure_ascii=False)}: {pretty(v, indent + 2, width)}" for k, v in value.items()]
        return "{\n" + ",\n".join(rows) + "\n" + " " * indent + "}"
    if all(isinstance(v, (int, float)) for v in value):
        lines, line = [], pad
        for v in value:
            s = json.dumps(v) + ", "
            if len(line) + len(s) > width:
                lines.append(line.rstrip())
                line = pad
            line += s
        return "[\n" + "\n".join([*lines, line.rstrip(", ")]) + "\n" + " " * indent + "]"
    return "[\n" + ",\n".join(pad + pretty(v, indent + 2, width) for v in value) + "\n" + " " * indent + "]"


def nested(values):
    """{"guide.dose": 1} as {"guide": {"dose": 1}}: one section for each module of an assembly."""
    out = {}
    for k, v in values.items():
        *where, name = k.split(".")
        d = out
        for w in where:
            d = d.setdefault(w, {})
        d[name] = v
    return out


def flat(values, before=""):
    """The other way round."""
    out = {}
    for k, v in values.items():
        out.update(flat(v, f"{before}{k}.") if isinstance(v, dict) else {before + k: v})
    return out


class Workspace:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.own = self.root / ".shoal"
        for s in SECTIONS:
            (self.root / s).mkdir(parents=True, exist_ok=True)
        for s in ("objects", "trash", "assistant", "jobs"):
            (self.own / s).mkdir(parents=True, exist_ok=True)
        self.changes = 0  # grows at every change, for pages that wait for news
        self.news = threading.Condition()
        self._history = None
        self._gather_configurations()
        self._name_modules()

    # ------------------------------------------------------------------------------------------ paths

    def path(self, name, new=False):
        """The place of a document or folder on disk. Refuses anything outside the five folders."""
        if not isinstance(name, str) or "\0" in name:
            raise Refused("give a path such as controllers/foraging/guide.py")
        parts = name.strip("/").split("/")
        if parts[0] not in SECTIONS:
            raise Refused(f"a path starts with one of {', '.join(SECTIONS)}")
        for p in parts[1:]:
            if not NAME.fullmatch(p) or p.endswith((" ", ".")):
                raise Refused(f"“{p}” cannot be a name: start with a letter or a digit, then letters, digits, spaces, _ - . , ( ) + =")
        out = self.root
        for p in parts:
            out = out / p
            if out.is_symlink():
                raise Refused(f"{name} is a link, and links are not followed")
        if not new and not out.exists():
            raise Refused(f"{name} does not exist")
        return out

    def section(self, name):
        return name.split("/")[0]

    @staticmethod
    def configurations_of(name):
        """The folder where the configurations of a document are."""
        if name.split("/")[0] in FOLDER_DOCUMENTS:
            return f"{name}/{CONFIGURATIONS}"
        return f"{re.sub(r'[.](py|json)$', '', name)}.{CONFIGURATIONS}"

    @staticmethod
    def is_configuration(name):
        parts = name.split("/")
        return len(parts) > 2 and name.endswith(".json") and (parts[-2].endswith("." + CONFIGURATIONS) or parts[-2] == CONFIGURATIONS and parts[0] in FOLDER_DOCUMENTS)

    def owner(self, name):
        """The document a configuration belongs to."""
        folder = name.rsplit("/", 1)[0]
        if folder.endswith("/" + CONFIGURATIONS):
            return folder.rsplit("/", 1)[0]
        stem = folder.removesuffix("." + CONFIGURATIONS)
        return next((stem + end for end in (".py", ".json") if (self.root / (stem + end)).is_file()), None)

    def files(self, name):
        """The text files of a document: one, or those of its folder."""
        return [f"{name}/{f}" for f in FOLDER_DOCUMENTS[self.section(name)]] if self.section(name) in FOLDER_DOCUMENTS and not self.is_configuration(name) else [name]

    def is_document(self, name):
        p = self.path(name)
        if self.section(name) in FOLDER_DOCUMENTS and not self.is_configuration(name):
            return p.is_dir() and (p / FOLDER_DOCUMENTS[self.section(name)][0]).is_file()
        return p.is_file()

    def documents(self, section=None):
        """Every document, each followed by its configurations."""
        out = []

        def add(name):
            out.append(name)
            c = self.root / self.configurations_of(name)
            if c.is_dir() and not c.is_symlink():
                out.extend(f"{self.configurations_of(name)}/{e.name}" for e in sorted(c.iterdir(), key=lambda e: e.name.lower()) if e.suffix == ".json" and not e.name.startswith(".") and e.is_file() and not e.is_symlink())

        def walk(folder, name):
            whole = FOLDER_DOCUMENTS.get(name.split("/")[0])
            for e in sorted(folder.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower())):
                if e.name.startswith(".") or e.is_symlink() or e.name.endswith("." + CONFIGURATIONS):
                    continue
                child = f"{name}/{e.name}"
                if e.is_dir():
                    add(child) if whole and (e / whole[0]).is_file() else walk(e, child)
                elif not whole and e.suffix in (".py", ".json"):
                    add(child)

        for s in [section] if section else SECTIONS:
            walk(self.root / s, s)
        return out

    def folders(self):
        out = []
        for s in SECTIONS:
            for d, names, _ in os.walk(self.root / s):
                names[:] = sorted(n for n in names if not n.startswith(".") and not n.endswith("." + CONFIGURATIONS))
                rel = str(Path(d).relative_to(self.root))
                if rel != s and not (s in FOLDER_DOCUMENTS and (Path(d) / FOLDER_DOCUMENTS[s][0]).is_file()):
                    out.append(rel)
                elif rel != s:
                    names[:] = []
        return out

    def _name_modules(self):
        """Assemblies of early versions called their modules parts."""
        for d in self.documents("controllers"):
            if d.endswith(".assembly.json") and '"parts"' in (text := self.path(d).read_text()):
                try:
                    v = json.loads(text)
                except ValueError:
                    continue
                if "parts" in v:
                    self.keep(text)
                    both = {}  # a file may have the two names: every module of either stays
                    for m in [*v["parts"], *v.get("modules", [])]:
                        both[m["id"]] = {**both.get(m["id"], {}), **m}
                    self._put(d, pretty({("modules" if k == "parts" else k): (list(both.values()) if k == "parts" else x) for k, x in v.items() if k != "modules"}) + "\n")
                    self.log("program", "changed", d, "its parts are now called modules")

    def _gather_configurations(self):
        """Workspaces of early versions kept configurations in a section of their own: move each
        beside the document it was for. Its versions follow."""
        old = self.root / CONFIGURATIONS
        if not old.is_dir():
            return
        moves, names = self._moves(), {}
        for p in sorted(old.rglob("*.json")):
            was = str(p.relative_to(self.root))
            try:
                d = json.loads(p.read_text())
                owner = d.pop("for")
                if not self.is_document(owner):
                    continue
            except (ValueError, KeyError, Refused):
                continue  # it stays where it is, untouched
            new = f"{self.configurations_of(owner)}/{p.name}"
            if (self.root / new).exists():
                continue
            d["values"] = nested(d.get("values") or {})
            self._put(new, pretty(d) + "\n")
            p.unlink()
            moves.append([was, new])
            names[was] = p.stem
            self.log("program", "moved", new, f"from {was}: configurations now belong to their document")
        (self.own / "moves.json").write_text(json.dumps(moves))
        for d in self.documents("experiments"):  # an experiment now names a configuration of its task or controller
            f = self.files(d)[0]
            text = self.path(f).read_text()
            for was, name in names.items():
                text = text.replace(json.dumps(was, ensure_ascii=False), json.dumps(name, ensure_ascii=False))
            if text != self.path(f).read_text():
                self._put(f, text)
        for folder in sorted((q for q in old.rglob("*") if q.is_dir()), reverse=True):
            if not any(folder.iterdir()):
                folder.rmdir()
        if not any(old.iterdir()):
            old.rmdir()

    # ------------------------------------------------------------------------------------------ reading and writing

    def read(self, name):
        """The texts of a document, and the fingerprint to give back when saving."""
        if not self.is_document(name):
            raise Refused(f"{name} is a folder")
        texts = {}
        for f in self.files(name):
            p = self.path(f, new=True)
            texts[f.rsplit("/", 1)[-1] if len(self.files(name)) > 1 else "text"] = p.read_text() if p.exists() else ""
        main = next(iter(texts.values()))
        return {"path": name, "text": main, "settings": texts.get("model.json"), "stamp": digest("\0".join(texts.values()))}

    def _put(self, name, text):
        p = self.path(name, new=True)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.tmp")
        tmp.write_text(text)
        os.replace(tmp, p)

    def write(self, name, text=None, settings=None, stamp=None, who="user", new=False):
        """Save a document. With `stamp`, refuse when someone else changed it since it was read."""
        with LOCK:
            p = self.path(name, new=True)
            exists = p.exists()
            if new and exists:
                raise Refused(f"{name} exists already")
            if exists and not self.is_document(name):
                raise Refused(f"{name} is a folder")
            if exists:
                before = self.read(name)
                if stamp and stamp != before["stamp"]:
                    raise Conflict(f"{name} changed since you read it. Read it again, then make your change.")
                self.keep(before["text"])
                if before["settings"]:
                    self.keep(before["settings"])
            files = self.files(name)
            if text is not None:
                self._put(files[0], text)
            if len(files) > 1 and settings is not None:
                self._put(files[1], settings)
            self.log(who, "changed" if exists else "created", name)
            return self.read(name)

    def make_folder(self, name, who="user"):
        with LOCK:
            p = self.path(name, new=True)
            if p.exists():
                raise Refused(f"{name} exists already")
            if name.endswith("." + CONFIGURATIONS):
                raise Refused("this ending is kept for the configurations of a document")
            p.mkdir(parents=True)
            self.log(who, "created folder", name)

    def move(self, old, new, who="user"):
        """Rename or move a document or a folder. What refers to it follows."""
        with LOCK:
            a, b = self.path(old), self.path(new, new=True)
            if "/" not in old.strip("/") or self.section(old) != self.section(new):
                raise Refused("a document stays in its section")
            if b.exists():
                raise Refused(f"{new} exists already")
            if b.is_relative_to(a):
                raise Refused("a folder cannot go inside itself")
            for suffix in (".py", ".network.json", ".assembly.json", ".json"):
                if a.is_file() and old.endswith(suffix):
                    if not new.endswith(suffix):
                        raise Refused(f"keep the ending {suffix}")
                    break
            changed, moves = [], self._moves()
            beside = [(self.configurations_of(x), self.root / self.configurations_of(x)) for x in (old, new)] if a.is_file() and not self.is_configuration(old) else None
            if self.is_configuration(old) and (not self.is_configuration(new) or self.owner(old) != self.owner(new)):
                raise Refused("a configuration stays with its document")
            if beside and beside[0][1].is_dir() and beside[1][1].exists():
                raise Refused(f"{beside[1][0]} exists already")
            b.parent.mkdir(parents=True, exist_ok=True)
            os.replace(a, b)
            if beside and beside[0][1].is_dir():
                os.replace(beside[0][1], beside[1][1])
                moves.append([beside[0][0], beside[1][0]])
            follow = lambda s: new + s[len(old):] if s == old or s.startswith(old + "/") else s

            def walk(v):
                if isinstance(v, str):
                    return follow(v)
                if isinstance(v, list):
                    return [walk(x) for x in v]
                if isinstance(v, dict):
                    return {k: walk(x) for k, x in v.items()}
                return v

            for d in self.documents():
                for f in self.files(d):
                    p = self.path(f, new=True)
                    if p.suffix != ".json" or not p.exists() or old not in p.read_text():
                        continue
                    try:
                        value = json.loads(p.read_text())
                    except ValueError:
                        continue
                    if (moved := walk(value)) != value:
                        self._put(f, pretty(moved) + "\n")
                        changed.append(d)
            if self.is_configuration(old):
                changed += self._rename_choice(self.owner(new), Path(old).stem, Path(new).stem)
            moves.append([old, new])
            (self.own / "moves.json").write_text(json.dumps(moves))
            self._history = None
            self.log(who, "moved", new, f"from {old}")
            return changed

    def _rename_choice(self, owner, old, new):
        """Experiments that use a configuration by its name follow when it is renamed."""
        changed = []
        for d in self.documents("experiments"):
            f = self.files(d)[0]
            try:
                value = json.loads(self.path(f).read_text())
            except ValueError:
                continue
            hit = [c for c in [value.get("task") or {}, value.get("controller") or {}, *(value.get("controllers") or [])] if isinstance(c, dict) and c.get("path") == owner and c.get("configuration") == old]
            for c in hit:
                c["configuration"] = new
            if hit:
                self._put(f, pretty(value) + "\n")
                changed.append(d)
        return changed

    def copy(self, old, new, who="user"):
        with LOCK:
            a, b = self.path(old), self.path(new, new=True)
            if b.exists():
                raise Refused(f"{new} exists already")
            if not self.is_document(old) or self.section(old) != self.section(new):
                raise Refused("copy one document, within its section")
            b.parent.mkdir(parents=True, exist_ok=True)
            if a.is_dir():  # an experiment or a model: without its results
                for f, g in zip(self.files(old), self.files(new)):
                    if self.path(f, new=True).exists():
                        self._put(g, self.path(f).read_text())
            else:
                shutil.copyfile(a, b)
            c, d = self.root / self.configurations_of(old), self.root / self.configurations_of(new)
            if not self.is_configuration(old) and c.is_dir() and not d.exists():
                shutil.copytree(c, d)
            self.log(who, "copied", new, f"from {old}")

    def delete(self, name, who="user"):
        """Move to the trash, .shoal/trash, from which nothing is ever removed."""
        with LOCK:
            p = self.path(name)
            if "/" not in name.strip("/"):
                raise Refused("the five main folders stay")
            to = self.own / "trash" / time.strftime("%Y-%m-%d %H-%M-%S") / name
            to.parent.mkdir(parents=True, exist_ok=True)
            c = self.root / self.configurations_of(name)
            if p.is_file() and not self.is_configuration(name) and c.is_dir():
                shutil.move(c, to.parent / c.name)
            shutil.move(p, to)
            self._history = None
            self.log(who, "moved to the trash", name)

    def users_of(self, name):
        """The documents that name this one."""
        out = []
        for d in self.documents():
            if d != name and any(self.path(f, new=True).exists() and json.dumps(name, ensure_ascii=False) in self.path(f).read_text() for f in self.files(d)):
                out.append(d)
        return out

    # ------------------------------------------------------------------------------------------ versions

    def keep(self, text):
        """Store a content once; its fingerprint finds it again."""
        h = digest(text)
        p = self.own / "objects" / h[:2] / (h[2:] + ".zst")
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_bytes(zstandard.ZstdCompressor(level=12).compress(text.encode()))
            os.replace(tmp, p)
        return h

    def kept(self, h):
        if not re.fullmatch(r"[0-9a-f]{24}", h or ""):
            raise Refused("no such content")
        p = self.own / "objects" / h[:2] / (h[2:] + ".zst")
        if not p.exists():
            raise Refused("this content is not stored")
        return zstandard.ZstdDecompressor().decompress(p.read_bytes()).decode()

    def commits(self):
        p = self.own / "commits.jsonl"
        return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []

    def _moves(self):
        p = self.own / "moves.json"
        return json.loads(p.read_text()) if p.exists() else []

    def _state(self):
        return {f: digest(self.path(f).read_text()) for d in self.documents() for f in self.files(d) if self.path(f, new=True).exists()}

    def status(self):
        """Version and state of every document: {path: {version, changed}}, and what was removed since the last commit."""
        with LOCK:
            if self._history is None:
                self._history = self._versions()
            versions, last = self._history
            now, out = self._state(), {}
            for d in self.documents():
                files = self.files(d)
                v = max((versions.get(f, 0) for f in files), default=0)
                out[d] = {"version": v, "changed": any(now.get(f) != last.get(f) for f in files)}
            gone = sorted({f for f in last if f not in now})
            return out, gone

    def _versions(self):
        """How many times each file changed over the commits (followed through moves), and its content at the last one."""
        count, last = {}, {}

        def rename(moves):
            for old, new in moves:
                for table in (count, last):
                    for f in [f for f in table if f == old or f.startswith(old + "/")]:
                        table[new + f[len(old):]] = table.pop(f)

        for c in self.commits():
            rename(c.get("moves", []))
            for f, h in c["files"].items():
                if last.get(f) != h:
                    count[f] = count.get(f, 0) + 1
            last = dict(c["files"])
        rename(self._moves())
        return count, last

    def commit(self, message="", who="user"):
        with LOCK:
            state, gone = self.status()
            changed = [d for d, s in state.items() if s["changed"]]
            if not changed and not gone:
                raise Refused("nothing changed since the last commit")
            files = {}
            for d in self.documents():
                for f in self.files(d):
                    if self.path(f, new=True).exists():
                        files[f] = self.keep(self.path(f).read_text())
            n = len(self.commits()) + 1
            with open(self.own / "commits.jsonl", "a") as out:
                out.write(json.dumps({"n": n, "time": time.time(), "who": who, "message": message.strip(), "moves": self._moves(), "files": files}) + "\n")
            (self.own / "moves.json").unlink(missing_ok=True)
            self._history = None
            self.log(who, "committed", "", f"commit {n}: {len(changed)} changed" + (f", {message.strip()}" if message.strip() else ""))
            return {"commit": n, "changed": changed, "removed": gone}

    def history(self, name):
        """The versions of a document, the latest first: number, commit, time, message, fingerprints."""
        names, out = self.files(name), []

        def rename(names, moves):
            for old, new in moves:  # one after the other: a document may have moved several times
                names = [old + f[len(new):] if f == new or f.startswith(new + "/") else f for f in names]
            return names

        names = rename(names, reversed(self._moves()))
        commits = self.commits()
        for i, c in reversed(list(enumerate(commits))):
            hs = [c["files"].get(f) for f in names]
            before_names = rename(names, reversed(c.get("moves", [])))
            before = [commits[i - 1]["files"].get(f) for f in before_names] if i else [None] * len(names)
            if any(hs) and hs != before:
                out.append({"commit": c["n"], "time": c["time"], "who": c["who"], "message": c["message"], "contents": hs})
            names = before_names
        for k, v in enumerate(out):
            v["version"] = len(out) - k
        return out

    def version_text(self, name, version):
        for v in self.history(name):
            if v["version"] == version:
                texts = [self.kept(h) if h else "" for h in v["contents"]]
                return {"text": texts[0], "settings": texts[1] if len(texts) > 1 else None, **v}
        raise Refused(f"{name} has no version {version}")

    def restore(self, name, version, who="user"):
        """Bring an old version back as the current text. The text it replaces stays stored."""
        v = self.version_text(name, version)
        return self.write(name, v["text"], v["settings"], who=who)

    def difference(self, name, version):
        old, now = self.version_text(name, version), self.read(name)
        rows = []
        for a, b in ((old["text"], now["text"]), (old["settings"] or "", now["settings"] or "")):
            rows += list(difflib.unified_diff(a.splitlines(), b.splitlines(), f"version {version}", "now", lineterm="", n=2))
        return "\n".join(rows)

    # ------------------------------------------------------------------------------------------ log and news

    def log(self, who, what, name, note=""):
        with LOCK, open(self.own / "log.jsonl", "a") as f:
            f.write(json.dumps({"time": round(time.time(), 1), "who": who, "what": what, "path": name, "note": note}, ensure_ascii=False) + "\n")
        self.touch()

    def recent(self, n=100):
        p = self.own / "log.jsonl"
        if not p.exists():
            return []
        with open(p, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 400 * n))
            lines = f.read().decode(errors="replace").splitlines()
        out = []
        for line in reversed(lines):
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out[:n]

    def touch(self):
        with self.news:
            self.changes += 1
            self.news.notify_all()

    def wait(self, seen, timeout=25):
        with self.news:
            self.news.wait_for(lambda: self.changes != seen, timeout)
            return self.changes
