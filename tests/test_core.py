"""What does not need a page: the language, the folders, versions, assemblies, models, figures and the doors of the server."""

import json
import os
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "tools")]
from page import Report  # noqa: E402

from shoal import latex, models  # noqa: E402
from shoal.formula import fill  # noqa: E402
from shoal.language import Program, ProgramError  # noqa: E402
from shoal.server import Server  # noqa: E402
from shoal.workspace import Conflict, Refused, Workspace  # noqa: E402

check = Report()


def refuses(kind, f, words=""):
    try:
        f()
    except kind as e:
        return words in str(e)
    return False


# ---------------------------------------------------------------------------------------------- the language
STATE = "@state\ndef go():\n    speed = 1\n"
wrong = {
    "import os\n" + STATE: "cannot import",
    "x = open('a')\n" + STATE: "say what `x` is",
    STATE + "    y = z\n": "`z` is unknown",
    STATE + "    while 1:\n        turn = 0\n": "a state can compute",
    STATE + "    return nowhere\n": "return the name of a state",
    "gain = parameter(1)\n" + STATE + "    gain = 2\n": "is a parameter",
    STATE + "    turn = prox[9]\n": "from 0 to 7",
    STATE + "    turn = (1).__class__\n": "cannot be used",
    STATE + "    if light > 0:\n        side = 1\n    turn = side\n": "`side` is unknown",
    "speed = 1": "say what",
    "@state\ndef go():\n    speed = vmax\n": "for `speed = vmax` write `speed = 1`",
    STATE + "    turn = wmax / 2\n": "`wmax` is not needed",
    STATE + "    if 0.2 < nb_range:\n        turn = 0\n": "the distance of a neighbour goes from 0 to 1",
    "def f(): return 1\n": "no state",
}
for text, words in wrong.items():
    check(f"refused: {words}", refuses(ProgramError, lambda: Program(text), words))
p = Program(STATE + "    n = sum(prox[k] for k in range(8))\n    if n > 1 and chance(0.5):\n        return go\n    elif n > 2:\n        return go\n")
t = p.engine["machines"][0]["states"]["go"]["transitions"]
check("`return` after a chance and an elif keeps the order", len(p.engine["machines"][0]["states"]["go"]["do"]) >= 2 and t)
p = Program("a = parameter(2)\n@state\ndef one():\n    if light > a:\n        return two\n    speed = 0\n@state\ndef two():\n    return one\n")
check("nothing after a `return` is done", "go__ == 0" in " ".join(p.engine["machines"][0]["states"]["one"]["do"]))
check("senses are found", p.senses == {"light"})
old = {"variables": {"k": 0}, "machines": [{"states": {"a": {"enter": ["k = noise < 0 ? -1 : 1"], "do": ["if k > 0 then { turn = k ^ 2 } else { speed = -k }"], "transitions": [{"to": "a", "if": "t_state > 1", "rate": "0.5"}]}}}]}
check("formulas of tasks", fill({"a": "=2 * cos(0) + d"}, {"d": 1}) == {"a": 3.0} and refuses(ValueError, lambda: fill("=__import__('os')", {})))

# ---------------------------------------------------------------------------------------------- the workspace
tmp = tempfile.TemporaryDirectory(prefix="shoal-core-")
root = Path(tmp.name) / "w"
os.system(f"{sys.executable} '{HERE / 'tools' / 'make_starter.py'}' '{root}' > /dev/null")
server = Server(root, 8945)
threading.Thread(target=server.serve_forever, daemon=True).start()
a, w = server.actions, server.actions.w


def do(action, who="user", /, **k):
    return a.call(action, k, who)




for bad in ("../x.py", "controllers/../../x.py", "/etc/passwd", "controllers/.shoal/x.py", "other/x.py", "controllers/a\0.py", "controllers/ x.py"):
    check(f"outside or odd path refused: {bad!r}", refuses(Refused, lambda: w.write(bad, "x")))
(root / "controllers" / "link").symlink_to("/tmp")
check("links are not followed", refuses(Refused, lambda: w.write("controllers/link/x.py", "x")) and not any("link" in d for d in w.documents()))
(root / "controllers" / "link").unlink()

G = "controllers/basic/gather.py"
s = w.read(G)["stamp"]
w.write(G, w.read(G)["text"] + "\n# one\n", stamp=s)
check("a stale save is refused", refuses(Conflict, lambda: w.write(G, "x", stamp=s)))
do("commit", message="one")
w.move(G, "controllers/groups/gather all.py")
w.write("controllers/groups/gather all.py", w.read("controllers/groups/gather all.py")["text"] + "\n# two\n")
do("commit", message="two")
h = w.history("controllers/groups/gather all.py")
check("versions follow a document that moved", [v["version"] for v in h] == [3, 2, 1] and h[-1]["message"] == "Starting documents", h)
check("and count the same in the list", w.status()[0]["controllers/groups/gather all.py"]["version"] == 3, w.status()[0]["controllers/groups/gather all.py"])
check("an old version can be read", "# two" not in w.version_text("controllers/groups/gather all.py", 2)["text"])
do("delete", path="controllers/groups/gather all.py")
check("deleting keeps the document in the trash", len(list((w.own / "trash").rglob("gather all.py"))) == 1)
check("an AI cannot delete what is used", refuses(Refused, lambda: do("delete", "AI", path="controllers/foraging/two feedbacks.assembly.json"), "is used by"))
check("an AI must read before it replaces", refuses(Refused, lambda: do("write", "AI", path="controllers/basic/random walk.py", text="x"), "Read it first"))
check("page-only actions are closed to an AI", refuses(Refused, lambda: do("replay", "AI", controller={}, task={})))

# ---------------------------------------------------------------------------------------------- assemblies
A = "controllers/foraging/two feedbacks.assembly.json"
d = json.loads(w.read(A)["text"])
said = lambda more: (lambda r: r["problems"][0]["message"] if r["problems"] else "")(a.book.describe(A, json.dumps({**d, "wires": d["wires"] + more})))
check("a loop is named", "wait for each other" in said([{"from": "clear.speed", "to": "mover.dx"}]) or "type" in said([{"from": "clear.speed", "to": "mover.dx"}]))
check("wires of different types are refused", "of type motor" in said([{"from": "clear.speed", "to": "clear.limit"}]))
check("a delayed wire may close a loop", said([{"from": "mover.w", "to": "clear.limit", "delayed": True}]) == "")
do("set_wire_types", types={**a.book.wire_types(), "level": {"about": "", "colour": "#9a6b00", "accepts": ["motor"]}})
check("a type can accept another", said([{"from": "mover.speed", "to": "clear.limit"}]) == "")
check("types of the robot stay", refuses(Refused, lambda: do("set_wire_types", types={"motor": {"colour": "#000000"}}), "stays"))

# ---------------------------------------------------------------------------------------------- experiments
E = "experiments/foraging/one trail or two"
x = json.loads(w.read(E)["text"])
x.update(vary=[{"parameter": "task.robots", "values": [5, 8]}], trials=4, task={**x["task"], "values": {"duration": 600}})
w.write(E, json.dumps(x))
j = do("run", path=E, place="here")
j = a.jobs.wait_for(j["id"], 40)
r = do("results", path=E)
check("a batch gives every trial", j["state"] == "done" and all(q["measures"]["Food"]["n"] == 4 for q in r["rows"]), (j["state"], j["error"]))
c = do("compare", path=E, measure="Food")
check("controllers are tested at the same settings", len(c["pairs"]) == 2 and all(q["n"] == [4, 4] and q["p_corrected"] >= q["p"] for q in c["pairs"]), c)
check("nothing is run twice", refuses(Refused, lambda: do("run", path=E, place="here"), "done already"))
again = do("try_out", controller=x["controllers"][0], task={**x["task"], "values": {"duration": 600, "robots": 5}}, seed=2)["measures"]["Food"]
from shoal.experiments import Results, value_of  # noqa: E402

e = next(q for q in Results(w, E).load()["conditions"].values() if q["label"] == "steep response" and q["settings"]["task.robots"] == 5)
check("a trial watched alone is the trial of the batch", value_of(e, "2", "Food") == again, again)
check("what was run is kept", json.loads(w.kept(e["inputs"]))["scenario"]["robots"]["n"] == 5)
f = do("plot", path=E, figure={"kind": "bars", "y": "Food"})
check("a figure says n", "n = 4 trials" in f["caption"] and f["picture"].data.startswith("<?xml"), f["caption"])
check("a formula that is not one", refuses(ValueError, lambda: do("results", path=E, measures=["Food.__class__"])))

# ---------------------------------------------------------------------------------------------- configurations
do("configure", path=A, name="weak", values={"guide": {"dose": 0.01}, "mover.gain": 3})
c = w.configurations_of(A) + "/weak.json"
check("a configuration has a section for each module", json.loads(w.read(c)["text"])["values"] == {"guide": {"dose": 0.01}, "mover": {"gain": 3}})
check("an unknown parameter is refused", refuses(Refused, lambda: do("configure", path=A, name="x", values={"guide.nope": 1}), "no parameter"))
check("an existing one is not replaced by accident", refuses(Refused, lambda: do("configure", path=A, name="weak", values={}), "already"))
v = json.loads(w.read(c)["text"])
v["values"]["guide"]["gone"] = 5
w.write(c, json.dumps(v))
check("a value whose parameter is gone is left out", a.book.chosen({"path": A, "configuration": "weak"}, a.book.controller)[1] == {"guide.dose": 0.01, "mover.gain": 3} and do("read", path=c)["info"]["unused"] == ["guide.gone"])
do("commit", message="with weak")
B = "controllers/foraging/feedbacks twice.assembly.json"
do("move", path=A, to=B)
check("configurations go with their document", "weak" in [q["name"] for q in do("read", path=B)["configurations"]] and not (root / w.configurations_of(A)).exists())
check("experiments still find theirs", not do("read", path=E)["problems"], do("read", path=E)["problems"])
do("move", path=w.configurations_of(B) + "/collective choice.json", to=w.configurations_of(B) + "/one choice.json")
check("and follow a new name", json.loads(w.read(E)["text"])["controllers"][0]["configuration"] == "one choice" and not do("read", path=E)["problems"])
check("versions follow both moves", [q["message"] for q in w.history(w.configurations_of(B) + "/one choice.json")] == ["Starting documents"], w.history(w.configurations_of(B) + "/one choice.json"))
do("move", path=B, to=A)
o = do("overview")
check("the list has configurations inside their document only", not [q for q in o["documents"] if q["kind"] == "configuration"] and any(len(q.get("configurations", [])) == 4 for q in o["documents"]))

# ---------------------------------------------------------------------------------------------- fitness and evolution
T, L = "tasks/basic/go to the lamp.json", "controllers/basic/go to the lamp.py"
r = do("score", controller={"path": L}, task={"path": T}, fitness="reach the lamp", trials=10)["conditions"][0]
bad = do("score", controller={"path": "controllers/basic/random walk.py"}, task={"path": T}, fitness="reach the lamp", trials=10)["conditions"][0]
check("a fitness function separates good from bad", r["successes"] == 10 and bad["successes"] == 0, (r, bad))
q = json.loads(w.read(T)["text"])
q["fitness"]["wrong"] = {"cases": [{"measure": "nothing"}]}
check("a case on no measure is refused", "is not a measure" in a.book.describe(T, json.dumps(q))["problems"][0]["message"])
V = "experiments/lamp"
ev = {"kind": "evolution", "task": {"path": T, "values": {"duration": 60}}, "fitness": "reach the lamp", "controller": {"path": L, "values": {"gain": 0.5, "bright": 0.4}}, "evolve": {"parameters": {"gain": [0.5, 10], "bright": [0.3, 1]}}, "population": 30, "generations": 15, "trials": 3, "runs": 2}
do("write", path=V, text=json.dumps(ev))
check("its kind is known", do("read", path=V)["kind"] == "evolution")
j = a.jobs.wait_for(do("run", path=V, place="here")["id"], 50)
r = do("results", path=V)["runs"]
check("evolution improves a poor controller", j["state"] == "done" and all(q["successes"] >= 25 > 5 >= q["before"] for q in r), (j["error"], r))
do("keep_evolved", path=V, run=1, name="from evolution")
r2 = do("score", controller={"path": L, "configuration": "from evolution"}, task={"path": T, "values": {"duration": 60}}, fitness="reach the lamp")
check("what is kept is a configuration that works", r2["conditions"][0]["successes"] >= 25, r2)
P = "controllers/basic/wired.assembly.json"
do("write", path=P, text=json.dumps({"outputs": [{"name": "speed"}, {"name": "turn"}], "modules": [{"id": n, "controller": f"controllers/foraging/modules/{f}.py"} for n, f in (("mover", "steer"), ("clear", "keep clear"), ("search", "search, either side"))], "wires": [
    {"from": "mover.v", "to": "clear.v"}, {"from": "mover.w", "to": "clear.w", "gain": 0.8}, {"from": "clear.speed", "to": "out.speed"}, {"from": "clear.turn", "to": "out.turn"}, {"from": "search.at_run", "to": "search.active"}]}))
from shoal import evolution  # noqa: E402

for name, free in (("wires", {"wiring": True, "senses": ["light_ux", "light_uy", "prox0"]}), ("switches", {"switches": True, "parameters": {"clear.limit": [0.3, 1], "search.tau": [1, 200]}})):
    do("write", path=f"experiments/{name}", text=json.dumps({**ev, "controller": {"path": P}, "evolve": free, "generations": 6, "runs": 2}))
    a.jobs.wait_for(do("run", path=f"experiments/{name}", place="here")["id"], 50)
    same = []
    for r in do("results", path=f"experiments/{name}")["runs"]:
        g = evolution.evolved(a.book, f"experiments/{name}", r["run"])
        s = evolution.score(evolution.overlay(a.book, g["documents"]), {"path": g["controller"], "values": g["values"]}, ev["task"], "reach the lamp", 30, 1001)["conditions"][0]
        same.append((s["successes"], [round(q["mean"], 4) for q in s["cases"]]) == (r["successes"], [round(q["mean"], 4) for q in r["conditions"][0]["cases"]]))
    check(f"evolved {name} written as a document do exactly the same", len(same) == 2 and all(same), same)
check("what cannot evolve is said", "cannot evolve" in a.book.describe(V, json.dumps({**ev, "evolve": {"parameters": {"nope": [0, 1]}}}))["problems"][0]["message"])
check("a success is a measure of experiments", "Success: choose one source" in do("read", path=E)["info"]["measures"] and do("results", path=E, measures=["Success: choose one source"])["rows"][0]["measures"]["Success: choose one source"]["n"] == 4)

# ---------------------------------------------------------------------------------------------- older documents
with tempfile.TemporaryDirectory() as d:
    f = Path(d) / "controllers/x.assembly.json"
    f.parent.mkdir(parents=True)
    (Path(d) / "configurations").mkdir()
    f.write_text(json.dumps({"outputs": [], "parts": [{"id": "one", "controller": "a.py", "values": {"k": 1}}, {"id": "two", "controller": "b.py"}], "wires": [], "modules": [{"id": "one", "controller": "a.py"}, {"id": "three", "controller": "c.py"}]}))
    Workspace(d)
    v = json.loads(f.read_text())
    check("a file with both parts and modules keeps every module", "parts" not in v and v["modules"] == [{"id": "one", "controller": "a.py", "values": {"k": 1}}, {"id": "two", "controller": "b.py"}, {"id": "three", "controller": "c.py"}], v)

# ---------------------------------------------------------------------------------------------- one conversation
from shoal.actions import Actions  # noqa: E402
from shoal.assistant import Assistant  # noqa: E402

with tempfile.TemporaryDirectory() as d:
    b = Actions(d)
    say = lambda who, text, time, **k: {"from": who, "text": text, "time": time, **k}
    (b.w.own / "moves.json").write_text(json.dumps([["controllers/parts", "controllers/modules"]]))
    h = b.w.own / "assistant"
    (h / "aa.json").write_text(json.dumps({"about": "controllers/parts/x.py", "session": "older", "messages": [say("user", "one", 1), say("assistant", "yes", 1, steps=[]), say("user", "four", 40), say("assistant", "done", 40, steps=[])]}))
    (h / "bb.json").write_text(json.dumps({"about": "", "session": "latest", "messages": [say("user", "two", 20), say("assistant", "sure", 20, steps=[]), say("user", "five", 50), say("assistant", "end", 50, steps=[])]}))
    c = Assistant(b, 1)
    v = c.conversation()
    check("conversations of documents become one, in order", [m["text"] for m in v["messages"]] == ["one", "yes", "two", "sure", "four", "done", "five", "end"] and v["messages"][0]["path"] == "controllers/modules/x.py", v)
    check("it goes on with the latest memory, and is told the rest once", v["session"] == "latest" and "Researcher: one\nYou: yes" in v["carry"] and "five" not in v["carry"], v)
    check("the old files are kept", sorted(p.name for p in h.glob("*.old")) == ["aa.old", "bb.old"] and Assistant(b, 1).conversation() == v)
    check("a picture has a safe name", refuses(Refused, lambda: c.picture("../conversation.json"), "no such picture"))

# ---------------------------------------------------------------------------------------------- models
m = models.Model(r"\[ \frac{dx}{dt} = r x (1 - x) - h x \] \[ x(0) = 0.1 \] \[ y = 2 x \]", {"parameters": {"r": {"value": 1}, "h": {"value": 0.4}}})
check("steady states and stability", [(round(q["states"]["x"], 6), q["stable"]) for q in m.steady({})] == [(0.0, False), (0.6, True)], m.steady({}))
check("a quantity after a long time", abs(m.at("y", {}) - 1.2) < 1e-5)
check("two formulas agree, or not", m.same(r"r x - r x^2", r"r x (1-x)")["agree"] and not m.same("r x", "h x")["agree"])
check("what is not mathematics is said", refuses(latex.Unreadable, lambda: latex.parse(r"\frac{1}{")) and models.describe(r"\[ \langle x \rangle = 1 \]", "{}")["equations"][0]["kind"] == "shown")


# ---------------------------------------------------------------------------------------------- the server
def http(path, body=None, **headers):
    r = urllib.request.Request("http://127.0.0.1:8945" + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(r, timeout=20) as q:
            return q.status, q.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


check("another site cannot use it", http("/api/do/overview", {}, Origin="http://evil.example")[0] == 403 and http("/api/do/overview", {}, Host="evil.example")[0] == 403)
check("a form cannot use it", http("/api/do/overview", {}, **{"Content-Type": "text/plain"})[0] == 400)
check("a page older than the program is told to refresh", http("/api/do/overview", {}, Origin="http://127.0.0.1:8945")[0] == 409 and http("/api/do/overview", {}, **{"Origin": "http://127.0.0.1:8945", "X-Shoal": server.version})[0] == 200)
check("only files of the page are served", http("/../start.py")[0] == 404 and http("/%2e%2e/start.py")[0] == 404)
s, b = http("/mcp", {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
names = {q["name"] for q in json.loads(b)["result"]["tools"]}
check("an AI sees its actions, and not those of the page", {"overview", "write", "run", "plot", "compute", "distil", "compare"} <= names and not names & {"replay", "palette", "check"})
for topic in ("controllers", "networks and assemblies", "tasks", "experiments", "models", "simulator"):
    check(f"reference: {topic}", len(do("reference", "AI", topic=topic)["text"]) > 500)
import re  # noqa: E402

block = re.search(r"```python\n(\"\"\".*?)```", (HERE / "reference/controllers.md").read_text(), re.S)[1]
check("the example of the reference is right", bool(Program(block).states))
server.shutdown()
tmp.cleanup()
check.end()
