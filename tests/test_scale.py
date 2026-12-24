"""One scale: orders and readings go from -1 to 1 in programs, networks and on wires, and the robot's body alone turns them into metres."""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "tools")]
from page import Report  # noqa: E402

from shoal.server import Server  # noqa: E402

check = Report()
tmp = tempfile.TemporaryDirectory(prefix="shoal-scale-")
root = Path(tmp.name) / "w"
subprocess.run([sys.executable, str(HERE / "tools" / "make_starter.py"), str(root)], check=True, stdout=subprocess.DEVNULL)
a = Server(root, 8957).actions
do = lambda action, **k: a.call(action, k, "user")
A, P, Q, N = "controllers/t/a.assembly.json", "controllers/t/p.py", "controllers/t/q.py", "controllers/t/n.network.json"
OUT = [{"name": "speed"}, {"name": "turn"}]
LAMP = {"path": "tasks/basic/go to the lamp.json", "values": {"duration": 5}}


def task(name, senses, robots=1, **more):
    do("write", path=f"tasks/t/{name}.json", text=json.dumps({"description": "", "parameters": {}, "scenario": {"duration": 20, "arena": {"circle": [0, 0, 0.6]}, "robots": {"n": robots}, "senses": senses, "measures": [{"name": "mean_speed", "label": "speed"}], **more}}))
    return {"path": f"tasks/t/{name}.json"}


def play(controller, on=LAMP, seed=3, **values):
    return do("replay", controller={"path": controller, "values": values}, task=on, seed=seed)


def program(path, body, top=""):
    do("write", path=path, text=f'"""x"""\n{top}\n\n@state\ndef go():\n' + "".join(f"    {x}\n" for x in body.split("\n")))
    return path


same = lambda p, q: all(p[k] == q[k] for k in ("x", "y", "th"))
far = lambda r: math.dist((r["x"][0][0], r["y"][0][0]), (r["x"][-1][0], r["y"][-1][0]))
turned = lambda r: sum(math.remainder(q[0] - p[0], 2 * math.pi) for p, q in zip(r["th"], r["th"][1:]))

# ---------------------------------------------------------------- a program
full = far(play(program(P, "speed = 1\nturn = 0")))
check("full speed is 0.12 m/s", abs(full / 5 - 0.12) < 0.003, full / 5)
check("half of it is half", abs(far(play(program(P, "speed = 0.5\nturn = 0"))) / full - 0.5) < 0.02)
check("an order beyond 1 is full speed", abs(far(play(program(P, "speed = 7\nturn = 0"))) / full - 1) < 0.001)
check("turn 1 is the fastest turn, to the left", abs(turned(play(program(P, "speed = 0\nturn = 1"))) / 5 - 2 * 0.12 / 0.053) < 0.1)
check("an order can be read back and added to", same(play(program(P, "speed = 0.25\nspeed += 0.25\nturn = speed / 2")), play(program(P, "speed = 0.5\nturn = 0.25"))))

SEE = ["proximity", "neighbours", "odometry"]
crowd, objects = task("crowd", SEE, 12), task("objects", ["proximity", "objects"], 6, objects={"n": 30, "range": 0.3})
load = task("load", ["proximity", "load"], 6, load={"x": 0, "y": 0, "radius": 0.1, "weight": 2, "range": 0.4})
METRES = "physical_units()"
for name, on, mine, physical in (
    ("a neighbour's distance is a part of the range", crowd, "speed = 0.5\nturn = 0.5 if count(nb for nb in neighbours if nb.dist < 0.5) > 1 else 0", "speed = 0.5 * vmax\nturn = 0.5 * wmax if count(nb for nb in neighbours if nb.dist < 0.25) > 1 else 0"),
    ("what the wheels did is a part of full speed", crowd, "speed = 0.5 if odo_d > 0.7 or odo_dth > 0.3 else 1\nturn = 0.4 if odo_d < 0.6 else 0", "speed = vmax * (0.5 if odo_d > 0.7 * vmax * dt or odo_dth > 0.3 * wmax * dt else 1)\nturn = wmax * (0.4 if odo_d < 0.6 * vmax * dt else 0)"),
    ("the proximity vector is at most 1", crowd, "speed = 0.6\nturn = 1 if prox_x > 0.2 else 0", "speed = vmax * 0.6\nturn = wmax * (1 if prox_x > 0.2 * (1 + sqrt(2)) else 0)"),
    ("an object's distance is a part of the range", objects, "speed = 0.5\nturn = 0.5 if obj_count > 0 and obj_dist < 0.5 else 0", "speed = 0.5 * vmax\nturn = 0.5 * wmax if obj_count > 0 and obj_dist < 0.15 else 0"),
    ("a load's distance is a part of the range", load, "speed = 0.5\nturn = 0.5 if load_seen > 0 and load_dist < 0.75 else 0", "speed = 0.5 * vmax\nturn = 0.5 * wmax if load_seen > 0 and load_dist < 0.3 else 0"),
):
    r = play(program(P, mine), on)
    s = play(program(Q, physical, METRES), on)
    check(name + ": the same trial as in metres", same(r, s) and not same(r, play(program(Q, "speed = 0.5\nturn = 0"), on)))

# ---------------------------------------------------------------- wires
program(P, "speed = share\nturn = spin", 'share = parameter(1)\nspin = parameter(0)\nspeed = output("motor")\nturn = output("motor")')


def wired(*shares, stretched=False, gate=None, **wire):
    d = {"outputs": OUT, "modules": [{"id": f"m{k}", "controller": P, "values": {"share": s}} for k, s in enumerate(shares)], "wires": [{"from": f"m{k}.speed", "to": "out.speed", **wire} for k in range(len(shares))], **({"stretched": True} if stretched else {})}
    do("write", path=A, text=json.dumps(d))
    return far(play(A)) / full


near = lambda x, y: abs(x - y) < 0.02
check("a gain of 0.5 on full speed is half speed", near(wired(1, gain=0.5), 0.5))
check("a shift adds to it", near(wired(0.2, shift=0.3), 0.5))
check("orders add up: 0.6 + 0.3, 1 - 0.5", near(wired(0.6, 0.3), 0.9) and near(wired(1, -0.5), 0.5))
check("their sum is limited once, at the robot: 1 + 0.3 - 0.5 in any order", near(wired(1, 0.3, -0.5), 0.8) and near(wired(-0.5, 1, 0.3), 0.8) and near(wired(1, 0.3), 1))
nest = "controllers/t/nest.assembly.json"
do("write", path=nest, text=json.dumps({"outputs": OUT, "modules": [{"id": "p", "controller": P}, {"id": "q", "controller": P, "values": {"share": 0.3}}], "wires": [{"from": "p.speed", "to": "out.speed"}, {"from": "q.speed", "to": "out.speed"}]}))
do("write", path=A, text=json.dumps({"outputs": OUT, "modules": [{"id": "both", "controller": nest}, {"id": "back", "controller": P, "values": {"share": -0.5}}], "wires": [{"from": "both.speed", "to": "out.speed"}, {"from": "back.speed", "to": "out.speed"}]}))
check("also when a part of it comes from an assembly inside", near(far(play(A)) / full, 0.8))
check("a program in m/s gives shares to the others", (program(Q, "speed = 0.06\nturn = 0", METRES + '\nspeed = output("motor")\nturn = output("motor")'), do("write", path=A, text=json.dumps({"outputs": OUT, "modules": [{"id": "old", "controller": Q}, {"id": "new", "controller": P, "values": {"share": 0.25}}], "wires": [{"from": "old.speed", "to": "out.speed"}, {"from": "new.speed", "to": "out.speed"}]})), near(far(play(A)) / full, 0.75))[2])

# marks and colours pass unchanged
marks = {"path": "tasks/foraging/one source.json", "values": {"duration": 5, "robots": 2}}
program(Q, "speed = 0.2\nturn = 0\nled = 2\ndeposit = 0.05", 'speed = output("motor")\nturn = output("motor")\nled = output()\ndeposit = output()')
lit = task("lit", ["proximity", "led", "neighbours", "pheromone"], 2, pheromone={"cell": 0.005, "saturation": 100, "drops": {"radius": 0.03, "half_life": 60}})
two = {"outputs": [*OUT, {"name": "led"}, {"name": "deposit"}], "modules": [{"id": "q", "controller": Q}], "wires": [{"from": f"q.{x}", "to": f"out.{x}"} for x in ("speed", "turn", "led", "deposit")]}
do("write", path=A, text=json.dumps(two))
r, s = play(Q, lit), play(A, lit)
check("a colour and a dose of marks are the same on a wire", same(r, s) and {c for f in s["led"][1:] for c in f} == {2} and set(s["drops"]["a"]) == {0.05} == set(r["drops"]["a"]), (s.get("led", [])[:1], set(s["drops"]["a"])))
do("write", path=A, text=json.dumps({**two, "regulators": [{"id": "r", "switches": {"q": {"bias": 0}}}]}))
s = play(A, lit)
check("switched off: still, dark, and no marks", "led" not in s and not any(s.get("drops", {"a": []})["a"]) and s["x"][0] == s["x"][-1], [k for k in s if k in ("led", "drops")])

# ---------------------------------------------------------------- a network
net = lambda out, bias, act=None, **more: do("write", path=N, text=json.dumps({"inputs": [{"name": "light", "reads": {"source": "light"}}], "layers": [], "outputs": [{"name": o, "type": "motor"} for o in out], "weights": {"layers": [], "outputs": [{"bias": b, "act": act or "tanh", "w": [], "w_in": [0]} for b in bias]}, **more}))
net(["speed", "turn"], [0.5, 0])
check("a network's order is what its output says", near(far(play(N)) / full, math.tanh(0.5)))
net(["speed", "turn"], [0.5, 0], "linear")
check("linear outputs are taken as they are, and limited", near(far(play(N)) / full, 0.5) and (net(["speed", "turn"], [3, 0], "linear"), near(far(play(N)) / full, 1))[1])
net(["speed", "turn"], [0.5, 0], "linear", stretched=True)
check("one that is stretched answers on that scale", near(far(play(N)) / full, math.tanh(0.5)))
blank = do("write", path=N, text=json.dumps({"inputs": [{"name": "light", "reads": {"source": "light"}}], "layers": [{"neurons": 2}], "outputs": [{"name": "speed", "type": "motor"}, {"name": "led"}, {"name": "grip"}, {"name": "deposit"}]}))
check("each output answers within its range", [n["act"] for n in do("blank_weights", path=N)["weights"]["outputs"]] == ["tanh", "linear", "sigmoid", "tanh"])
many = task("many", ["proximity", "neighbours"], 30)
do("write", path=N, text=json.dumps({"inputs": [{"name": "nb_near", "reads": {"source": "nb_near"}}], "layers": [], "outputs": [{"name": "speed", "type": "motor"}, {"name": "turn", "type": "motor"}], "weights": {"layers": [], "outputs": [{"bias": 0, "act": "linear", "w": [], "w_in": [0]}, {"bias": -1, "act": "linear", "w": [], "w_in": [1]}]}}))
check("the sense of robots close by is at most 1", max(turned({"th": [[f[k]] for f in r["th"]]}) for r in [play(N, many)] for k in range(30)) < 1)

# ---------------------------------------------------------------- the stretched scale
check("stretched: half of full speed is full speed, and so is 1 - 0.5", near(wired(1, stretched=True, gain=0.5), 1) and near(wired(1, -0.5, stretched=True), 1) and near(wired(0.6, 0.3, stretched=True), math.tanh(math.atanh(0.6) + math.atanh(0.3))))
net(["speed", "turn"], [0.5, 0], "linear", stretched=True)
told = lambda d: (lambda p: p[0]["message"] if p else "")(a.book.describe(A, json.dumps({"outputs": OUT, "modules": [{"id": "n", "controller": N}], "wires": [{"from": "n.speed", "to": "out.speed"}], **d}))["problems"])
check("both scales do not mix, and it is said which is which", "n keeps orders on the stretched scale" in told({}) and told({"stretched": True}) == "", told({}))
net(["speed", "turn"], [0.5, 0])
check("the other way round too", "this assembly keeps orders on the stretched scale" in told({"stretched": True}))

tmp.cleanup()
check.end()
