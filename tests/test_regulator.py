"""Regulators: what they switch, what is refused, and what evolution makes of them. Trials are compared position by position."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from page import Report  # noqa: E402

from shoal import engine, evolution  # noqa: E402
from shoal.server import Server  # noqa: E402

check = Report()
tmp = tempfile.TemporaryDirectory(prefix="shoal-regulator-")
root = Path(tmp.name) / "w"
subprocess.run([sys.executable, str(HERE / "tools" / "make_starter.py"), str(root)], check=True, stdout=subprocess.DEVNULL)
a = Server(root, 8950).actions
T, R = "tasks/basic/go to the lamp.json", "controllers/basic/regulated.assembly.json"


def do(action, who="user", /, **k):
    return a.call(action, k, who)


base = {"outputs": [{"name": "speed"}, {"name": "turn"}], "modules": [{"id": n, "controller": f"controllers/foraging/modules/{f}.py"} for n, f in (("mover", "steer"), ("clear", "keep clear"), ("search", "search, either side"))], "wires": [
    {"from": "mover.v", "to": "clear.v"}, {"from": "mover.w", "to": "clear.w", "gain": 0.8}, {"from": "clear.speed", "to": "out.speed"}, {"from": "clear.turn", "to": "out.turn"}, {"from": "search.dy", "to": "mover.dy"}]}


def with_regulator(*g, wires=(), text=False):
    d = {**base, "wires": base["wires"] + list(wires), "regulators": list(g)}
    if text:
        return a.book.describe(R, json.dumps(d))["problems"]
    do("write", path=R, text=json.dumps(d))
    r = do("replay", "user", controller={"path": R}, task={"path": T, "values": {"duration": 20}}, seed=3)
    return r["x"], r["y"], r["th"]


LAMP = {"path": T, "values": {"duration": 60}}


def numbers(w):
    """Every number of a regulator's weights, in order."""
    return [x for n in [*w["hidden"], *w["switches"]] for x in (n["bias"], *n.get("w", []), *n.get("w_in", []), *n.get("rec", []))]


def off(when, **more):
    return {"bias": 1, "weights": when, **more}


plain = with_regulator()
check("a new regulator changes nothing", with_regulator({"id": "regulator", "reads": ["sensor.prox_max"], "switches": {"clear": {"bias": 1}}}) == plain)
wired = with_regulator(wires=[{"from": "search.at_run", "to": "clear.active"}])
one = {"id": "regulator", "switches": {"clear": {"bias": -0.5, "weights": {"search.at_run": 1}}}}
check("a regulator does what a wire to the switch does", with_regulator(one) == wired != plain)
check("it can decide through a neuron", with_regulator({"id": "regulator", "neurons": {"h1": {"bias": 0.5, "weights": {"search.at_run": -1}}}, "switches": {"clear": off({"h1": -2})}}) == wired)
still = with_regulator({"id": "regulator", "switches": {"clear": {"bias": -1}}})
check("a module switched off gives nothing", all(max(abs(p - q) for p, q in zip(still[0][0], f)) < 0.02 for f in still[0]))
x, y, th = with_regulator({"id": "regulator", "switches": {"clear.speed": {"bias": -1}}})
check("one output can be switched alone", max(abs(p - q) for p, q in zip(x[0], x[-1])) < 0.02 and max(abs(p - q) for p, q in zip(th[0], th[-1])) > 0.3)
check("a regulator can turn an output down instead of off", with_regulator({"id": "regulator", "switches": {"clear.speed": {"bias": 0, "activation": "sigmoid"}}}) not in (plain, (x, y, th)))
for name, g, more, words in (
    ("a module switched twice", one, [{"from": "search.at_run", "to": "clear.active"}], "is switched by a wire and by regulator"),
    ("a regulator that reads nothing known", {"id": "r", "switches": {"clear": off({"nope.x": 1})}}, [], "is not a module"),
    ("a switch on nothing", {"id": "r", "switches": {"clear.nope": off({})}}, [], "has no output"),
    ("a regulator with the name of a module", {"id": "clear"}, [], "cannot name a regulator"),
    ("a regulator in a loop", {"id": "r", "switches": {"search": off({"clear.speed": 1})}}, [], "wait for each other"),
):
    q = with_regulator(g, wires=more, text=True)
    check(f"{name} is refused", q and words in q[0]["message"], q)
two = {"id": "regulator", "reads": ["sensor.prox_max", "search.at_run", "sensor.light"], "neurons": {"h1": {"bias": 0.1, "weights": {"sensor.prox_max": -1}}, "h2": {"activation": "tanh", "weights": {"sensor.light": 0.5}}}, "switches": {"clear": off({"h1": -0.6, "h2": 0.2}), "search": off({"sensor.prox_max": -0.4}), "clear.turn": off({})}}
with_regulator(two, wires=[{"from": "sensor.light", "to": "mover.active", "gain": 3}])
do("write", path="experiments/regulated", text=json.dumps({"kind": "evolution", "task": LAMP, "fitness": "reach the lamp", "controller": {"path": R}, "evolve": {"switches": True}, "population": 30, "generations": 6, "trials": 3, "runs": 2}))
check("a regulator can evolve", do("evolvable", "user", controller={"path": R})["regulators"] == ["regulator"])
a.jobs.wait_for(do("run", path="experiments/regulated", place="here")["id"], 50)
same, moved = [], []
for r in do("results", path="experiments/regulated")["runs"]:
    g = evolution.evolved(a.book, "experiments/regulated", r["run"])
    kept = evolution.current(a.book, "experiments/regulated")[1]
    design, library = json.loads(a.w.kept(kept["inputs"]))[:2]
    raw = {**design["target_inline"], "weights": {"regulation": kept["runs"][str(r["run"])]["genome"]["regulation"]}}  # as the engine evolved it
    c = evolution.overlay(a.book, g["documents"]).controller(g["controller"])
    sc = a.book.scenario(a.book.task(T), LAMP["values"])
    trials = [engine.run(root.parent / f"{r['run']}{k}", top, lib, sc, "1001-1030")["runs"] for k, (top, lib) in enumerate(((raw, library), c.run_files({})))]
    same.append(len(trials[0]) == 30 and trials[0] == trials[1])
    e = c.content["regulators"][0]
    moved.append(list(e["reads"]) == two["reads"] and list(e["switches"]) == list(two["switches"]) and list(e["neurons"]) == ["h1", "h2"] and e["switches"]["clear"] != two["switches"]["clear"])
check("an evolved regulator written as a document does exactly the same", len(same) == 2 and all(same) and any(moved), (same, moved))

# ---------------------------------------------------------------- what passes is g times the signal
CONST = "controllers/basic/constant.py"
do("write", path=CONST, text='"""Always the same order."""\nshare = parameter(1)\nspeed = output("motor")\nturn = output("motor")\n\n\n@state\ndef steady():\n    speed = share\n    turn = 0\n')


def travelled(switches, share=1.0, target="a", wire=(), more=(), stretched=False, **g):
    """How far a robot that always asks for `share` of its top speed goes in the first 5 s, under a regulator."""
    d = {"outputs": base["outputs"], "modules": [{"id": "a", "controller": CONST, "values": {"share": share}}], "wires": [{"from": "a.speed", "to": "out.speed", **dict(wire)}, *more], **({"stretched": True} if stretched else {})}
    if switches is not None:
        d["regulators"] = [{"id": "r", "switches": {target: switches}, **g}]
    do("write", path=R, text=json.dumps(d))
    r = do("replay", "user", controller={"path": R}, task={"path": T, "values": {"duration": 5}}, seed=3)
    return ((r["x"][-1][0] - r["x"][0][0]) ** 2 + (r["y"][-1][0] - r["y"][0][0]) ** 2) ** 0.5


full = travelled(None)
part = {k: travelled(*v) / full for k, v in {
    "half by a sigmoid": ({"bias": 0, "activation": "sigmoid"},), "half by a relu": ({"bias": 0.5, "activation": "relu"},), "double of 0.3": ({"bias": 2, "activation": "relu"}, 0.3), "triple of full": ({"bias": 3, "activation": "relu"},),
    "one output": ({"bias": 0.5, "activation": "relu"}, 1.0, "a.speed"), "a wire": ({"bias": 0.5, "activation": "relu"}, 1.0, "gate.go", {"gate": "go"}), "a wire, 1": ({"bias": 1}, 0.7, "gate.go", {"gate": "go"}), "a wire, 0": ({"bias": 0}, 0.7, "gate.go", {"gate": "go"}),
}.items()}
near = lambda k, x: abs(part[k] - x) < 0.02
check("half of a full speed is half the speed, with a sigmoid and with a relu", near("half by a sigmoid", 0.5) and near("half by a relu", 0.5) and near("one output", 0.5) and near("a wire", 0.5), part)
check("a relu amplifies, up to the top speed", near("double of 0.3", 0.6) and near("triple of full", 1), part)
check("a wire passes unchanged at 1 and gives nothing at 0", near("a wire, 1", 0.7) and part["a wire, 0"] < 0.03, part)
check("a stretched switch keeps its scale", abs(travelled({"bias": 0.5, "activation": "relu"}, stretched=True) / full - 1) < 0.02 and abs(travelled({"bias": 3, "activation": "relu"}, 0.3, stretched=True) / full - 0.3) < 0.02)

near_wall = lambda k, **more: {"id": "regulator", "switches": {"clear": {"bias": -0.3 * k, "weights": {"sensor.prox_max": k}, "activation": "sigmoid", **more}}}
check("the slope of a sigmoid multiplies all it adds up", with_regulator(near_wall(1, slope=8)) == with_regulator(near_wall(8)) != plain)
check("a steep sigmoid does what on/off does", with_regulator({"id": "regulator", "switches": {"clear": {"bias": -0.5, "weights": {"search.at_run": 1}, "activation": "sigmoid", "slope": 100}}}) == wired)

# a gate on any wire: a module then hears nothing through it
gated = [{**w, "gate": "side"} if w["from"] == "search.dy" else w for w in base["wires"]]
mute = [w for w in base["wires"] if w["from"] != "search.dy"]


def trial(wires, *g, modules=None, seed=3, **values):
    do("write", path=R, text=json.dumps({**base, "modules": modules or base["modules"], "wires": wires, "regulators": list(g)}))
    r = do("replay", "user", controller={"path": R, "values": values}, task={"path": T, "values": {"duration": 20}}, seed=seed)
    return r["x"], r["y"], r["th"]


side = lambda n: {"id": "regulator", "switches": {"gate.side": n}}
check("a gate that is open changes nothing", trial(gated, side({"bias": 1})) == plain)
check("a gate that is closed is as if the wire were not there", trial(gated, side({"bias": 0})) == trial(mute, modules=[{**m, "values": {"dy": 0}} if m["id"] == "mover" else m for m in base["modules"]]) != plain)
check("a gate without a regulator is open", trial(gated) == plain)
two_wires = [{**w, "gate": "orders"} if w["to"].startswith("out.") else w for w in base["wires"]]
x, y, th = trial(two_wires, {"id": "regulator", "switches": {"gate.orders": {"bias": 0}}})
check("one gate can hold several wires", all(max(abs(p - q) for p, q in zip(x[0], f)) < 0.02 for f in x) and max(abs(p - q) for p, q in zip(th[0], th[-1])) < 0.1)

# ---------------------------------------------------------------- memory, and state machines
latch = {"id": "regulator", "neurons": {"close": {"bias": -0.6, "weights": {"sensor.prox_max": 1}, "memory": {"close": 0.4}}}, "switches": {"clear": off({"close": -2})}}
states = {"id": "regulator", "parameters": {"enter": 0.6, "leave": {"value": 0.2, "about": "Proximity below which it goes on"}}, "states": {"free": [{"to": "close", "when": "sensor.prox_max > enter"}], "close": [{"to": "free", "when": "sensor.prox_max <= leave"}]}, "switches": {"clear": {"gains": {"free": 1}}}}
no_memory = {**latch, "neurons": {"close": {"bias": -0.6, "weights": {"sensor.prox_max": 1}}}}
a_latch, a_machine = with_regulator(latch), with_regulator(states)
check("a neuron that reads itself holds a decision, exactly as a state machine does", a_latch == a_machine != plain and with_regulator(no_memory) != a_latch)
info = a.book.describe(R, json.dumps({**base, "regulators": [states]}))["info"]
check("its numbers are parameters of the assembly", info["parameters"]["regulator.enter"] == {"value": 0.6} and info["parameters"]["regulator.leave"] == {"value": 0.2, "about": "Proximity below which it goes on"}, info["parameters"])
check("and can be set in a trial", trial(base["wires"], states, **{"regulator.enter": 0.2, "regulator.leave": 0.1}) == trial(base["wires"], {**states, "parameters": {"enter": 0.2, "leave": 0.1}}) != a_machine)
r = do("replay", "user", controller={"path": R}, task={"path": T, "values": {"duration": 20}}, seed=3)
shown = next((s for s in r["states"] if s["name"] == "regulator"), None)
check("its state is shown in replays", shown and shown["states"] == ["free", "close"] and {q for f in shown["at"] for q in f} == {0, 1}, [s["name"] for s in r["states"]])
timed = {"id": "regulator", "states": {"on": [{"to": "off", "when": "time_in_state > 3 or chance(0.01)"}], "off": [{"to": "on", "when": "time_in_state > 2 and not clear.speed > 0.99"}]}, "switches": {"clear": {"gains": {"on": 0.5, "off": 2}}}}
check("time, chance and orders can be used in a condition; it may read what it switches", with_regulator(timed) not in (plain, a_machine))
own = {"id": "regulator", "reads": ["clear.speed"], "delayed": ["clear.speed"], "neurons": {"h": {"weights": {"clear.speed": 1}, "bias": -0.5}}, "switches": {"search": off({"h": -2})}}
check("a loop is broken by reading the step before", with_regulator(own) != plain)
nest = "controllers/basic/nest.assembly.json"
do("write", path=nest, text=json.dumps({**base, "wires": base["wires"], "regulators": [states]}))
outer = {"outputs": base["outputs"], "modules": [{"id": "all", "controller": nest, "values": {"regulator.enter": 0.6}}], "wires": [{"from": "all.speed", "to": "out.speed"}, {"from": "all.turn", "to": "out.turn"}]}
do("write", path=R, text=json.dumps({**outer, "regulators": [{"id": "r", "switches": {"all": {"bias": 1, "activation": "relu"}}}]}))
r = do("replay", "user", controller={"path": R}, task={"path": T, "values": {"duration": 20}}, seed=3)
check("a regulator inside a module of a module", (r["x"], r["y"], r["th"]) == a_machine and "all/regulator" in [s["name"] for s in r["states"]], [s["name"] for s in r["states"]])

S = states["states"]
for name, g, more, words in (
    ("an unknown state", {**states, "states": {**S, "free": [{"to": "lost", "when": "enter > 1"}]}}, [], "leads to “lost”, which is not a state"),
    ("a sense without its place", {**states, "states": {**S, "free": [{"to": "close", "when": "prox_max > enter"}]}}, [], "from free to close: “prox_max” is unknown here: write sensor.prox_max"),
    ("an unknown name", {**states, "states": {**S, "free": [{"to": "close", "when": "sensor.prox_max > far"}]}}, [], "“far” is unknown here"),
    ("an unknown signal", {**states, "states": {**S, "free": [{"to": "close", "when": "clear.nope > 1"}]}}, [], "clear has no output “nope”"),
    ("a condition that is not one", {**states, "states": {**S, "free": [{"to": "close", "when": "sensor.prox_max >"}]}}, [], "is not a condition"),
    ("a state with a name taken by the robot", {**states, "states": {"light": []}, "switches": {}}, [], "regulator, state light: `light` already means something"),
    ("a gain for a state that is not there", {**states, "switches": {"clear": {"gains": {"walk": 1}}}}, [], "there is no state “walk”"),
    ("weights in a state machine", {**states, "switches": {"clear": off({})}}, [], "bias and weights are for a network"),
    ("gains in a network", {"id": "r", "switches": {"clear": {"gains": {"free": 1}}}}, [], "gains are for a state machine"),
    ("a gate that no wire has", {"id": "r", "switches": {"gate.hush": off({})}}, [], "no wire has \"gate\": \"hush\""),
    ("a slope without a sigmoid", {"id": "r", "switches": {"clear": off({}, slope=3)}}, [], "“slope” is a number"),
    ("a memory of nothing", {"id": "r", "neurons": {"h": {"memory": {"k": 1}}}, "switches": {}}, [], "“k”, which is not a neuron"),
    ("a gated wire in a loop", {"id": "r", "switches": {"gate.back": off({"clear.speed": 1})}}, [{"from": "sensor.light", "to": "clear.limit", "gate": "back"}], "r and clear wait for each other"),
):
    q = with_regulator(g, wires=more, text=True)
    check(f"{name} is refused", q and words in q[0]["message"], q)

# ---------------------------------------------------------------- they evolve
graded = {"id": "regulator", "neurons": {"near": {"bias": -0.6, "slope": 6, "activation": "sigmoid", "weights": {"sensor.prox_max": 1}, "memory": {"near": 0.4}}}, "switches": {"clear": {"bias": 1.3, "slope": 3, "activation": "sigmoid", "weights": {"near": -2}}, "gate.side": {"bias": 0.7, "activation": "relu", "weights": {"sensor.light": 0.3}}}}
do("write", path=R, text=json.dumps({**base, "wires": gated, "regulators": [graded, {**states, "id": "machine", "switches": {"search": {"gains": {"free": 1, "close": 0.4}}}}]}))
check("what can evolve in them", (lambda q: q["regulators"] == ["regulator"] and "machine.enter" in q["parameters"])(do("evolvable", "user", controller={"path": R})))
do("write", path="experiments/both", text=json.dumps({"kind": "evolution", "task": LAMP, "fitness": "reach the lamp", "controller": {"path": R}, "evolve": {"switches": True, "parameters": {"machine.enter": [0.1, 0.9]}}, "population": 30, "generations": 6, "trials": 3, "runs": 2}))
a.jobs.wait_for(do("run", path="experiments/both", place="here")["id"], 50)
same, moved = [], []
for r in do("results", path="experiments/both")["runs"]:
    g = evolution.evolved(a.book, "experiments/both", r["run"])
    kept = evolution.current(a.book, "experiments/both")[1]
    design, library = json.loads(a.w.kept(kept["inputs"]))[:2]
    genome = kept["runs"][str(r["run"])]["genome"]
    c = evolution.overlay(a.book, g["documents"]).controller(g["controller"])
    top, lib = c.run_files({})
    e, m = c.content["regulators"]
    same.append(numbers(top["weights"]["regulation"]["regulator_regulator"]) == numbers(genome["regulation"]["regulator_regulator"]))
    moved.append((e["neurons"]["near"]["memory"], e["neurons"]["near"]["slope"], e["switches"]["clear"]["slope"], e["switches"]["clear"]["weights"] != graded["switches"]["clear"]["weights"], m["parameters"]["enter"] != 0.6, m["parameters"]["leave"]["value"] == 0.2, m["states"] == S))
check("weights and the numbers of states evolve, memories too, and are written exactly; no memory is added and the states stay", len(same) == 2 and all(same) and any(q[3] for q in moved) and any(q[4] for q in moved) and all(list(q[0]) == ["near"] and q[1:3] == (8, 4) and q[5] and q[6] for q in moved), (same, moved))
do("write", path="experiments/wires", text=json.dumps({"kind": "evolution", "task": LAMP, "fitness": "reach the lamp", "controller": {"path": R}, "evolve": {"wiring": True}}))
q = do("read", path="experiments/wires")["problems"]
check("wires that a regulator controls do not evolve, and it is said", q and "wires cannot evolve while a regulator controls wires" in q[0]["message"], q)
tmp.cleanup()
check.end()
