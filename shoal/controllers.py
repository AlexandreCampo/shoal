"""Controllers of three kinds, seen alike: a program with states, a neural network, or an assembly of controllers.

Each has parameters, inputs and outputs. `build` turns one, with chosen values, into what the engine runs.
"""

import copy
import json

from . import language, regulators
from .workspace import Refused, digest, pretty

SENSORS = {  # what a wire can read from the robot: (type, senses the task must give, meaning)
    **{f"prox{k}": ("level", "proximity", f"proximity reading, {w}") for k, w in enumerate(("front", "front left", "left", "back left", "back", "back right", "right", "front right"))},
    "prox_max": ("level", "proximity", "largest proximity reading"),
    "light": ("level", "light", "light where the robot stands"),
    "light_ux": ("direction", "light_direction", "direction of the lamp, forward component"),
    "light_uy": ("direction", "light_direction", "direction of the lamp, left component"),
    "light_x": ("direction", "light_direction", "direction of the lamp times the light, forward component"),
    "light_y": ("direction", "light_direction", "direction of the lamp times the light, left component"),
    "pheromone": ("level", "pheromone", "strongest mark ahead"),
    "pheromone_ux": ("direction", "pheromone", "direction of that mark, forward component"),
    "pheromone_uy": ("direction", "pheromone", "direction of that mark, left component"),
    "pheromone_x": ("direction", "pheromone", "direction of that mark times its strength, forward component"),
    "pheromone_y": ("direction", "pheromone", "direction of that mark times its strength, left component"),
    "on_area": ("level", "ground", "1 on an area of the floor"),
    "area_value": ("level", "ground", "value of the area under the robot"),
    "carrying": ("level", "gripper", "1 while carrying an item"),
    "neighbours": ("level", "neighbours", "number of neighbours, n / (n + 5)"),
    "nb_x": ("direction", "neighbours", "where the neighbours are, forward component"),
    "nb_y": ("direction", "neighbours", "where the neighbours are, left component"),
    "nb_near": ("level", "neighbours", "neighbours within 25 cm, n / 5"),
    "align_x": ("direction", "neighbour_headings", "mean heading of the neighbours, forward component"),
    "align_y": ("direction", "neighbour_headings", "mean heading of the neighbours, left component"),
    "random": ("level", None, "random number between -1 and 1"),
    "random2": ("level", None, "a second random number"),
    "bias": ("level", None, "always 1"),
    "msg_count": ("level", "messages", "messages received, n / (n + 5)"),
    "msg_mean": ("level", "messages", "mean of the messages received"),
    "msg_max": ("level", "messages", "largest message received"),
    "msg_x": ("direction", "messages", "where messages come from, forward component"),
    "msg_y": ("direction", "messages", "where messages come from, left component"),
    "clock_rate": ("level", None, "rate of a clock to keep, from the “clock” of the task: pulses in 10 s"),
    "clock_signal": ("level", None, "what speeds up or slows down that clock, from the task"),
}
SENSE_BUNDLES = {  # senses that go together: added, wired and folded as one
    "prox 0–7": ([f"prox{k}" for k in range(8)], "the eight proximity readings, all around"),
    "lamp": (["light_ux", "light_uy"], "direction of the lamp, forward and left"),
    "lamp × light": (["light_x", "light_y"], "direction of the lamp times the light"),
    "mark": (["pheromone_ux", "pheromone_uy"], "direction of the strongest mark, forward and left"),
    "mark × strength": (["pheromone_x", "pheromone_y"], "direction of that mark times its strength"),
    "neighbours": (["nb_x", "nb_y"], "where the neighbours are, forward and left"),
    "their heading": (["align_x", "align_y"], "mean heading of the neighbours, forward and left"),
    "messages from": (["msg_x", "msg_y"], "where messages come from, forward and left"),
}
ACTUATORS = {"speed": ("motor", None), "turn": ("motor", None), "led": ("level", "led"), "grip": ("level", "gripper"), "deposit": ("level", "pheromone"), "msg": ("level", "messages")}
ACTIVATIONS = ("tanh", "sigmoid", "relu", "linear", "on/off", "gauss", "dead zone", "multiply", "accumulate")
WIRE_TYPES = {
    "motor": {"about": "Speed or turning rate sent to the wheels", "colour": "#a8246e", "accepts": []},
    "direction": {"about": "One component of a direction to follow, forward or left", "colour": "#1f6f8b", "accepts": []},
    "level": {"about": "A quantity, or 0 and 1 for off and on", "colour": "#9a6b00", "accepts": []},
}


def kind_of(name):
    if name.endswith(".network.json"):
        return "network"
    if name.endswith(".assembly.json"):
        return "assembly"
    if name.startswith("controllers/") and name.endswith(".py"):
        return "program"
    raise Refused(f"{name} is not a controller")


def title(name):
    n = name.rsplit("/", 1)[-1]
    for end in (".network.json", ".assembly.json", ".json", ".py"):
        if n.endswith(end):
            return n[: -len(end)]
    return n


def parse_json(text, what):
    try:
        v = json.loads(text)
    except ValueError as e:
        raise Refused(f"{what} is not valid JSON: {e}") from None
    if not isinstance(v, dict):
        raise Refused(f"{what} must be an object {{...}}")
    return v


class Controller:
    """What the others need to know: parameters {name: {value, about, ...}}, inputs, outputs, states, senses, sources."""

    def __init__(self, book, name, text, chain=()):
        self.name, self.kind, self.text = name, kind_of(name), text
        self.states, self.transitions, self.sources, self.description = [], [], {name: digest(text)}, ""
        self.stretched = False
        if name in chain:
            raise Refused(f"{name} contains itself")
        if len(chain) > 7:
            raise Refused("controllers can be nested eight deep at most")
        getattr(self, f"_{self.kind}")(book, chain)

    # ------------------------------------------------------------------------------------------ a program

    def _program(self, book, chain):
        try:
            p = self.program = language.Program(self.text)
        except language.ProgramError as e:
            e.document = self.name
            raise
        self.description = p.description
        self.parameters = {k: {x: v[x] for x in ("value", "about", "unit", "low", "high") if x in v} for k, v in p.parameters.items()}
        ins, outs, states = p.ports()
        self.inputs, self.outputs, self.state_outputs = ins, outs, states
        self.states, self.transitions = list(p.states), p.transitions
        self.senses, self.uses = sorted(p.senses), sorted(p.uses)

    # ------------------------------------------------------------------------------------------ a network

    def _network(self, book, chain):
        d = self.content = parse_json(self.text, self.name)
        self.description, self.stretched = d.get("description", ""), bool(d.get("stretched"))
        self.parameters, self.state_outputs = {}, []
        self.inputs = [{"name": i["name"], "type": i.get("type", "level"), "about": i.get("about", ""), "value": i.get("value", 0), "reads": i.get("reads")} for i in d.get("inputs", [])]
        self.outputs = [{"name": o["name"], "type": o.get("type", "level"), "about": o.get("about", "")} for o in d.get("outputs", [])]
        if not self.outputs:
            raise Refused(f"{self.name}: a network needs at least one output")
        for i in self.inputs:
            if i["reads"] and i["reads"].get("source") not in SENSORS:
                raise Refused(f"{self.name}: input {i['name']} reads “{i['reads'].get('source')}”, which is not a sensor")
        for layer in d.get("layers", []):
            if layer.get("activation", "tanh") not in ACTIVATIONS or not 1 <= int(layer.get("neurons", 0)) <= 256:
                raise Refused(f"{self.name}: a layer has 1 to 256 neurons and one of the activations {', '.join(ACTIVATIONS)}")
        self.senses = sorted({SENSORS[i["reads"]["source"]][1] for i in self.inputs if i["reads"]} - {None})
        self.uses = [i["reads"]["source"] for i in self.inputs if i["reads"]]
        self.trained = bool(d.get("weights"))

    # ------------------------------------------------------------------------------------------ an assembly

    def _assembly(self, book, chain):
        d = self.content = parse_json(self.text, self.name)
        self.description, self.stretched = d.get("description", ""), bool(d.get("stretched"))
        self.inputs = [{"name": i["name"], "type": i.get("type", "level"), "about": i.get("about", ""), "value": i.get("value", 0)} for i in d.get("inputs", [])]
        self.outputs = [{"name": o["name"], "type": o.get("type") or ACTUATORS.get(o["name"], ("level",))[0], "about": o.get("about", "")} for o in d.get("outputs", [])]
        self.state_outputs, self.parameters, self.modules, senses = [], {}, {}, set()
        for module in d.get("modules", []):
            i = module.get("id", "")
            if not i.isidentifier() or i != i.lower() or i in ("in", "out", "sensor", "gate") or i in self.modules:
                raise Refused(f"{self.name}: “{i}” cannot name a module (lowercase letters, digits and _, once each)")
            child = book.controller(module.get("controller", ""), (*chain, self.name))
            if child.kind != "program" and child.stretched != self.stretched:
                old, new = (title(child.name), "this assembly") if child.stretched else ("this assembly", title(child.name))
                raise Refused(f"{self.name}: {old} keeps orders on the stretched scale (“stretched”), {new} has them from -1 to 1. An assembly and all it contains use the same scale.")
            values = dict(module.get("values") or {})
            known = {**child.parameters, **{x["name"]: x for x in child.inputs}}
            for k in values:
                if k not in known:
                    raise Refused(f"{self.name}: {i} has no parameter or input “{k}”")
            self.modules[i] = {"controller": child, "values": values}
            self.sources.update(child.sources)
            senses |= set(child.senses)
            for k, v in child.parameters.items():
                self.parameters[f"{i}.{k}"] = {**v, "value": values.get(k, v["value"])}
        if not self.modules:
            raise Refused(f"{self.name}: an assembly needs at least one module")
        types = book.wire_types()
        self.wires = []
        for w in d.get("wires", []):
            a, b = self._end(w.get("from"), True, w), self._end(w.get("to"), False, w)
            if a[0] == "sensor":
                senses.add(SENSORS[a[1]][1])
            if b[1] != "active" and a[2] != b[2] and a[2] not in types.get(b[2], {}).get("accepts", []):
                raise Refused(f"{self.name}: {w['from']} is of type {a[2]} and {w['to']} of type {b[2]}. Wires join the same type, or a type that accepts the other.")
            gate = w.get("gate") or None
            if gate and (not isinstance(gate, str) or not gate.isidentifier() or b[1] == "active"):
                raise Refused(f"{self.name}: {w['from']} → {w['to']}: " + ("a wire to a switch has no gate" if b[1] == "active" else f"“{gate}” cannot name a gate (letters, digits and _)"))
            self.wires.append({"from": a, "to": b, "gain": float(w.get("gain", 1)), "shift": float(w.get("shift", 0)), "delayed": bool(w.get("delayed")), "gate": gate})
        self.regulators = regulators.read(self, d.get("regulators") or [], ACTIVATIONS)
        for i, g in self.regulators.items():
            if g["program"]:
                self.parameters.update({f"{i}.{k}": {x: v[x] for x in ("value", "about", "unit", "low", "high") if x in v} for k, v in g["program"].parameters.items()})
        senses |= {SENSORS[r[1]][1] for g in self.regulators.values() for r in g["reads"].values() if r[0] == "sensor"}
        self._no_loop()
        # an input that is not wired keeps its value, and can be set and varied like a parameter
        fed = {(w["to"][0], w["to"][1]) for w in self.wires}
        for i, module in self.modules.items():
            for x in module["controller"].inputs:
                if (i, x["name"]) not in fed and not x.get("reads"):
                    self.parameters[f"{i}.{x['name']}"] = {"value": module["values"].get(x["name"], x["value"]), "about": x["about"]}
        self.senses = sorted(senses - {None})
        self.uses = sorted({a[1] for a in self.read_outside() if a[0] == "sensor"} | {u for p in self.modules.values() for u in p["controller"].uses})

    def read_outside(self):
        """Every place something is read from, by a wire or by a regulator."""
        return [w["from"] for w in self.wires] + [r for g in self.regulators.values() for r in g["reads"].values()]

    def _no_loop(self):
        """Modules that would wait for each other: refuse, and name them."""
        needs = {}
        for i, g in self.regulators.items():
            needs[("regulator", i)] = [("module", r[0]) for s, r in g["reads"].items() if r[0] in self.modules and s not in g["delayed"]]
            for k in g["switches"]:
                needs.setdefault(("switch", k if k.startswith("gate.") else k.partition(".")[0]), []).append(("regulator", i))
        for w in self.wires:
            a, b = w["from"], w["to"]
            if w["gate"] and b[0] in self.modules:
                needs.setdefault(("module", b[0]), []).append(("switch", f"gate.{w['gate']}"))
            if a[0] not in self.modules or b[0] not in self.modules:
                continue
            if b[1] == "active":
                needs.setdefault(("switch", b[0]), []).append(("module", a[0]))
            elif not w["delayed"]:
                needs.setdefault(("module", b[0]), []).extend([("module", a[0]), ("switch", a[0])])
        done, trail = set(), []

        def visit(n):
            if n in trail:
                raise Refused(f"{self.name}: {' and '.join(dict.fromkeys(x[1].removeprefix("gate.") for x in trail[trail.index(n):] if x[1] in self.modules or x[1] in self.regulators))} wait for each other. One wire of the loop must be “delayed”: it then carries the value of the step before.")
            if n not in done:
                trail.append(n)
                for m in needs.get(n, []):
                    visit(m)
                done.add(trail.pop())

        for n in needs:
            visit(n)

    def _end(self, text, source, wire):
        """The (place, port, type) of one end of a wire."""
        if not isinstance(text, str) or "." not in text:
            raise Refused(f"{self.name}: a wire goes from PLACE.NAME to PLACE.NAME, not {wire}")
        place, port = text.split(".", 1)
        if source and place == "sensor":
            if port not in SENSORS:
                raise Refused(f"{self.name}: there is no sensor “{port}”")
            return place, port, SENSORS[port][0]
        if place == ("in" if source else "out"):
            for x in self.inputs if source else self.outputs:
                if x["name"] == port:
                    return place, port, x["type"]
            raise Refused(f"{self.name}: the assembly has no {'input' if source else 'output'} “{port}”")
        if place in self.modules:
            c = self.modules[place]["controller"]
            if not source and port == "active":
                return place, port, "level"
            for x in [*c.outputs, *c.state_outputs] if source else c.inputs:
                if x["name"] == port:
                    return place, port, x["type"]
            raise Refused(f"{self.name}: {place} has no {'output' if source else 'input'} “{port}”")
        raise Refused(f"{self.name}: “{place}” is not a module of this assembly")

    # ------------------------------------------------------------------------------------------ for the engine

    def split(self, values):
        """Values given as {"module.name": x} for an assembly, sent to each module."""
        out = {i: {} for i in [*self.modules, *(i for i, g in self.regulators.items() if g["program"])]}
        for k, v in values.items():
            i, _, rest = k.partition(".")
            if i not in out or not rest:
                raise Refused(f"{self.name} has no parameter “{k}”")
            out[i][rest] = v
        return out

    def check_values(self, values):
        for k, v in values.items():
            if k not in self.parameters and k not in {i["name"] for i in self.inputs}:
                raise Refused(f"{title(self.name)} has no parameter “{k}” (it has {', '.join(self.parameters) or 'none'})")
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise Refused(f"{k} must be a number")

    def build(self, values, library, states_out=False, typed=False):
        """The engine's reference to this controller, embedded. `library` collects the files it needs."""
        if self.kind == "program":
            return add(library, "teacher", {"teacher.json": self.program.compiled(values, states_out)})
        if self.kind == "network":
            return add(library, "module", self._module(typed))
        return add(library, "supermodule", {"supermodule.json": self._super(values, library)})

    def _module(self, typed=False):
        d = self.content
        spec = {
            "inputs": [{"name": i["name"], "type": i["type"] if typed else "any"} for i in self.inputs],
            "layers": [{"activation": "tanh", **layer} for layer in d.get("layers", [])],
            "outputs": [{"name": o["name"], "type": o.get("type", "level") if typed else "any", "activation": answer(o, self.stretched)} for o in d["outputs"]],
        }
        if d.get("symmetry"):
            spec["symmetry"] = d["symmetry"]
        return {"module.json": spec, **({"weights.json": d["weights"]} if d.get("weights") else {})}

    def _super(self, values, library, top=False, evolving=None):
        """`evolving`: the wires will change. Ports then keep their types, the senses given are offered as sources, and
        gains between modules are listed so that evolved wires can be read back."""
        kind = (lambda t: t) if evolving is not None else (lambda t: "any")
        gains, gates, controlled = {}, {}, {k[5:] for g in self.regulators.values() for k in g["switches"] if k.startswith("gate.")}
        if evolving is not None and (controlled or any(g["program"] or g["delayed"] for g in self.regulators.values())):
            raise Refused(f"{title(self.name)}: wires cannot evolve while a regulator controls wires, reads the step before, or is a state machine")
        mine = {i["name"] for i in self.inputs}
        given = self.split({k: v for k, v in values.items() if k not in mine})
        inputs = {i["name"]: {"name": i["name"], "type": kind(i["type"]), "reads": {"value": float(values.get(i["name"], i["value"]))}} for i in self.inputs}
        units, wiring, delayed, networks, weights, fed = [], [], [], [], {}, {}

        def source(w):
            place, port, sort = w["from"]
            if place == "sensor":
                key = f"s_{port}" + ("" if (w["gain"], w["shift"]) == (1, 0) else f"_{digest(repr((w['gain'], w['shift'])))[:6]}")
                inputs.setdefault(key, {"name": key, "type": kind(sort), "private": True, "reads": {"source": port, "scale": w["gain"], "offset": w["shift"]}})
                return f"in.{key}"
            name = f"{place}.{port}"
            if (w["gain"], w["shift"]) == (1, 0) or w["to"][1] == "active":
                return name
            # a gain between two modules: a neuron that does only that
            unit = f"g_{digest(name + repr((w['gain'], w['shift'])))[:8]}"
            if not any(m["id"] == unit for m in units):
                ref = add(library, "module", {
                    "module.json": {"inputs": [{"name": "x", "type": kind(sort)}], "layers": [], "outputs": [{"name": "y", "type": kind(w["to"][2]), "activation": "linear"}]},
                    "weights.json": {"layers": [], "outputs": [{"bias": w["shift"], "act": "linear", "w": [], "w_in": [w["gain"]]}]},
                })
                units.append({"id": unit, "module": ref, "default": "on"})
                gains[unit] = [w["gain"], w["shift"]]
                wiring.append({"from": name, "to": f"{unit}.x"})
            return f"{unit}.y"

        for i, module in self.modules.items():
            c = module["controller"]
            v = {**module["values"], **given[i]}
            states = any(a[0] == i and a[1] in {s["name"] for s in c.state_outputs} for a in self.read_outside())
            units.append({"id": i, "module": c.build(v if c.kind != "network" else {}, library, states, evolving is not None), "default": "on"})
        for w in self.wires:
            i, port, _ = w["to"]
            if port == "active" and i != "out":
                fed.setdefault(i, []).append((source(w), w["gain"] if w["from"][0] != "sensor" else 1.0))
                continue
            target, into = f"{i}.{port}", wiring
            if w["delayed"] and i != "out":
                into = delayed
            if w["gate"] in controlled:  # through a unit that changes nothing, which the regulator switches
                n = gates[w["gate"]] = gates.get(w["gate"], 0) + 1
                into.append({"from": source(w), "to": f"gate-{w['gate']}.x{n}"})
                wiring.append({"from": f"gate-{w['gate']}.y{n}", "to": target})
            else:
                into.append({"from": source(w), "to": target})
        for name, n in gates.items():
            units.append({"id": f"gate-{name}", "module": passing(library, n, self.stretched), "default": "on"})
        wired = {(w["to"][0], w["to"][1]) for w in self.wires}
        for i, module in self.modules.items():
            v = {**module["values"], **given[i]}
            for x in module["controller"].inputs:
                if (i, x["name"]) in wired:
                    continue
                if evolving is not None and not x.get("reads") and not v.get(x["name"], x["value"]):
                    continue  # an input at 0 with nothing wired: open to a new wire
                key = f"k_{i}_{x['name']}"
                r = x.get("reads")
                reads = {"source": r["source"], "scale": float(r.get("scale", 1)), "offset": float(r.get("shift", 0))} if r and x["name"] not in v else {"value": float(v.get(x["name"], x["value"]))}
                inputs[key] = {"name": key, "type": "constant" if evolving is not None else "any", "private": True, "reads": reads}
                wiring.append({"from": f"in.{key}", "to": f"{i}.{x['name']}"})
        for i, reads in fed.items():
            names = [r for r, _ in reads]
            networks.append({"id": f"active_{i}", "hidden": 0, "reads": names, "targets": [{"module": i}]})
            weights[f"active_{i}"] = {"reads": names, "hidden": [], "switches": [{"bias": -0.5, "act": "on/off", "w": [], "w_in": [g for _, g in reads]}]}
        for i, g in self.regulators.items():
            if not g["switches"]:
                continue
            names, order = list(g["reads"]), list(g["neurons"])
            plain = lambda n, i=i: source({"from": g["reads"][n], "to": (i, "reads", "any"), "gain": 1, "shift": 0})
            targets = [("gate-" + k[5:], "", "") if k.startswith("gate.") else k.partition(".") for k in g["switches"]]
            at = lambda m, o: {"module": m, **({"output": o} if o else {}), **({} if self.stretched else {"most": regulators.MOST, "ends": True})}
            if g["program"]:
                units.append({"id": i, "module": add(library, "teacher", {"teacher.json": g["program"].compiled(given[i])}), "default": "on", "raw": True})
                for n, x in g["inputs"].items():
                    (delayed if n in g["delayed"] else wiring).append({"from": plain(n), "to": f"{i}.{x}"})
                reads = [f"{i}.gain_{k + 1}" for k in range(len(targets))]
                networks.append({"id": f"states:{i}", "hidden": 0, "reads": reads, "targets": [at(m, o) for m, _, o in targets]})
                weights[f"states:{i}"] = {"reads": reads, "hidden": [], "switches": [{"bias": 0.0, "act": "relu", "w": [], "w_in": [float(k == q) for q in range(len(targets))]} for k in range(len(targets))]}
                continue
            if g["delayed"]:
                units.append({"id": f"before-{i}", "module": passing(library, len(g["delayed"]), self.stretched), "default": "on"})
                delayed += [{"from": plain(n), "to": f"before-{i}.x{k + 1}"} for k, n in enumerate(g["delayed"])]
            reads = [f"before-{i}.y{g['delayed'].index(n) + 1}" if n in g["delayed"] else plain(n) for n in names]
            networks.append({"id": f"regulator_{i}", "hidden": len(order), "reads": reads, "targets": [at(m, o) for m, _, o in targets]})
            row = lambda w, keys: [w.get(k, 0.0) for k in keys]
            hidden, memory = [], any(n["memory"] for n in g["neurons"].values())
            for n in g["neurons"].values():
                b, w, rec = regulators.scaled(n)
                hidden.append({"bias": b, "act": n["activation"], "w": row(w, names), **({"rec": row(rec, order)} if memory else {})})
            switches = []
            for n in g["switches"].values():
                b, w, _ = regulators.scaled(n)
                switches.append({"bias": b, "act": n["activation"], "w": row(w, order), "w_in": row(w, names)})
            weights[f"regulator_{i}"] = {"reads": reads, "hidden": hidden, "switches": switches}
        for port in sorted(evolving or ()):
            if port not in SENSORS:
                raise Refused(f"there is no sensor “{port}”")
            inputs.setdefault(f"s_{port}", {"name": f"s_{port}", "type": SENSORS[port][0], "private": True, "reads": {"source": port, "scale": 1.0, "offset": 0.0}})
        outputs = [o for o in self.outputs if not top or o["name"] in ACTUATORS or o["name"].startswith("msg_out")]
        names = {o["name"] for o in outputs}
        return {
            "format": 2, **scale(self.stretched),
            "inputs": list(inputs.values()),
            "outputs": [{"name": o["name"], "type": kind(o["type"])} for o in outputs],
            "modules": units,
            **({"gains": gains} if evolving is not None else {}),
            "wiring": [w for w in wiring if not w["to"].startswith("out.") or w["to"][4:] in names],
            "delayed_wiring": delayed,
            "regulation": {"networks": networks, "competition": {"rule": "sum"}},
            "weights": {"regulation": weights},
        }

    def run_files(self, values):
        """(the file the engine is given, {library file: content}) to run this controller alone."""
        values = dict(values)
        self.check_values(values)
        library = {}
        if self.kind == "program":
            return self.program.compiled(values), library
        if self.kind == "network":
            missing = [i["name"] for i in self.inputs if not i["reads"] and i["name"] not in values]
            if not any(o["name"] in ACTUATORS for o in self.outputs):
                raise Refused(f"{title(self.name)} has no output that moves the robot (speed, turn...). Use it as a module of an assembly.")
            if missing and self.inputs and len(missing) == len(self.inputs):
                raise Refused(f"say which sensor each input of {title(self.name)} reads")
            return rig(self, library, values), library
        if not any(o["name"] in ("speed", "turn") for o in self.outputs):
            raise Refused(f"{title(self.name)} has no output speed or turn. Use it as a module of another assembly.")
        return self._super(values, library, top=True), library


def rig(network, library, values=None):
    """A network alone in an assembly: its inputs read their sensors, its outputs drive the robot."""
    values = values or {}
    inputs = []
    for i in network.inputs:
        r = i["reads"]
        reads = {"source": r["source"], "scale": float(r.get("scale", 1)), "offset": float(r.get("shift", 0))} if r and i["name"] not in values else {"value": float(values.get(i["name"], i["value"]))}
        inputs.append({"name": i["name"], "type": "any", "reads": reads})
    outs = [o for o in network.outputs if o["name"] in ACTUATORS]
    return {
        "format": 2, **scale(network.stretched), "inputs": inputs, "outputs": [{"name": o["name"], "type": "any"} for o in outs],
        "modules": [{"id": "net", "module": network.build({}, library), "default": "on"}],
        "wiring": [{"from": f"in.{i['name']}", "to": f"net.{i['name']}"} for i in network.inputs] + [{"from": f"net.{o['name']}", "to": f"out.{o['name']}"} for o in outs],
        "delayed_wiring": [], "regulation": {"networks": [], "competition": {"rule": "sum"}},
    }


def scale(stretched=False):
    """What the engine is told of orders: shares of their maximum, limited by the body alone; or, on
    the stretched scale, the atanh of that share, which is then what wires add and multiply."""
    return {} if stretched else {"orders": "share"}


def answer(output, stretched=False):
    """The activation of a network's output when the document says none: one that keeps an order within its range."""
    n = output["name"]
    order = output.get("type") == "motor" or n in ("speed", "turn", "msg", "deposit") or n.startswith("msg_out")
    return output.get("activation") or ("linear" if stretched else "tanh" if order else "sigmoid" if n == "grip" else "linear")


def passing(library, n, stretched=False):
    """A unit that gives back what it receives, exactly: something for a regulator to switch, or for a delay to end at."""
    port = lambda x: [{"name": f"{x}{k + 1}", "type": "any"} for k in range(n)]
    return add(library, "supermodule", {"supermodule.json": {
        "format": 2, **scale(stretched), "inputs": port("x"), "outputs": port("y"), "modules": [], "wiring": [{"from": f"in.x{k + 1}", "to": f"out.y{k + 1}"} for k in range(n)],
        "delayed_wiring": [], "regulation": {"networks": [], "competition": {"rule": "sum"}}, "weights": {"regulation": {}}}})


def add(library, kind, files):
    """Put files in the engine's library under a name made from their content."""
    texts = {k: json.dumps(v, sort_keys=True) for k, v in files.items()}
    name = "c-" + digest(kind + "".join(f"{k}{v}" for k, v in sorted(texts.items())))[:16]
    folder = f"{kind}/{name}"
    if kind == "supermodule":  # the engine reads the weights of switches beside the design
        d = copy.deepcopy(files["supermodule.json"])
        texts = {"supermodule.json": json.dumps({k: v for k, v in d.items() if k != "weights"}), "weights.json": json.dumps(d["weights"])}
    library[f"{folder}/object.json"] = '{"reference": null}'
    library[f"{folder}/v1/version.json"] = '{"n": 1, "parent": null, "status": "draft"}'
    for k, v in texts.items():
        library[f"{folder}/v1/{k}"] = v
    return f"{folder}@v1"


def zero_weights(d):
    """Weights at zero for a network whose design is given, in the engine's layout."""
    n_in, layers, before = len(d["inputs"]), [], len(d["inputs"])
    neuron = lambda act, w, w_in=(): {"bias": 0.0, "act": act, "w": [0.0] * w, **({"w_in": [0.0] * w_in} if w_in else {})}
    for layer in d.get("layers", []):
        layers.append([neuron(layer.get("activation", "tanh"), before) for _ in range(int(layer["neurons"]))])
        before = int(layer["neurons"])
    last = before if d.get("layers") else 0
    out = {"layers": layers, "outputs": [neuron(answer(o, d.get("stretched")), last, n_in) for o in d["outputs"]]}
    if any(x.get("recurrent") for x in d.get("layers", [])):
        out["recurrent"] = [[[0.0] * int(x["neurons"]) for _ in range(int(x["neurons"]))] if x.get("recurrent") else [] for x in d["layers"]]
    return out


def network_text(d):
    return pretty(d) + "\n"
