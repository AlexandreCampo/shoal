"""Reads documents of every kind: checks them, and gives their parameters to the page, the AI and the runs."""

import json
import re

from . import language
from .controllers import WIRE_TYPES, Controller, parse_json, title
from .evolution import check_fitness
from .formula import fill
from .workspace import Refused, digest, flat, pretty

SENSE_WORDS = {
    "proximity": "proximity sensors", "pheromone": "pheromone", "light": "light level", "light_direction": "direction of the lamp", "ground": "floor sensor",
    "gripper": "food carried", "neighbours": "neighbours", "neighbour_headings": "headings of neighbours", "messages": "messages", "led": "LED", "compass": "compass",
    "odometry": "wheel measurements", "fields": "fields", "objects": "objects", "load": "load", "energy": "battery", "identity": "own number",
}


REAL = {
    "friction": {"value": 0.4, "about": "Friction between robots that touch", "low": 0, "high": 2, "always": True},
    "wheel_difference": {"value": 0.01, "about": "Difference between the two wheels of a robot, SD", "low": 0, "high": 0.05, "always": True},
}


class Book:
    def __init__(self, workspace):
        self.w = workspace

    # ------------------------------------------------------------------------------------------ kinds

    def kind(self, name, text=None):
        if self.w.is_configuration(name):
            return "configuration"
        s = self.w.section(name)
        if s == "experiments":
            try:
                return "evolution" if json.loads(self.text(name) if text is None else text).get("kind") == "evolution" else "experiment"
            except (ValueError, AttributeError, Refused):
                return "experiment"
        if s == "controllers":
            return "network" if name.endswith(".network.json") else "assembly" if name.endswith(".assembly.json") else "program"
        return s[:-1]

    def text(self, name):
        if not self.w.is_document(name):
            raise Refused(f"{name} is a folder, not a document")
        return self.w.read(name)["text"]

    def controller(self, name, chain=(), text=None):
        if not isinstance(name, str) or not name.startswith("controllers/"):
            raise Refused(f"“{name}” is not a controller")
        return Controller(self, name, self.text(name) if text is None else text, chain)

    def wire_types(self):
        p = self.w.root / "wire types.json"
        return parse_json(p.read_text(), "wire types.json") if p.exists() else dict(WIRE_TYPES)

    def set_wire_types(self, types, who):
        for n, d in types.items():
            if not n.isidentifier() or n != n.lower() or not isinstance(d, dict) or not re.fullmatch(r"#[0-9a-fA-F]{6}", d.get("colour", "")):
                raise Refused(f"type “{n}” needs a name in lowercase and a colour such as #1f6f8b")
            if any(a not in types for a in d.get("accepts", [])):
                raise Refused(f"type “{n}” accepts a type that does not exist")
        for n in WIRE_TYPES:
            if n not in types:
                raise Refused(f"the type {n} is used by the robot and stays")
        (self.w.root / "wire types.json").write_text(pretty(types) + "\n")
        self.w.log(who, "changed", "", "wire types")

    def task(self, name, text=None):
        text = self.text(name) if text is None else text
        d = parse_json(text, name)
        if not isinstance(d.get("scenario"), dict):
            raise Refused(f"{name}: a task has a “scenario”")
        for k, p in (d.get("parameters") or {}).items():
            if not k.isidentifier() or not isinstance(p, dict) or not isinstance(p.get("value"), (int, float)):
                raise Refused(f"{name}: parameter “{k}” needs a simple name and a value")
        parameters = dict(d.get("parameters") or {})
        own, sc = set(), d["scenario"]
        for k, p in REAL.items():  # what is true of real robots can be set in every task, also when the task does not say so
            said = "friction" in (sc.get("robots") or {}) if k == "friction" else "noise" in sc
            if k not in parameters and not said:
                parameters[k] = dict(p)
                own.add(k)
        return {"name": name, "description": d.get("description", ""), "parameters": parameters, "added": own, "fitness": d.get("fitness") or {}, "scenario": sc, "sources": {name: digest(text)}}

    def scenario(self, task, values):
        """The scenario of a task with these parameter values, as the simulator reads it."""
        for k, v in values.items():
            if k not in task["parameters"]:
                raise Refused(f"{title(task['name'])} has no parameter “{k}” (it has {', '.join(task['parameters']) or 'none'})")
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise Refused(f"{k} must be a number")
        names = {k: values.get(k, p["value"]) for k, p in task["parameters"].items()}
        try:
            sc = fill(task["scenario"], names)
        except ValueError as e:
            raise Refused(f"{title(task['name'])}: {e}") from None
        n = (sc.get("robots") or {}).get("n")
        if isinstance(n, float):
            sc["robots"]["n"] = round(n)
        sc.setdefault("name", title(task["name"]))
        # written out even when it is the simulator's own default, so that a result says it
        w = names.get("wheel_difference", REAL["wheel_difference"]["value"]) if "wheel_difference" in task.get("added", ()) else REAL["wheel_difference"]["value"]
        for level, bias in (("standard", w), ("hard", 2 * w)):
            sc.setdefault("noise", {}).setdefault(level, {}).setdefault("wheel_bias", bias)
        sc.setdefault("robots", {}).setdefault("friction", names["friction"] if "friction" in task.get("added", ()) else REAL["friction"]["value"])
        return sc

    def configuration(self, document, name):
        """A configuration of a document, with its values as {"module.name": x}."""
        name = name.rsplit("/", 1)[-1].removesuffix(".json") if isinstance(name, str) else ""
        path = f"{self.w.configurations_of(document)}/{name}.json"
        if not name or not self.w.path(path, new=True).is_file():
            known = ", ".join(c["name"] for c in self.configurations(document)) or "none"
            raise Refused(f"{title(document)} has no configuration “{name}” (it has {known})")
        text = self.w.read(path)["text"]
        d = parse_json(text, name)
        if not isinstance(d.get("values"), dict):
            raise Refused(f"configuration {name}: “values” is missing")
        values = flat(d["values"])
        for k, v in values.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise Refused(f"configuration {name}: {k} must be a number")
        return {"name": name, "path": path, "description": d.get("description", ""), "values": values, "fingerprint": digest(text)}

    def configurations(self, document):
        out, folder = [], self.w.root / self.w.configurations_of(document)
        for p in sorted(folder.glob("*.json"), key=lambda p: p.name.lower()) if folder.is_dir() else []:
            try:
                d = self.configuration(document, p.stem)
            except Refused:
                continue
            out.append({k: d[k] for k in ("name", "path", "description", "values")})
        return out

    def chosen(self, choice, load):
        """A document with the values of its configuration, then the values changed by hand. Returns (document, values).

        A configuration belongs to the document whatever its version: a value whose parameter is gone is left out."""
        doc = load(choice.get("path"))
        known, sources = (doc["parameters"], doc["sources"]) if isinstance(doc, dict) else ({**doc.parameters, **{i["name"]: i for i in doc.inputs}}, doc.sources)
        values = {}
        if choice.get("configuration"):
            c = self.configuration(choice["path"], choice["configuration"])
            values.update({k: v for k, v in c["values"].items() if k in known})
            sources[c["path"]] = c["fingerprint"]
        values.update(choice.get("values") or {})
        return doc, values

    def measures(self, scenario):
        return [m.get("label") or m["name"] for m in scenario.get("measures", [])]

    def missing_senses(self, controller, scenario):
        given = set(scenario.get("senses", []))
        return [SENSE_WORDS.get(s, s) for s in controller.senses if s not in given]

    def keep_sources(self, sources):
        """Store the texts of the documents something is run from, so that a result can always show them."""
        for name in sources:
            self.w.keep(self.w.read(name)["text"])

    # ------------------------------------------------------------------------------------------ what the page shows

    def describe(self, name, text=None, settings=None):
        """Everything read from a document, or what is wrong in it: {info, problems: [{message, line}]}."""
        kind = self.kind(name, text)
        try:
            return {"kind": kind, "info": getattr(self, f"_about_{kind}")(name, text, settings), "problems": []}
        except language.ProgramError as e:
            where = getattr(e, "document", name)
            return {"kind": kind, "info": None, "problems": [{"message": str(e) if where == name else f"{where}: {e}", "line": e.line if where == name else None}]}
        except (Refused, KeyError, TypeError, ValueError) as e:
            message = f"“{e.args[0]}” is missing" if isinstance(e, KeyError) else str(e)
            return {"kind": kind, "info": None, "problems": [{"message": message, "line": None}]}

    def _about_program(self, name, text, settings):
        c = self.controller(name, text=text)
        out = {
            "description": c.description, "parameters": c.parameters, "inputs": c.inputs, "outputs": c.outputs, "states": c.states, "transitions": c.transitions,
            "senses": c.senses, "uses": c.uses, "state_outputs": c.state_outputs,
        }
        if c.kind == "program":
            out["variables"] = [k for k in c.program.engine["variables"] if not k.endswith("__")]
            out["machines"] = c.program.machines
        else:
            out["content"] = c.content
        if c.kind == "network":
            n = [len(c.inputs), *(int(x["neurons"]) for x in c.content.get("layers", [])), len(c.outputs)]
            out["weights"], out["trained"] = count_weights(c.content), c.trained
            out["sizes"] = n
        if c.kind == "assembly":
            out["modules"] = {
                i: {"controller": p["controller"].name, "title": title(p["controller"].name), "kind": p["controller"].kind, "description": p["controller"].description, "inputs": p["controller"].inputs,
                    "outputs": p["controller"].outputs, "state_outputs": p["controller"].state_outputs, "parameters": p["controller"].parameters, "values": p["values"], "configurations": self.configurations(p["controller"].name)}
                for i, p in c.modules.items()
            }
            out["wire_types"] = self.wire_types()
        return out

    _about_network = _about_assembly = _about_program

    def _about_task(self, name, text, settings):
        t = self.task(name, text)
        sc = self.scenario(t, {})
        names = [c["name"] for c in self.configurations(name)] if self.w.path(name, new=True).exists() else []
        for f, v in t["fitness"].items():
            check_fitness(f, v, self.measures(sc), names)
        return {"description": t["description"], "parameters": t["parameters"], "fitness": t["fitness"], "scenario": sc, "measures": self.measures(sc), "senses": sc.get("senses", [])}

    def _about_configuration(self, name, text, settings):
        d = parse_json(self.text(name) if text is None else text, name)
        owner = self.w.owner(name)
        info = self.describe(owner)["info"] if owner else None
        values = flat(d.get("values") or {})
        known = {**info.get("parameters", {}), **{i["name"]: i for i in info.get("inputs", [])}} if info else {}
        return {"description": d.get("description", ""), "for": owner, "values": values, "unused": [k for k in values if info and k not in known]}

    def _about_experiment(self, name, text, settings):
        from .experiments import plan

        d = parse_json(self.text(name) if text is None else text, name)
        p = plan(self, d)
        return {"content": d, "conditions": len(p["conditions"]), "trials": sum(p["trials"] for _ in p["conditions"]), "measures": p["measures"], "varied": p["varied"], "labels": p["labels"], "parameters": p["parameters"], "cost": p["cost"]}

    def _about_evolution(self, name, text, settings):
        from . import evolution

        return evolution.describe(self, parse_json(self.text(name) if text is None else text, name))

    def _about_model(self, name, text, settings):
        from . import models

        doc = self.w.read(name) if text is None or settings is None else {}
        return models.describe(text if text is not None else doc["text"], settings if settings is not None else doc["settings"])


def count_weights(d):
    n, before = 0, len(d["inputs"])
    for x in d.get("layers", []):
        k = int(x["neurons"])
        n += k * (1 + before + (k if x.get("recurrent") else 0))
        before = k
    return n + len(d["outputs"]) * (1 + len(d["inputs"]) + (before if d.get("layers") else 0))


def dumps(v):
    return json.dumps(v, ensure_ascii=False)
