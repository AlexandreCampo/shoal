"""Everything that can be done, once for the page and for the AI.

Each action is a function with a description and typed arguments. The page calls them over HTTP, an AI over MCP, and
both get the same answers, are held to the same rules, and leave the same trace in the log.
"""

import base64
import inspect
import json
from pathlib import Path

from . import clusters, engine, evolution, experiments, figures, models, training, watch
from .book import SENSE_WORDS, Book
from .controllers import ACTUATORS, SENSE_BUNDLES, SENSORS, title, zero_weights
from .jobs import WORKERS, Jobs
from .workspace import Refused, Workspace, flat, nested, pretty

REFERENCE = Path(__file__).resolve().parents[1] / "reference"
ACTIONS = {}
TEXT, NUMBER, WHOLE, YES, MAP, LIST = ({"type": t} for t in ("string", "number", "integer", "boolean", "object", "array"))
CHOICE = {
    "type": "object", "description": "A document with its values: {path, configuration?, values?}. `configuration` is the name of one of its configurations, `values` replace single parameters ({\"guide.dose\": 0.1} in an assembly).",
    "properties": {"path": TEXT, "configuration": TEXT, "values": MAP, "name": TEXT}, "required": ["path"],
}


def about(schema, text):
    return {**schema, "description": text}


def action(text, /, *, ai=True, **arguments):
    """Declare an action. `ai=False` keeps it to the page."""

    def add(f):
        needed = [n for n, p in inspect.signature(f).parameters.items() if p.default is inspect.Parameter.empty and n not in ("self", "who")]
        ACTIONS[f.__name__] = {"run": f, "ai": ai, "description": text, "schema": {"type": "object", "properties": arguments, "required": needed, "additionalProperties": False}}
        return f

    return add


class Picture:
    """An image in an answer: shown to the AI, sent as text to the page."""

    def __init__(self, data, form="png"):
        self.data, self.form = data, form


class Actions:
    def __init__(self, root):
        self.w = Workspace(root)
        self.book = Book(self.w)
        self.jobs = Jobs(self.book)

    def call(self, name, arguments, who):
        a = ACTIONS.get(name)
        if a is None or (who == "AI" and not a["ai"]):
            raise Refused(f"there is no action {name}")
        arguments = {k: v for k, v in (arguments or {}).items() if v is not None}
        unknown = set(arguments) - set(a["schema"]["properties"])
        if unknown:
            raise Refused(f"{name} takes {', '.join(a['schema']['properties']) or 'nothing'}, not {', '.join(sorted(unknown))}")
        missing = [k for k in a["schema"]["required"] if k not in arguments]
        if missing:
            raise Refused(f"{name} needs {', '.join(missing)}")
        kinds = {"string": str, "number": (int, float), "integer": int, "boolean": bool, "object": dict, "array": list}
        for k, v in arguments.items():
            t = a["schema"]["properties"][k].get("type")
            if t and (not isinstance(v, kinds[t]) or isinstance(v, bool) and t != "boolean"):
                raise Refused(f"{name}: {k} must be of type {t}")
        return a["run"](self, who=who, **arguments)

    # ------------------------------------------------------------------------------------------ documents

    @action("The whole workspace at a glance: every document with its kind and version, folders, running jobs, and what changed lately. Start here.")
    def overview(self, who):
        state, gone = self.w.status()
        docs = {}
        for d, s in state.items():
            kind = self.book.kind(d)
            e = {"path": d, "title": title(d), "kind": kind, **s, "description": self._first_line(d, kind)}
            if kind == "configuration":  # shown with its document
                owner = docs.get(self.w.owner(d))
                if owner:
                    owner.setdefault("configurations", []).append({k: e[k] for k in ("path", "title", "version", "changed", "description")})
                continue
            docs[d] = e
        docs = list(docs.values())
        return {"documents": docs, "folders": self.w.folders(), "removed": gone, "commits": len(self.w.commits()), "jobs": self.jobs.listing(12), "clusters": list(clusters.CLUSTERS), "recent": self.w.recent(12)}

    def _first_line(self, path, kind):
        try:
            text = self.w.read(path)["text"]
            if kind == "program":
                import ast

                text = ast.get_docstring(ast.parse(text)) or ""
            elif kind == "model":
                import re

                m = re.search(r"\\(?:title|section)\*?\{([^}]*)\}", text)
                text = m[1] if m else ""
            else:
                text = json.loads(text).get("description") or ""
        except (ValueError, SyntaxError, AttributeError):
            return ""
        first = text.strip().split("\n")[0]
        return first if len(first) <= 140 else first[:137].rsplit(" ", 1)[0] + "…"

    @action(
        "Read a document: its text, its parameters, inputs, outputs and problems, its configurations, and what uses it. `stamp` must be given back when saving. With `version`, the text of an earlier version.",
        path=TEXT, version=WHOLE,
    )
    def read(self, who, path, version=None):
        if version:
            v = self.w.version_text(path, version)
            return {"path": path, "version": version, "text": v["text"], "settings": v["settings"], "time": v["time"], "message": v["message"], **self.book.describe(path, v["text"], v["settings"])}
        doc = self.w.read(path)
        out = {**doc, "title": title(path), **self.book.describe(path), "used_by": self._users(path)}
        state_of = self.w.status()[0]
        state = state_of.get(path, {})
        out.update(version=state.get("version", 0), changed=state.get("changed", True))
        if out["kind"] not in ("configuration", "experiment", "evolution"):
            out["configurations"] = [{**c, "version": state_of.get(c["path"], {}).get("version", 0), "changed": state_of.get(c["path"], {}).get("changed", True)} for c in self.book.configurations(path)]
        if out["kind"] == "experiment":
            out["results"] = self._progress(path)
            out["running"] = self.jobs.of(path)
        if out["kind"] == "evolution":
            try:
                out["results"] = evolution.progress(self.book, path)
            except (Refused, ValueError, KeyError, TypeError):
                out["results"] = {"done": 0, "wanted": 0, "kept": sum(len(e["runs"]) for e in evolution.stored(self.w, path).values())}
            out["running"] = self.jobs.of(path)
        if out["kind"] == "network":
            out["running"] = self.jobs.of(path)
        return out

    def _users(self, path):
        if not self.w.is_configuration(path):
            return self.w.users_of(path)
        owner, name, out = self.w.owner(path), title(path), []
        for d in self.w.documents("experiments"):
            try:
                v = json.loads(self.w.read(d)["text"])
            except (ValueError, Refused):
                continue
            if any(isinstance(c, dict) and c.get("path") == owner and c.get("configuration") == name for c in [v.get("task"), v.get("controller"), *(v.get("controllers") or [])]):
                out.append(d)
        return out

    def _progress(self, path):
        try:
            return experiments.progress(self.book, path)
        except (Refused, ValueError, KeyError, TypeError):
            return {"done": 0, "wanted": 0, "conditions": 0, "kept": len(experiments.Results(self.w, path).load()["conditions"])}

    @action("Check a text without saving it: what is read from it, and what is wrong with it.", ai=False, path=TEXT, text=TEXT, settings=TEXT)
    def check(self, who, path, text, settings=None):
        self.w.path(path, new=True)
        return self.book.describe(path, text, settings)

    @action(
        "Create a document or replace its whole text. The kind follows from the path: controllers/….py (states in Python), controllers/….network.json, controllers/….assembly.json, tasks/….json (with its fitness functions), "
        "experiments/NAME (its text is experiment.json), models/NAME (its text is LaTeX; `settings` is model.json). Read the reference of that kind first. Give the `stamp` from read when replacing. The answer lists problems found; the text is saved even so.",
        path=TEXT, text=TEXT, settings=about(TEXT, "models only: the JSON with parameters, states and plots"), stamp=TEXT, new=about(YES, "refuse if the document exists"),
    )
    def write(self, who, path, text=None, settings=None, stamp=None, new=False):
        if text is None and settings is None:
            raise Refused("nothing to write")
        if who == "AI" and not new and self.w.path(path, new=True).exists() and not stamp:
            raise Refused(f"{path} exists. Read it first and give its stamp, or choose another name.")
        kind = self.book.kind(path)
        if kind not in ("program", "model") and text is not None:
            try:
                text = pretty(json.loads(text)) + "\n"
            except ValueError:
                pass  # saved as it is; the problem is reported
        if settings is not None:
            settings = pretty(models.settings_of(settings)) + "\n"
        self.w.write(path, text, settings, stamp, who, new)
        out = self.read("page", path)
        return out if who != "AI" else {k: out[k] for k in ("path", "stamp", "kind", "problems", "version")} | ({"conditions": out["info"]["conditions"], "trials": out["info"]["trials"]} if kind == "experiment" and out["info"] else {})

    @action("Replace one passage of a document, which must occur exactly once. `where` is settings to change model.json.", path=TEXT, old=TEXT, new=TEXT, where={"type": "string", "enum": ["text", "settings"]})
    def edit(self, who, path, old, new, where="text"):
        doc = self.w.read(path)
        text = doc[where] or ""
        if text.count(old) != 1:
            raise Refused(f"this passage occurs {text.count(old)} times in {path}")
        return self.write(who, path, **{where: text.replace(old, new)}, stamp=doc["stamp"])

    @action(
        "Save a named configuration of a controller, a task or a model: its values, by parameter. It belongs to the document, whatever its version. In an assembly the values are written in one section for each module; give them as {\"guide\": {\"dose\": 0.1}} or {\"guide.dose\": 0.1}. An existing one is replaced only with `replace`.",
        path=about(TEXT, "the document"), name=TEXT, values=MAP, description=TEXT, replace=YES,
    )
    def configure(self, who, path, name, values, description=None, replace=False):
        if self.book.kind(path) in ("configuration", "experiment", "evolution"):
            raise Refused("controllers, tasks and models have configurations")
        info = self.book.describe(path)
        if not info["info"]:
            raise Refused(f"{title(path)} has a problem: {info['problems'][0]['message']}")
        known = {**info["info"].get("parameters", {}), **{i["name"]: i for i in info["info"].get("inputs", [])}}
        values = flat(values)
        for k, v in values.items():
            if k not in known:
                raise Refused(f"{title(path)} has no parameter “{k}” (it has {', '.join(known) or 'none'})")
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise Refused(f"{k} must be a number")
        c = f"{self.w.configurations_of(path)}/{name}.json"
        there = self.w.path(c, new=True).exists()
        if there and not replace:
            raise Refused(f"{title(path)} has a configuration “{name}” already")
        if description is None:
            description = self.book.configuration(path, name)["description"] if there else ""
        self.w.write(c, pretty({"description": description, "values": nested(values)}) + "\n", who=who)
        return {"configuration": name, "of": path, "path": c}

    @action("Make a folder.", path=TEXT)
    def make_folder(self, who, path):
        self.w.make_folder(path, who)
        return {"path": path}

    @action("Rename or move a document or folder. Documents that name it are updated.", path=TEXT, to=TEXT)
    def move(self, who, path, to):
        updated = self.w.move(path, to, who)
        self.jobs.follow(path, to)
        return {"path": to, "updated": updated}

    @action("Copy a document. The results of an experiment are not copied.", path=TEXT, to=TEXT)
    def copy(self, who, path, to):
        self.w.copy(path, to, who)
        return {"path": to}

    @action("Move a document or folder to the trash. Only when the user asked for it.", path=TEXT)
    def delete(self, who, path):
        users = self._users(path)
        if users and who == "AI":
            raise Refused(f"{path} is used by {', '.join(users)}")
        self.w.delete(path, who)
        return {"trashed": path, "was_used_by": users}

    # ------------------------------------------------------------------------------------------ versions

    @action("Give a version to everything that changed. Only when the user asks for a commit.", message=TEXT)
    def commit(self, who, message=""):
        return self.w.commit(message, who)

    @action("The versions of a document, the latest first.", path=TEXT)
    def history(self, who, path):
        return {"versions": [{k: v for k, v in h.items() if k != "contents"} for h in self.w.history(path)]}

    @action("What changed in a document since a version, line by line.", path=TEXT, version=WHOLE)
    def difference(self, who, path, version):
        return {"difference": self.w.difference(path, version)}

    @action("Bring back an earlier version as the current text. Only when the user asks for it.", path=TEXT, version=WHOLE)
    def restore(self, who, path, version):
        self.w.restore(path, version, who)
        return self.read(who, path)

    @action("The log: who did what, the latest first.", ai=False, count=WHOLE)
    def activity(self, who, count=100):
        return {"entries": self.w.recent(min(count, 500))}

    @action("All commits, the latest first.", ai=False)
    def commits(self, who):
        return {"commits": [{k: c[k] for k in ("n", "time", "who", "message")} for c in reversed(self.w.commits())]}

    # ------------------------------------------------------------------------------------------ reference

    @action("How to write things. Topics: controllers (states in Python), networks and assemblies, tasks (scenarios and measures), experiments (batches and figures), models (LaTeX), simulator (every option of the simulator; long).", topic={"type": "string", "enum": ["controllers", "networks and assemblies", "tasks", "experiments", "models", "simulator"]})
    def reference(self, who, topic):
        p = REFERENCE / f"{topic}.md"
        if not p.exists():
            raise Refused("there is no such topic")
        out = {"topic": topic, "text": p.read_text()}
        if topic == "networks and assemblies":
            out["sensors"] = {k: f"{t}: {a}" + (f" (needs {s})" if s else "") for k, (t, s, a) in SENSORS.items()}
            out["actuators"] = {k: t for k, (t, _) in ACTUATORS.items()}
            out["wire_types"] = self.book.wire_types()
        return out

    @action("A task that suits a controller, or a controller that suits a task: the nearest folder first, then the fewest senses to spare.", ai=False, path=TEXT)
    def partner(self, who, path):
        mine = self.book.describe(path)["info"]
        if not mine:
            return {"path": None}
        is_task = self.w.section(path) == "tasks"
        found = []
        for d in self.w.documents("controllers" if is_task else "tasks"):
            info = None if self.w.is_configuration(d) else self.book.describe(d)["info"]
            if not info or (is_task and ("content" in info and not info.get("modules") and not info.get("trained") or info["inputs"] and not info.get("trained"))):
                continue
            needs, gives = (info["senses"], mine["senses"]) if is_task else (mine["senses"], info["senses"])
            if set(needs) <= set(gives):
                near = d.split("/")[1:-1] == path.split("/")[1:-1]
                found.append((not near, title(d) != title(path), len(set(gives) - set(needs)), d))
        return {"path": min(found)[-1] if found else None}

    @action("Sensors, orders and wire types, for the canvas.", ai=False)
    def palette(self, who):
        family = {k: SENSE_WORDS.get(s, s) if s else "always there" for k, (t, s, a) in SENSORS.items()}
        return {"sensors": {k: f"{t}: {a}" for k, (t, s, a) in SENSORS.items()}, "families": family, "bundles": [{"name": n, "members": m, "about": a} for n, (m, a) in SENSE_BUNDLES.items()], "wire_types": self.book.wire_types()}

    @action("Define the types of wires: {name: {about, colour, accepts: [names of types that may be wired to it]}}. Give all of them.", types=MAP)
    def set_wire_types(self, who, types):
        self.book.set_wire_types(types, who)
        return {"wire_types": types}

    @action("Weights at zero for the structure of a network.", ai=False, path=TEXT)
    def blank_weights(self, who, path):
        return {"weights": zero_weights(self.book.controller(path).content)}

    # ------------------------------------------------------------------------------------------ one trial

    @action("Run one trial and look at it. Returns the measures, how the robots moved, the time spent in each state, and a picture of six moments. Nothing is saved in an experiment.", controller=CHOICE, task=CHOICE, seed=WHOLE, noise={"type": "string", "enum": list(experiments.NOISE)})
    def try_out(self, who, controller, task, seed=1, noise="standard"):
        r = watch.record(self.book, controller, task, seed, noise)
        return {**watch.account(r), "picture": Picture(watch.picture(r))}

    @action("The recording of one trial, for the replay.", ai=False, controller=CHOICE, task=CHOICE, seed=WHOLE, noise=TEXT)
    def replay(self, who, controller, task, seed=1, noise="standard"):
        return watch.record(self.book, controller, task, seed, noise)

    @action("A task with these values as the simulator sees it, for its drawing.", ai=False, task=CHOICE)
    def scene(self, who, task):
        t, values = self.book.chosen(task, self.book.task)
        sc = self.book.scenario(t, values)
        return {"scenario": sc, "measures": self.book.measures(sc)}

    # ------------------------------------------------------------------------------------------ batches

    @action(
        "Run every trial that is missing in an experiment, or every missing run of an evolution. `place`: auto (the default: here if it takes seconds, otherwise the least busy cluster), here, or a cluster's name. Returns the job; follow it with `job`.",
        path=TEXT, place=TEXT, confirmed=about(YES, "page only: the user accepts a long run on this computer"),
    )
    def run(self, who, path, place="auto", confirmed=False):
        go = evolution.start if self.book.kind(path) == "evolution" else type(self.jobs).start_batch
        return go(self.jobs, path, place, who, confirmed and who != "AI")

    @action("How a job is doing. With `wait`, wait up to that many seconds (at most 50) for its end.", id=TEXT, wait=NUMBER)
    def job(self, who, id, wait=0):
        j = self.jobs.wait_for(id, min(50, wait)) if wait else self.jobs.public(self.jobs.get(id))
        if j["kind"] == "training":
            j["rounds"] = training.lines(self.jobs, id)
        return j

    @action("Stop a job. What is done is kept.", id=TEXT)
    def stop(self, who, id):
        return self.jobs.stop(id, who)

    @action("The clusters: which are connected, how busy they are, and how the user can open a connection. Only the user can open one.", fresh=YES)
    def cluster_status(self, who, fresh=False):
        return {"here": {"cores": engine.CORES, "used_for_trials": WORKERS}, "clusters": clusters.all_status(5 if fresh else 60), "jobs": self.jobs.listing(20)}

    @action("The results of an evolution: for each run the successes of the evolved controller on new trials, beside the controller as it was, case by case. The results of an experiment: for each condition n, mean, SD, median, 95% interval, and p, a Mann-Whitney test against the first controller at the same settings (or the first row when there is one controller). A measure can be a formula, such as 'Items from source 1' / 'Items' with names in quotes.", path=TEXT, measures=about(LIST, "names or formulas; all measures by default"))
    def results(self, who, path, measures=None):
        if self.book.kind(path) == "evolution":
            return evolution.results(self.book, path, evolution.live(self.jobs, path))
        t = experiments.table(self.book, path, measures)
        return {**t, "progress": self._progress(path)}

    @action("Test the difference between controllers, or between values of a varied parameter, at the same settings of everything else: means, SD, difference with its 95% interval, Mann-Whitney p, and p corrected for the number of pairs.", path=TEXT, measure=about(TEXT, "a measure or a formula"), by=about(TEXT, "controller (default) or a varied parameter such as task.robots"))
    def compare(self, who, path, measure, by="controller"):
        return experiments.compare(self.book, path, measure, by)

    @action(
        "Draw a figure of an experiment or a model and look at it. With `save`, it stays in the document and is redrawn when results change. See the reference on experiments or models for `figure`.",
        path=TEXT, figure=MAP, save=YES, form={"type": "string", "enum": ["png", "svg", "pdf"]}, values=about(MAP, "models: parameter values to use in place of the saved ones"), text=TEXT, settings=TEXT,
    )
    def plot(self, who, path, figure, save=False, form=None, values=None, text=None, settings=None):
        form = "png" if who == "AI" else form or "svg"
        if self.w.section(path) == "models":
            model = models.Model(text, models.settings_of(settings)) if text is not None else None
            f = figures.of_model(self.book, path, figure, values, form, model)
        elif self.book.kind(path) == "evolution":
            f = figures.of_evolution(self.book, path, figure, form, evolution.live(self.jobs, path))
        elif self.w.section(path) == "experiments":
            f = figures.of_experiment(self.book, path, figure, form)
        else:
            raise Refused("only experiments and models have figures")
        if save:
            self._keep_figure(path, {k: v for k, v in f["spec"].items() if v is not None}, who)
        rows = f["rows"] if who != "AI" or len(f["rows"]) <= 60 else f["rows"][:: len(f["rows"]) // 60 + 1]
        return {"picture": Picture(f["image"], form), "caption": f["caption"], "title": f["title"], "columns": f["columns"], "rows": rows, "saved": bool(save), "spec": f["spec"], **({} if who == "AI" else {"axes": f["axes"]})}

    def _keep_figure(self, path, spec, who):
        doc = self.w.read(path)
        where = "settings" if self.w.section(path) == "models" else "text"
        d = json.loads(doc[where] or "{}")
        plots = d.setdefault("plots", [])
        same = [i for i, p in enumerate(plots) if spec.get("title") and p.get("title") == spec["title"]]
        if same:
            plots[same[0]] = spec
        elif spec not in plots:
            plots.append(spec)
        self.w.write(path, **{where: pretty(d) + "\n"}, stamp=doc["stamp"], who=who)

    # ------------------------------------------------------------------------------------------ models

    @action(
        "Compute with a model. what: value (of `y`, a quantity or a LaTeX formula), steady (steady states and their stability), same (whether formulas `y` and `other` agree, tested with random values), "
        "fit (choose `parameters` so that `y` against `x` matches the means of `measure` in `experiment`, whose varied parameter is `experiment_x`).",
        path=TEXT, what={"type": "string", "enum": ["value", "steady", "same", "fit"]}, y=TEXT, other=TEXT, x=TEXT, values=MAP, parameters=LIST, experiment=TEXT, experiment_x=TEXT, measure=TEXT, controller=about(TEXT, "fit: label of the controller, when there are several"),
    )
    def compute(self, who, path, what, y=None, other=None, x=None, values=None, parameters=None, experiment=None, experiment_x=None, measure=None, controller=None):
        m = models.load(self.book, path)
        if what == "steady":
            return {"steady_states": m.steady(values or {})}
        if not y:
            raise Refused("say which quantity (y)")
        if what == "value":
            return {"y": y, "value": m.at(y, values or {})}
        if what == "same":
            return m.same(y, other or "")
        t = experiments.table(self.book, experiment or "", [measure] if measure else None)
        measure = t["measures"][0]
        name = experiment_x or (t["varied"][0] if t["varied"] else None)
        pts = [(r["settings"].get(name), r["measures"][measure]) for r in t["rows"] if (not controller or r["controller"] == controller) and r["measures"][measure]["n"] and r["settings"].get(name) is not None]
        if not pts:
            raise Refused("the experiment has no results to fit")
        out = m.fit(y, x or name.split(".", 1)[1], [p for p, _ in pts], [q["mean"] for _, q in pts], parameters or [], values)
        return {**out, "measure": measure, "against": name, "n_per_point": sorted({q["n"] for _, q in pts})}

    # ------------------------------------------------------------------------------------------ fitness and evolution

    @action(
        "Try a controller on a fitness function of a task: for each case the mean, SD and how many trials have enough, and the share of successes. Use it to check a fitness function on controllers known to be good and bad before evolving. Runs here, within a minute.",
        controller=CHOICE, task=CHOICE, fitness=TEXT, trials=WHOLE,
    )
    def score(self, who, controller, task, fitness, trials=30):
        return evolution.score(self.book, controller, task, fitness, max(3, min(200, trials)))

    @action("Rename a fitness function of a task; the evolutions that use it follow.", path=TEXT, name=TEXT, to=TEXT)
    def rename_fitness(self, who, path, name, to):
        return evolution.rename_fitness(self.book, path, name, to, who)

    @action("What can evolve in a controller: weights of networks, parameters with their ranges, wiring, switches.", controller=CHOICE)
    def evolvable(self, who, controller):
        c, values = self.book.chosen(controller, self.book.controller)
        return evolution.choices(self.book, c, values)

    @action("One trial of an evolved controller, before it is kept.", ai=False, path=TEXT, run=WHOLE, seed=WHOLE, task=CHOICE)
    def replay_evolved(self, who, path, run, seed=1001, task=None):
        r = evolution.evolved(self.book, path, run)
        d = json.loads(self.w.read(path)["text"])
        return watch.record(evolution.overlay(self.book, r["documents"]), {"path": r["controller"], "values": r["values"]}, task or d["task"], seed)

    @action(
        "Keep an evolved controller under a new name. When only parameters evolved it becomes a configuration of the controller, otherwise new documents beside it.",
        path=TEXT, run=WHOLE, name=TEXT,
    )
    def keep_evolved(self, who, path, run, name):
        return evolution.keep(self.book, path, run, name, who)

    # ------------------------------------------------------------------------------------------ networks

    @action(
        "Distil: train a neural network to do what another controller does on a task. options: rounds (8), trials (10 per round), epochs (20), rate (0.003), seed, start (scratch or current). The weights are written into the network when the job ends.",
        network=TEXT, teacher=CHOICE, task=CHOICE, options=MAP, place=TEXT, confirmed=YES,
    )
    def distil(self, who, network, teacher, task, options=None, place="auto", confirmed=False):
        return training.start(self.jobs, network, teacher, task, options, place, who, confirmed and who != "AI")


def for_page(value):
    """An answer as JSON: images become text."""
    if isinstance(value, Picture):
        return value.data if isinstance(value.data, str) else base64.b64encode(value.data).decode()
    if isinstance(value, dict):
        return {k: for_page(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [for_page(v) for v in value]
    if isinstance(value, float) and value != value:
        return None
    if hasattr(value, "item"):
        return for_page(value.item())
    return value
