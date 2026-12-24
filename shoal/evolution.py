"""Evolution of controllers by lexicase selection, towards a fitness function of a task.

A fitness function belongs to a task. It is a list of cases: a measure, whether more or less of it is better, and, if
wanted, how much is enough. Selection never adds the cases up: parents are chosen by one case on one trial after the
other, in a random order (epsilon-lexicase), so that a controller good at one thing that others neglect survives.
A trial is a success when every case has enough.

What evolves is chosen in the experiment: weights of networks, parameters of programs within a range, wires, and the
gains of switches. Each independent run gives one evolved controller, tested on trials it never saw, beside the
controller as it was. Keeping one writes a configuration (parameters only) or new documents.
"""

import copy
import json
import re
import time

from . import engine, regulators
from .controllers import ACTUATORS, rig, scale, title
from .workspace import LOCK, Refused, digest, flat, nested, pretty

DEFAULTS = {"population": 60, "generations": 50, "trials": 5, "runs": 4, "test_trials": 30, "seed": 1, "start": "current"}
LIMITS = {"population": (4, 2000), "generations": (1, 5000), "trials": (1, 200), "runs": (1, 100), "test_trials": (5, 500), "seed": (1, 10**6)}
NAME = re.compile(r"[^\W_][\w .,()+=-]{0,79}")


# ---------------------------------------------------------------------------------------------- fitness functions


def check_fitness(name, f, measures, configurations=()):
    """Refuse a fitness function that cannot be used, saying why."""
    if not NAME.fullmatch(name):
        raise Refused(f"“{name}” cannot name a fitness function")
    cases = f.get("cases") if isinstance(f, dict) else None
    if not cases or not isinstance(cases, list):
        raise Refused(f"fitness “{name}” needs at least one case")
    for c in cases:
        if not isinstance(c, dict) or c.get("measure") not in measures:
            raise Refused(f"fitness “{name}”: “{(c or {}).get('measure') if isinstance(c, dict) else c}” is not a measure of the task (it has {'; '.join(measures) or 'none'})")
        if c.get("aim", "max") not in ("max", "min"):
            raise Refused(f"fitness “{name}”: the aim is max or min")
        if c.get("enough") is not None and (isinstance(c["enough"], bool) or not isinstance(c["enough"], (int, float))):
            raise Refused(f"fitness “{name}”: “enough” is a number")
    for k in f.get("conditions") or []:
        if k and k not in configurations:
            raise Refused(f"fitness “{name}”: the task has no configuration “{k}”")


def met(case, value):
    """Whether a case has enough on a trial. A case without “enough” is always met: it only ranks."""
    e = case.get("enough")
    return True if e is None else value >= e if case.get("aim", "max") == "max" else value <= e


def success(f, row):
    """1 when every case of a fitness function is met by these measures, else 0."""
    return float(all(met(c, row[c["measure"]]) for c in f["cases"]))


def words(c):
    more = c.get("aim", "max") == "max"
    return f"{c['measure']}: {'as much' if more else 'as little'} as possible" if c.get("enough") is None else f"{c['measure']}: {'at least' if more else 'at most'} {c['enough']:g}"


def scored(scenario, f):
    """The scenario measured by the cases alone, and the cases as the engine reads them (called c0, c1...)."""
    known = {m.get("label") or m["name"]: m for m in scenario.get("measures", [])}
    measures, cases = [], []
    for k, c in enumerate(f["cases"]):
        m = {x: v for x, v in known[c["measure"]].items() if x not in ("min", "max", "label", "optimize_mean")}
        more, e = c.get("aim", "max") == "max", c.get("enough")
        m["label"] = f"c{k}"
        case = {"label": m["label"], "aim": "max" if more else "min"}
        if e is not None:
            m["min" if more else "max"] = case["min" if more else "max"] = e
        elif len(f["cases"]) == 1:
            m["optimize_mean"] = True  # one open aim: the mean over the trials ranks
        measures.append(m)
        cases.append(case)
    return {**scenario, "measures": measures}, cases


def conditions(book, task_choice, f):
    """The versions of the task a controller is judged on: [(name, scenario)]."""
    out = []
    for k in f.get("conditions") or [task_choice.get("configuration") or ""]:
        t, values = book.chosen({**task_choice, "configuration": k or None}, book.task)
        out.append((k or "default values", book.scenario(t, values)))
    return out


def score(book, controller, task, name, trials=30, first_seed=2001):
    """Try a controller on a fitness function: for each condition and case, n, mean, SD and how often it has enough."""
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    from .experiments import SECONDS_PER_STEP, summary

    t, _ = book.chosen(task, book.task)
    f = the_fitness(t, name)
    c, values = book.chosen(controller, book.controller)
    top, library = c.run_files(values)
    sets = conditions(book, task, f)
    for _n, sc in sets:
        missing = book.missing_senses(c, sc)
        if missing:
            raise Refused(f"{title(c.name)} uses {', '.join(missing)}, which the task does not give")
    cost = sum(sc["robots"]["n"] * sc["duration"] / sc.get("dt", 0.1) for _, sc in sets) * trials * SECONDS_PER_STEP / engine.CORES * 1.5
    if cost > 60:
        raise Refused(f"this takes about {cost / 60:.0f} minutes; make an experiment of it, with “Success: {name}” as its measure")

    def one(s):
        with tempfile.TemporaryDirectory(prefix="shoal-") as tmp:
            return engine.run(tmp, top, library, scored(s[1], f)[0], f"{first_seed}-{first_seed + trials - 1}", jobs=max(1, engine.CORES // len(sets)))["runs"]

    with ThreadPoolExecutor(len(sets)) as pool:
        found = list(pool.map(one, sets))
    out = []
    for (n, _sc), runs in zip(sets, found):
        rows = []
        for k, case in enumerate(f["cases"]):
            v = [r["values"][f"c{k}"] for r in runs]
            rows.append({"case": words(case), **{q: summary(v)[q] for q in ("n", "mean", "sd")}, "enough": sum(met(case, x) for x in v) if case.get("enough") is not None else None})
        out.append({"condition": n, "trials": trials, "successes": sum(all(met(case, r["values"][f"c{k}"]) for k, case in enumerate(f["cases"])) for r in runs), "cases": rows})
    return {"fitness": name, "controller": c.name, "conditions": out}


def the_fitness(task, name):
    if name not in task["fitness"]:
        raise Refused(f"{title(task['name'])} has no fitness function “{name}” (it has {', '.join(task['fitness']) or 'none; write one in the task'})")
    return task["fitness"][name]


# ---------------------------------------------------------------------------------------------- what evolves


def networks_in(c):
    """The networks whose weights can evolve: the controller itself, or modules of an assembly."""
    if c.kind == "network":
        return [""]
    return [i for i, m in c.modules.items() if m["controller"].kind == "network"] if c.kind == "assembly" else []


def is_setting(c, path):
    """Whether a name is a parameter of a program (True), an unwired input of a module (False), or neither (None)."""
    if c.kind == "program":
        return True if path in c.parameters else False if path in {i["name"] for i in c.inputs} else None
    if c.kind == "assembly":
        i, _, rest = path.partition(".")
        if i in c.modules:
            inside = c.modules[i]["controller"]
            r = is_setting(inside, rest) if inside.kind != "network" else (False if path in c.parameters else None)
            return None if r is False and inside.kind == "assembly" else r if path in c.parameters else None
        if path in c.parameters:  # of a regulator that is a state machine
            return True
    return None


def target(c, values, library, evolve):
    """The controller as an assembly for the engine, and what is free in it: (design, free, ranges)."""
    free, ranges, constants = [], {}, {}
    for path, r in (evolve.get("parameters") or {}).items():
        if not (isinstance(r, list) and len(r) == 2 and all(isinstance(x, (int, float)) for x in r) and r[0] < r[1]):
            raise Refused(f"give the range of {path} as [low, high]")
        kind = is_setting(c, path)
        if kind is None:
            raise Refused(f"{path} cannot evolve (possible: {', '.join(p for p in [*c.parameters, *(i['name'] for i in c.inputs if c.kind == 'program')] if is_setting(c, p) is not None) or 'none'})")
        full = path if c.kind == "assembly" else f"program.{path}"
        if kind:
            ranges[full] = [float(x) for x in r]
            free.append(f"parameter:{full}")
        else:
            constants["k_" + full.replace(".", "_", 1)] = [float(x) for x in r]
    if c.kind == "network":
        top = rig(c, library, values)
        if evolve.get("weights"):
            free.append("weights:net")
    elif c.kind == "program":
        if c.program.messages:
            raise Refused("a controller that broadcasts named messages cannot evolve; send with `msg` instead")
        outs = [o for o in c.outputs if o["name"] in ACTUATORS]
        inputs = [{"name": f"k_program_{i['name']}", "type": "constant", "reads": {"value": float(values.get(i["name"], i["value"]))}} for i in c.inputs]
        top = {
            "format": 2, **scale(), "inputs": inputs, "outputs": [{"name": o["name"], "type": o["type"]} for o in outs], "modules": [{"id": "program", "module": c.build({k: v for k, v in values.items() if k in c.parameters}, library), "default": "on"}],
            "wiring": [{"from": f"in.k_program_{i['name']}", "to": f"program.{i['name']}"} for i in c.inputs] + [{"from": f"program.{o['name']}", "to": f"out.{o['name']}"} for o in outs],
            "delayed_wiring": [], "regulation": {"networks": [], "competition": {"rule": "sum"}},
        }
    else:
        top = c._super(values, library, top=True, evolving=set(evolve.get("senses") or []) if evolve.get("wiring") else None)
        chosen = networks_in(c) if evolve.get("weights") is True else list(evolve.get("weights") or [])
        for i in chosen:
            if i not in networks_in(c):
                raise Refused(f"{i} is not a network of this assembly")
            free.append(f"weights:{i}")
        if evolve.get("wiring"):
            free.append("wiring")
        if evolve.get("switches"):
            if all(n["id"].startswith("states:") for n in top["regulation"]["networks"]):
                raise Refused("no weight decides which modules act: add a regulator that is a network, or wire something to a switch. The numbers of a state machine evolve as parameters")
            free.append("regulation")
    for name, r in constants.items():
        i = next((i for i in top["inputs"] if i["name"] == name), None)
        if i is None:
            raise Refused(f"{name[2:]} cannot evolve: it is wired")
        i["reads"] = {"value": min(max(i["reads"]["value"], r[0]), r[1]), "range": r}
        free.append(f"constant:{name}")
    if not free:
        raise Refused("choose what may change")
    return top, free, ranges


def plan(book, d):
    """Everything the engine needs for an evolution, or a reason why it cannot be done."""
    from .experiments import SECONDS_PER_STEP

    if not (d.get("task") or {}).get("path"):
        raise Refused("choose a task")
    if not (d.get("controller") or {}).get("path"):
        raise Refused("choose a controller to evolve")
    o = {k: d.get(k) if d.get(k) is not None else v for k, v in DEFAULTS.items()}
    for k, (lo, hi) in LIMITS.items():
        if isinstance(o[k], bool) or not isinstance(o[k], (int, float)) or not lo <= o[k] <= hi:
            raise Refused(f"{k.replace('_', ' ')} goes from {lo} to {hi:,}")
        o[k] = int(o[k])
    t, _ = book.chosen(d["task"], book.task)
    f = the_fitness(t, d.get("fitness") or "")
    c, values = book.chosen(d["controller"], book.controller)
    sets = conditions(book, d["task"], f)
    check_fitness(d["fitness"], f, book.measures(sets[0][1]), [x["name"] for x in book.configurations(t["name"])])
    for _n, sc in sets:
        missing = book.missing_senses(c, sc)
        if missing:
            raise Refused(f"{title(c.name)} uses {', '.join(missing)}, which the task does not give")
    library = {}
    top, free, ranges = target(c, values, library, d.get("evolve") or {})
    subtests = []
    for n, sc in sets:
        s, cases = scored(sc, f)
        subtests.append({"name": n, "task": t["name"], "scenario": s, "cases": cases})
    open_ended = any(x.get("enough") is None for x in f["cases"])
    run = {
        "target": "evolved", "target_inline": top, "stages": [{"free": free, "generations": o["generations"]}], "start": "scratch" if o["start"] == "random" else "current",
        "population": o["population"], "trials": o["trials"], "seed": o["seed"], "validation": 10, "test_seeds": f"1001-{1000 + o['test_trials']}", "parameters": ranges, "act_rate": 0, "early_stop": not open_ended,
        **({"scenario": subtests[0]["scenario"], "cases": subtests[0]["cases"]} if len(subtests) == 1 else {"subtests": subtests}),
    }
    if o["start"] not in ("current", "random"):
        raise Refused("start from current or random")
    steps = sum(sc["robots"]["n"] * sc["duration"] / sc.get("dt", 0.1) for _, sc in sets)
    per_run = steps * (o["generations"] * o["population"] * o["trials"] + 60 + 2 * o["test_trials"]) * SECONDS_PER_STEP * 1.3
    return {
        "run": run, "library": library, "design": digest(json.dumps([run, library, engine.version()], sort_keys=True)), "options": o, "free": free, "fitness": f, "conditions": [n for n, _ in sets], "controller": c, "values": values,
        "cost": per_run * o["runs"], "cost_per_run": per_run, "sources": {**c.sources, **t["sources"]}, "open": open_ended, "trials_per_run": o["generations"] * o["population"] * o["trials"] * len(sets),
    }


def describe(book, d):
    """What the page needs to show an evolution."""
    p = plan(book, d)
    c = p["controller"]
    return {"content": d, "options": p["options"], "cost": p["cost"], "trials_per_run": p["trials_per_run"], "fitness": p["fitness"], "conditions": p["conditions"], "free": p["free"], "open": p["open"], **choices(book, c, p["values"])}


def choices(book, c, values):
    """What could evolve in a controller."""
    parameters = {}
    for k, v in {**c.parameters, **({i["name"]: i for i in c.inputs} if c.kind == "program" else {})}.items():
        if is_setting(c, k) is not None:
            parameters[k] = {**{x: v[x] for x in ("about", "unit", "low", "high") if x in v}, "value": values.get(k, v["value"])}
    return {"kind_of_controller": c.kind, "networks": networks_in(c), "parameters": parameters, "switches": c.kind == "assembly" and any(w["to"][1] == "active" for w in c.wires), "regulators": [i for i, g in c.regulators.items() if g["switches"] and not g["program"]] if c.kind == "assembly" else [],
            "wiring": c.kind == "assembly", "senses": sorted({a[1] for a in c.read_outside() if a[0] == "sensor"}) if c.kind == "assembly" else []}


# ---------------------------------------------------------------------------------------------- running, and results


def start(jobs, path, place="auto", who="user", confirmed=False):
    book = jobs.book
    if jobs.of(path):
        raise Refused("this evolution is already running")
    d = json.loads(book.w.read(path)["text"])
    p = plan(book, d)
    have = stored(book.w, path).get(p["design"], {}).get("runs", {})
    missing = [k for k in range(1, p["options"]["runs"] + 1) if str(k) not in have]
    if not missing:
        raise Refused("every run of this evolution is done. Ask for more runs, or change something.")
    book.keep_sources(p["sources"])
    run = {**p["run"], "runs": p["options"]["runs"]}
    cost = p["cost_per_run"] * len(missing)
    place = jobs.choose(place, cost, confirmed)
    files = {f"in/lib/{k}": v for k, v in p["library"].items()}
    files["in/run.json"] = json.dumps(run)
    files.setdefault("in/lib/.keep", "")
    tasks = [{"k": i, "run": k, "args": ["evolve", "in/run.json", f"out/{i}.d", "--library", "in/lib", "--only", str(k)], "cost": p["cost_per_run"], "trials": 1, "block": 0} for i, k in enumerate(missing)]
    return jobs._start({
        "kind": "evolution", "path": path, "conditions": [], "tasks": tasks, "total": len(missing), "unit": "runs", "cost": cost, "cpus": 16, "design": p["design"], "generations": p["options"]["generations"],
        "cases": p["fitness"]["cases"], "keep": {"content": d, "cases": p["fitness"]["cases"], "sources": p["sources"], "inputs": book.w.keep(json.dumps([run, p["library"]], sort_keys=True))},
    }, files, place, who)


def stored(w, path):
    from .experiments import Results

    return Results(w, path).load().get("evolutions", {})


def finish(book, job, task, report, log):
    """Take in one finished run."""
    from .experiments import Results

    with LOCK:
        r = Results(book.w, job["path"])
        data = r.load()
        e = data.setdefault("evolutions", {}).setdefault(job["design"], {**job["keep"], "engine": engine.version(), "time": time.time(), "runs": {}})
        keep = ("generations", "stopped_by", "trials_spent", "trials_to_first_success", "validation", "test", "start_test", "subtests", "genome", "seconds", "test_runs")
        e["runs"].setdefault(str(task["run"]), {**{k: report[k] for k in keep if report.get(k) is not None}, "history": history(log, len(job["cases"]))})
        r.save(data)


def history(log, n_cases):
    """What a run wrote at each generation: [generation, best share of successes, mean share, trials so far, case means]."""
    out = []
    for line in log.splitlines():
        f = line.split("\t")
        if len(f) < 9 or not f[2].isdigit() or "/" not in f[3]:
            continue
        a, b = (int(x) for x in f[3].split("/"))
        values = [(lambda m: float(m[1]) if m else None)(re.search(rf"\bc{k}=(-?[\d.]+)", f[9] if len(f) > 9 else "")) for k in range(n_cases)]
        out.append([int(f[2]), a / b if b else 0.0, float(f[4]) / b if b else 0.0, int(f[7]), values])
    return out


def live(jobs, path):
    """The runs under way: {run: history}."""
    out = {}
    for j in jobs.all.values():
        if j["path"] == path and j["kind"] == "evolution" and j["state"] in ("waiting", "running"):
            for t in j["tasks"]:
                f = jobs.root / j["id"] / "log" / f"{t['k']}.txt"
                if t["k"] not in j["finished_tasks"] and f.exists():
                    out[t["run"]] = history(f.read_text(), len(j["cases"]))
    return out


def progress(book, path):
    data = stored(book.w, path)
    kept = sum(len(e["runs"]) for e in data.values())
    p = plan(book, json.loads(book.w.read(path)["text"]))
    have = data.get(p["design"], {}).get("runs", {})
    return {"done": sum(1 for k in range(1, p["options"]["runs"] + 1) if str(k) in have), "wanted": p["options"]["runs"], "kept": kept, "design": p["design"]}


def current(book, path):
    """The runs shown for an evolution: those of its present settings, or the latest ones there are."""
    data = stored(book.w, path)
    if not data:
        return None, {}, True
    try:
        design = plan(book, json.loads(book.w.read(path)["text"]))["design"]
    except (Refused, ValueError):
        design = None
    if design in data:
        return design, data[design], True
    last = max(data, key=lambda k: data[k].get("time", 0))
    return last, data[last], False


def results(book, path, under_way=None):
    """One row per independent run: how it does on new trials, beside the controller as it was."""
    design, e, now = current(book, path)
    rows = []
    cases = e.get("content", {}) and _cases(e)
    for k, r in sorted(e.get("runs", {}).items(), key=lambda q: int(q[0])):
        sets = r.get("subtests") or [{"name": "", "test": r["test"], "start_test": r["start_test"]}]
        rows.append({
            "run": int(k), "counts": any(c.get("enough") is not None for c in cases), "successes": r["test"]["successes"], "trials": r["test"]["trials"], "before": r["start_test"]["successes"], "generations": r["generations"], "stopped_early": r["stopped_by"] == "validation", "trials_spent": r["trials_spent"], "seconds": r["seconds"],
            "conditions": [{"name": s["name"], "successes": s["test"]["successes"], "trials": s["test"]["trials"], "before": s["start_test"]["successes"],
                            "cases": [{"case": words(c), "mean": s["test"]["cases"][f"c{i}"]["mean"], "enough": s["test"]["cases"][f"c{i}"]["passed"] if c.get("enough") is not None else None, "mean_before": s["start_test"]["cases"][f"c{i}"]["mean"]} for i, c in enumerate(cases)]} for s in sets],
        })
    return {"runs": rows, "of_present_settings": now, "under_way": {k: len(v) for k, v in (under_way or {}).items()}, "fitness": e.get("content", {}).get("fitness"), "note": "tested on trials no run has seen (seeds from 1001); before: the controller as it was, on the same trials"}


def _cases(e):
    """The cases a stored evolution was judged by, read from what was kept of its task."""
    return e.get("cases") or []


# ---------------------------------------------------------------------------------------------- from a genome to documents


def evolved(book, path, run, to="evolved"):
    """An evolved controller as documents: {controller, values, documents: {path: text}, only_values}.

    Nothing is written. `to` names the new documents."""
    _design, e, _now = current(book, path)
    r = e.get("runs", {}).get(str(run))
    if not r:
        raise Refused(f"there is no run {run}")
    d, g = e["content"], r["genome"]
    choice = d["controller"]
    source = Kept(book, e["sources"])
    c, values = source.chosen(choice, source.controller)
    found = {}
    for k, v in (g.get("parameters") or {}).items():
        found[k if c.kind == "assembly" else k.partition(".")[2]] = tidy(v)
    for k, v in (g.get("constants") or {}).items():
        i, _, rest = k[2:].partition("_") if c.kind != "assembly" else (lambda m: (m, ".", k[3 + len(m):]))(next(m for m in sorted(c.modules, key=len, reverse=True) if k[2:].startswith(m + "_")))
        found[f"{i}.{rest}" if c.kind == "assembly" else rest] = tidy(v)
    all_values = {**values, **found}
    origin = {"from": c.name, "experiment": path, "run": int(run), "task": d["task"]["path"], "fitness": d["fitness"], "tested": f"{r['test']['successes']} of {r['test']['trials']} trials" if any(c.get("enough") is not None for c in _cases(e)) else "no level set"}
    folder = c.name.rsplit("/", 1)[0]
    evolve = d.get("evolve") or {}
    if c.kind == "network":
        new = {**c.content, "weights": weights(g["modules"]["net"]), "evolved": origin}
        new.pop("training", None)
        p = f"{folder}/{to}.network.json"
        return {"controller": p, "values": {}, "documents": {p: pretty(new) + "\n"}, "only_values": False, "origin": origin}
    if not (g.get("modules") or evolve.get("wiring") or evolve.get("switches")):
        return {"controller": c.name, "values": all_values, "documents": {}, "only_values": True, "origin": origin, "found": found}
    new, documents = copy.deepcopy(c.content), {}
    inside = c.split({k: v for k, v in all_values.items() if "." in k})
    for m in new["modules"]:
        more = {**(m.get("values") or {}), **inside.get(m["id"], {})}
        if more:
            m["values"] = more
        if m["id"] in (g.get("modules") or {}):
            net = c.modules[m["id"]]["controller"]
            p = f"{folder}/{to} modules/{m['id'].replace('_', ' ')}.network.json"
            text = {**net.content, "weights": weights(g["modules"][m["id"]]), "evolved": origin}
            text.pop("training", None)
            documents[p] = pretty(text) + "\n"
            m["controller"] = p
    for x in new.get("regulators") or []:  # the numbers of a state machine
        for k, v in inside.get(x.get("id"), {}).items():
            was = x["parameters"][k]
            x["parameters"][k] = {**was, "value": v} if isinstance(was, dict) else v
    if evolve.get("wiring"):
        design = json.loads(book.w.kept(e["inputs"]))[0]["target_inline"]
        wires, unset = wires_of(design, g["wiring"])
        new["wires"] = [w for w in new.get("wires", []) if w["to"].endswith(".active")] + wires
        for m in new["modules"]:  # an input that lost its value reads 0
            for p in unset:
                i, _, name = p.partition(".")
                if i == m["id"]:
                    m.setdefault("values", {})[name] = 0
    if evolve.get("switches"):
        design = json.loads(book.w.kept(e["inputs"]))[0]["target_inline"]
        new["wires"] = [w for w in new["wires"] if not w["to"].endswith(".active")] + switches_of(design, g["regulation"])
        if new.get("regulators"):
            new["regulators"] = [regulator_of(x, c.regulators[x["id"]], g["regulation"].get(f"regulator_{x['id']}")) for x in new["regulators"]]
    if evolve.get("wiring"):  # what the assembly needs from outside is what its wires use
        new.pop("layout", None)
    new["evolved"] = origin
    p = f"{folder}/{to}.assembly.json"
    documents[p] = pretty(new) + "\n"
    return {"controller": p, "values": {}, "documents": documents, "only_values": False, "origin": origin}


def tidy(x):
    return float(x)  # not rounded: what is kept is exactly what was tested


def weights(m):
    return {k: v for k, v in m.items() if k != "note"}


def sources_of(design):
    """What each input of a design stands for: {"in.NAME": (from, gain, shift)}, and the modules that are only a gain."""
    out = {}
    for i in design["inputs"]:
        r = i.get("reads") or {}
        if "source" in r:
            out[f"in.{i['name']}"] = (f"sensor.{r['source']}", r.get("scale", 1), r.get("offset", 0))
    return out


def wires_of(design, evolved_wiring):
    """The wires of a document, from those the engine evolved, and the inputs that lost the value they had.

    Gains between modules are neurons there. A value is a wire there too: beside another wire it becomes a shift."""
    named, gains = sources_of(design), {}
    constants = {f"in.{i['name']}": i["reads"]["value"] for i in design["inputs"] if i["name"].startswith("k_")}
    before = {w["to"]: constants[w["from"]] for w in design["wiring"] if w["from"] in constants}
    for m in design["modules"]:
        if m["id"].startswith("g_"):
            gains[m["id"]] = None
    table = design.get("gains") or {}
    out, into = [], {}
    split = lambda w: (w["from"].removesuffix("@prev"), w["to"], w["from"].endswith("@prev"))
    every = [split(w) for w in evolved_wiring] + [(w["from"], w["to"], True) for w in design.get("delayed_wiring", [])]
    for a, b, late in every:
        if b.split(".")[0] in gains:
            into.setdefault(b.split(".")[0], []).append((a, late))

    def put(a, b, gain, shift, late):
        if a.startswith("in.k_"):
            return  # a value of its module, not a wire
        if a in named:
            n, g, s = named[a]
            a, gain, shift = n, gain * g, shift + gain * s
        w = {"from": a, "to": b, **({"gain": tidy(gain)} if gain != 1 else {}), **({"shift": tidy(shift)} if shift else {}), **({"delayed": True} if late else {})}
        if not any(x["from"] == a and x["to"] == b and bool(x.get("delayed")) == late for x in out):
            out.append(w)

    for a, b, late in every:
        i = b.split(".")[0]
        if i in gains:
            continue
        j = a.split(".")[0]
        if j in gains:
            g, s = table[j]
            for n, (a2, late2) in enumerate(into.get(j, [])):
                put(a2, b, g, s if n == 0 else 0, late or late2)
            if s and not into.get(j):
                put("sensor.bias", b, s, 0, False)
        else:
            put(a, b, 1, 0, late)
    fed = {w["to"] for w in out}
    kept = {b for a, b, _ in every if a in constants}
    for b in kept & fed:
        if before.get(b):
            w = next(w for w in out if w["to"] == b)
            w["shift"] = tidy(w.get("shift", 0) + before[b])
    return out, [b for b, v in before.items() if v and b not in kept and b not in fed]


def switches_of(design, regulation):
    named, out = sources_of(design), []
    for n in design["regulation"]["networks"]:
        if not n["id"].startswith("active_"):
            continue
        r = regulation[n["id"]]
        to = f"{n['targets'][0]['module']}.active"
        s = r["switches"][0]
        for a, g in zip(r["reads"], s.get("w_in", [])):
            if abs(g) > 1e-9:
                a, k = (named[a][0], named[a][1]) if a in named else (a, 1)
                out.append({"from": a, "to": to, **({"gain": tidy(g * k)} if g * k != 1 else {})})
        if abs(s["bias"] + 0.5) > 1e-9:
            out.append({"from": "sensor.bias", "to": to, "gain": tidy(s["bias"] + 0.5)})
    return out


def regulator_of(text, known, r):
    """A regulator as evolved, in the words of the document. The engine keeps the order of its signals and neurons."""
    if not r:
        return text
    signals, neurons = list(known["reads"]), list(known["neurons"])

    def node(was, n, *weights):
        k = regulators.exact_slope(was)
        memory = {m: tidy(x) / k for m, x in zip(neurons, n.get("rec", [])) if x}
        return {
            "activation": n["act"], **({"slope": k} if k != 1 else {}), "bias": tidy(n["bias"]) / k, "weights": {s: tidy(x) / k for names, values in weights for s, x in zip(names, values) if x},
            **({"memory": memory} if memory else {}),
        }

    return {
        **text, "reads": signals,
        **({"neurons": {k: node(known["neurons"][k], n, (signals, n["w"])) for k, n in zip(neurons, r["hidden"])}} if neurons else {}),
        "switches": {k: node(known["switches"][k], n, (neurons, n.get("w", [])), (signals, n.get("w_in", []))) for k, n in zip(known["switches"], r["switches"])},
    }


class Kept:
    """The documents as they were when something was run, read from what was kept."""

    def __init__(self, book, sources, more=None):
        from .book import Book

        self.book, self.sources, self.more = Book(book.w), sources, more or {}
        first = self.book.text
        self.book.text = lambda name: self.more[name] if name in self.more else self._text(name, first)
        self.controller, self.task = self.book.controller, self.book.task

    def _text(self, name, first):
        if name in self.sources:
            return self.book.w.kept(self.sources[name])
        return first(name)

    def chosen(self, choice, load):
        doc = load(choice["path"])
        values = {}
        if choice.get("configuration"):
            p = f"{self.book.w.configurations_of(choice['path'])}/{choice['configuration']}.json"
            values.update(flat(json.loads(self._text(p, self.book.w.read))["values"]))
        values.update(choice.get("values") or {})
        return doc, values


def rename_fitness(book, task, old, new, who="user"):
    """Rename a fitness function; the evolutions that use it follow."""
    doc = book.w.read(task)
    d = json.loads(doc["text"])
    if old not in (d.get("fitness") or {}):
        raise Refused(f"{title(task)} has no fitness function “{old}”")
    if not NAME.fullmatch(new or "") or new in d["fitness"]:
        raise Refused(f"“{new}” cannot be used")
    d["fitness"] = {(new if k == old else k): v for k, v in d["fitness"].items()}
    book.w.write(task, pretty(d) + "\n", stamp=doc["stamp"], who=who)
    changed = []
    for p in book.w.documents("experiments"):
        v = json.loads(book.w.read(p)["text"]) if book.kind(p) == "evolution" else {}
        if (v.get("task") or {}).get("path") == task and v.get("fitness") == old:
            v["fitness"] = new
            book.w.write(p, pretty(v) + "\n", who=who)
            changed.append(p)
    return {"fitness": new, "updated": changed}


def keep(book, path, run, name, who="user"):
    """Write an evolved controller into the workspace, under a new name."""
    if not NAME.fullmatch(name or ""):
        raise Refused("give a name")
    r = evolved(book, path, run, name)
    o = r["origin"]
    about = f"Evolved in {title(path)}, run {run}, for {o['fitness']} on {title(o['task'])}" + (f": success on {o['tested']}." if o["tested"] != "no level set" else ".")
    if r["only_values"]:
        p = f"{book.w.configurations_of(r['controller'])}/{name}.json"
        if not book.w.path(r["controller"], new=True).exists():
            raise Refused(f"{r['controller']} is no longer there")
        book.w.write(p, pretty({"description": about, "values": nested(r["values"])}) + "\n", who=who, new=True)
        return {"kept": "configuration", "controller": r["controller"], "configuration": name}
    for p in r["documents"]:
        if book.w.path(p, new=True).exists():
            raise Refused(f"{p} exists already; choose another name")
    for p, text in r["documents"].items():
        d = json.loads(text)
        if p == r["controller"]:
            d["description"] = about + (" " + d["description"] if d.get("description") else "")
        book.w.write(p, pretty(d) + "\n", who=who, new=True)
    return {"kept": "documents", "controller": r["controller"], "documents": list(r["documents"])}


def overlay(book, documents):
    """A book in which these documents exist, for trying a controller that is not kept yet."""
    return Kept(book, {}, documents).book

