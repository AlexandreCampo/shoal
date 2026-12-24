"""Experiments: a task and one or more controllers, run once or as a batch over chosen parameters.

`plan` turns an experiment into its conditions. A condition is one controller with its values in one version of the
task. Its key is the fingerprint of all that decides its trials, so that a trial already done is never run again and
a change anywhere gives a new condition. Results stay beside the experiment, compressed, in results.json.zst.
"""

import itertools
import json
import math
import os
import threading

import numpy as np
import zstandard

from . import engine
from .controllers import title
from .evolution import success
from .formula import evaluate
from .workspace import LOCK, Refused, digest

SUCCESS = "Success: "
NOISE = ("standard", "none", "hard")
MOST_CONDITIONS, MOST_TRIALS = 2000, 200_000
SECONDS_PER_STEP = 1.6e-6  # of one core, for one robot and one step of 0.1 s; corrected by what is measured


def steps(v):
    """The values of a varied parameter: a list, or from, to and a number of steps."""
    if isinstance(v.get("values"), list) and v["values"]:
        out = v["values"]
    elif all(isinstance(v.get(k), (int, float)) for k in ("from", "to")) and v.get("steps"):
        a, b, n = float(v["from"]), float(v["to"]), int(v["steps"])
        if not 1 <= n <= 500:
            raise Refused(f"{v.get('parameter')}: between 1 and 500 steps")
        if v.get("scale") == "log":
            if a <= 0 or b <= 0:
                raise Refused(f"{v['parameter']}: a logarithmic scale needs values above 0")
            xs = np.geomspace(a, b, n)
        else:
            xs = np.linspace(a, b, n)
        out = [float(f"{x:.6g}") for x in xs]
        if v.get("whole") or v["parameter"] == "task.robots":
            out = list(dict.fromkeys(round(x) for x in out))
    else:
        raise Refused(f"say which values {v.get('parameter') or 'the parameter'} takes: a list, or from, to and steps")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in out):
        raise Refused(f"{v['parameter']}: values must be numbers")
    return [int(x) if float(x).is_integer() else x for x in out]


def label_of(choice, taken=()):
    name = choice.get("name") or title(choice.get("path") or "") + (f" · {title(choice['configuration'])}" if choice.get("configuration") else "")
    k, out = 2, name
    while out in taken:
        out, k = f"{name} ({k})", k + 1
    return out


def plan(book, d):
    """The conditions of an experiment, and what can be varied in it."""
    if not (d.get("task") or {}).get("path"):
        raise Refused("choose a task")
    if not d.get("controllers"):
        raise Refused("choose a controller")
    if d.get("noise", "standard") not in NOISE:
        raise Refused(f"noise is one of {', '.join(NOISE)}")
    task, task_values = book.chosen(d["task"], book.task)
    vary = [{"parameter": v.get("parameter", ""), "values": steps(v)} for v in d.get("vary") or []]
    names = [v["parameter"] for v in vary]
    if len(set(names)) != len(names):
        raise Refused("a parameter is varied twice")
    size = math.prod(len(v["values"]) for v in vary) * len(d["controllers"])
    if size > MOST_CONDITIONS:
        raise Refused(f"{size:,} conditions are too many (at most {MOST_CONDITIONS:,}). Use fewer steps or parameters.")
    trials, first = int(d.get("trials") or 1), int(d.get("first_seed") or 1)
    if not 1 <= trials <= 100_000 or first < 1:
        raise Refused("the number of trials and the first seed are whole numbers from 1")
    if size * trials > MOST_TRIALS:
        raise Refused(f"{size * trials:,} trials are too many for one batch (at most {MOST_TRIALS:,})")
    parameters = {f"task.{k}": {**p, "value": task_values.get(k, p["value"])} for k, p in task["parameters"].items()}
    conditions, labels, used = [], [], set()
    version = engine.version()
    for choice in d["controllers"]:
        c, values = book.chosen(choice, book.controller)
        labels.append(label_of(choice, labels))
        settable = {**c.parameters, **{i["name"]: {"value": i["value"], "about": i["about"]} for i in c.inputs}}
        for k, p in settable.items():
            parameters.setdefault(f"controller.{k}", {**p, "value": values.get(k, p["value"])})
        mine = []
        for v in vary:
            place, _, k = v["parameter"].partition(".")
            if place == "task":
                if k not in task["parameters"]:
                    raise Refused(f"{title(task['name'])} has no parameter “{k}”")
                mine.append([(v["parameter"], x) for x in v["values"]])
            elif place == "controller":
                mine.append([(v["parameter"], x) for x in v["values"]] if k in settable else [(v["parameter"], None)])
                used |= {v["parameter"]} if k in settable else set()
            else:
                raise Refused(f"“{v['parameter']}”: write task.NAME or controller.NAME")
        built = {}
        for combo in itertools.product(*mine):
            tv = {**task_values, **{p[5:]: x for p, x in combo if p.startswith("task.")}}
            cv = {**values, **{p[11:]: x for p, x in combo if p.startswith("controller.") and x is not None}}
            sc = book.scenario(task, tv)
            if d.get("series"):
                sc["series"] = float(d["series"])
            if not conditions or conditions[-1]["label"] != labels[-1]:
                missing = book.missing_senses(c, sc)
                if missing:
                    raise Refused(f"{title(c.name)} uses {', '.join(missing)}, which the task {title(task['name'])} does not give")
            k = json.dumps(cv, sort_keys=True)
            if k not in built:
                built[k] = c.run_files(cv)
            top, library = built[k]
            inputs = {"controller": top, "library": library, "scenario": sc, "noise": d.get("noise", "standard")}
            conditions.append({
                "key": digest(json.dumps([inputs, version], sort_keys=True)), "design": digest(json.dumps(inputs, sort_keys=True)), "label": labels[-1], "path": c.name, "settings": dict(combo),
                "values": {"task": tv, "controller": cv}, "inputs": inputs, "sources": {**c.sources, **task["sources"]},
            })
    for v in vary:
        if v["parameter"].startswith("controller.") and v["parameter"] not in used:
            raise Refused(f"no controller of this experiment has a parameter “{v['parameter'][11:]}”")
    cost = sum(c["inputs"]["scenario"]["robots"]["n"] * c["inputs"]["scenario"]["duration"] / c["inputs"]["scenario"].get("dt", 0.1) for c in conditions) * trials * SECONDS_PER_STEP
    return {"conditions": conditions, "trials": trials, "first_seed": first, "measures": book.measures(conditions[0]["inputs"]["scenario"]) + [SUCCESS + n for n in task["fitness"]], "fitness": task["fitness"], "varied": names, "labels": labels, "parameters": parameters, "cost": cost, "task": task["name"]}


# ---------------------------------------------------------------------------------------------- results


class Results:
    """The results of one experiment, read and written as a whole."""

    def __init__(self, workspace, name):
        self.w, self.name = workspace, name
        self.file = workspace.path(name) / "results.json.zst"

    def load(self):
        if not self.file.exists():
            return {"conditions": {}}
        return json.loads(zstandard.ZstdDecompressor().decompress(self.file.read_bytes(), max_output_size=1 << 31))

    def save(self, data):
        tmp = self.file.with_name(f".results.{threading.get_ident()}.tmp")
        tmp.write_bytes(zstandard.ZstdCompressor(level=9, threads=2, write_content_size=True).compress(json.dumps(data, separators=(",", ":")).encode()))
        os.replace(tmp, self.file)

    def add(self, found):
        """Add reports: [(condition, simulator report)]. Trials already there stay as they are."""
        with LOCK:
            data = self.load()
            for c, report in found:
                e = data["conditions"].setdefault(c["key"], {
                    "design": c["design"], "label": c["label"], "path": c["path"], "settings": c["settings"], "values": c["values"], "sources": c["sources"], "inputs": c["inputs_kept"],
                    "engine": engine.version(), "noise": report["noise"], "robots": report["robots"], "duration": report["duration"], "measures": list(report["summary"]), "trials": {},
                })
                for r in report["runs"]:
                    e["trials"].setdefault(str(r["seed"]), [r["values"][m] for m in e["measures"]])
                    if r.get("series"):
                        s = e.setdefault("series", {"t": r["series"]["t"], "names": list(r["series"]["values"]), "trials": {}})
                        s["trials"].setdefault(str(r["seed"]), [r["series"]["values"][n] for n in s["names"]])
            self.save(data)


def current(book, name):
    """The plan of an experiment with, for each condition, the trials there are: [(condition, stored entry or None)].

    Trials made with an earlier version of the simulator are shown until the condition is run again."""
    d = json.loads(book.w.read(name)["text"])
    p = plan(book, d)
    stored = Results(book.w, name).load()["conditions"]
    by_design = {}
    for e in stored.values():
        by_design[e["design"]] = e
    return d, p, [(c, stored.get(c["key"]) or by_design.get(c["design"])) for c in p["conditions"]], stored


def seeds_wanted(p):
    return range(p["first_seed"], p["first_seed"] + p["trials"])


def progress(book, name):
    _d, p, rows, stored = current(book, name)
    want = seeds_wanted(p)
    done = sum(sum(1 for s in want if str(s) in e["trials"]) for c, e in rows if e and c["key"] in stored)
    return {"done": done, "wanted": len(rows) * p["trials"], "conditions": len(rows), "kept": sum(len(e["trials"]) for e in stored.values()), "old_simulator": any(e and c["key"] not in stored for c, e in rows)}


def value_of(entry, seed, what, fitness=None):
    """A measure of one trial, a formula over its measures, such as 'Items from source 1' / 'Items', or the success
    (1 or 0) of a fitness function of the task: "Success: NAME"."""
    row = dict(zip(entry["measures"], entry["trials"][seed]))
    if what.startswith(SUCCESS):
        f = (fitness or {}).get(what[len(SUCCESS):])
        if not f:
            raise Refused(f"the task has no fitness function “{what[len(SUCCESS):]}”")
        return success(f, row)
    if what in row:
        return row[what]
    names = {**row, **{k.split(".", 1)[1].replace(".", "_"): v for k, v in entry["settings"].items() if v is not None}}
    v = evaluate(what, names)
    return float(v) if isinstance(v, (int, float, bool)) and math.isfinite(v) else math.nan


def summary(xs):
    """n, mean, SD, median, quartiles and the 95% interval of the mean."""
    from scipy import stats

    x = np.array([v for v in xs if math.isfinite(v)], float)
    n = len(x)
    if not n:
        return {"n": 0, "mean": None, "sd": None, "median": None, "q1": None, "q3": None, "ci": None, "min": None, "max": None}
    sd = float(x.std(ddof=1)) if n > 1 else None
    return {
        "n": n, "mean": float(x.mean()), "sd": sd, "median": float(np.median(x)), "q1": float(np.quantile(x, 0.25)), "q3": float(np.quantile(x, 0.75)),
        "ci": float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)) if n > 1 else None, "min": float(x.min()), "max": float(x.max()),
    }


def compare(book, name, measure, by="controller"):
    """Test every pair of controllers (or of values of a varied parameter) at the same settings of everything else.

    Mann-Whitney on the trials of the two conditions; p corrected by Holm's method for the number of pairs tested."""
    from scipy import stats

    _d, p, rows, _stored = current(book, name)
    if by != "controller" and by not in p["varied"]:
        raise Refused(f"compare by controller or by a varied parameter ({', '.join(p['varied']) or 'none'})")
    want, groups = {str(s) for s in seeds_wanted(p)}, {}
    for c, e in rows:
        rest = {k: v for k, v in c["settings"].items() if k != by}
        if by != "controller":
            rest["controller"] = c["label"]
        xs = [v for v in (value_of(e, s, measure, p["fitness"]) for s in e["trials"] if s in want) if math.isfinite(v)] if e else []
        groups.setdefault(json.dumps(rest, sort_keys=True), []).append((c["label"] if by == "controller" else c["settings"].get(by), xs))
    out = []
    for rest, members in groups.items():
        for (a, xs), (b, ys) in itertools.combinations(members, 2):
            if len(xs) < 3 or len(ys) < 3:
                continue
            r = stats.mannwhitneyu(xs, ys)
            w = stats.ttest_ind(xs, ys, equal_var=False).confidence_interval() if len({*xs, *ys}) > 1 else (0.0, 0.0)
            out.append({
                "at": json.loads(rest), "first": a, "second": b, "n": [len(xs), len(ys)], "mean": [float(np.mean(xs)), float(np.mean(ys))], "sd": [float(np.std(xs, ddof=1)), float(np.std(ys, ddof=1))],
                "difference": float(np.mean(xs) - np.mean(ys)), "difference_95": [float(w[0]), float(w[1])], "first_larger_share": float(r.statistic / len(xs) / len(ys)), "p": float(r.pvalue),
            })
    # Holm: the smallest p times the number of tests, the next times one less, never decreasing
    worst = 0.0
    for k, row in enumerate(sorted(out, key=lambda r: r["p"])):
        worst = max(worst, min(1.0, row["p"] * (len(out) - k)))
        row["p_corrected"] = worst
    return {"measure": measure, "by": by, "pairs": out, "test": "Mann-Whitney, two-sided; p_corrected by Holm's method over all pairs listed"}


def table(book, name, measures=None):
    """One row per condition: its settings and, for each measure, n, mean, SD and p, a Mann-Whitney test against the
    first controller at the same settings, or against the first row when there is one controller."""
    from scipy import stats

    _d, p, rows, stored = current(book, name)
    measures = measures or p["measures"]
    want = {str(s) for s in seeds_wanted(p)}
    out, first, many = [], {}, len(p["labels"]) > 1
    for c, e in rows:
        row = {"controller": c["label"], "settings": c["settings"], "key": c["key"], "measures": {}, "old_simulator": bool(e) and c["key"] not in stored}
        for m in measures:
            xs = {s: value_of(e, s, m, p["fitness"]) for s in e["trials"] if s in want} if e else {}
            row["measures"][m] = summary(xs.values())
            good = [v for v in xs.values() if math.isfinite(v)]
            k = (m, json.dumps(c["settings"], sort_keys=True) if many else "")
            if k not in first:
                first[k] = good
            elif len(good) > 2 and len(first[k]) > 2:
                a, b = first[k], good
                row["measures"][m]["p"] = 1.0 if set(a) == set(b) and len(set(a)) == 1 else float(stats.mannwhitneyu(a, b).pvalue)
        out.append(row)
    return {"measures": measures, "varied": p["varied"], "rows": out, "trials": p["trials"]}
