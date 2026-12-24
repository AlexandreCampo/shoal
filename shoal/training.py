"""Distillation: a network learns to do what another controller does, on a task.

The teacher drives the robots first and the network watches; then the network drives and the teacher says what it
would have done. The network's weights follow the teacher's actions by gradient. The result is written into the
network's own document, with a note of where it came from.
"""

import json
import time

from .controllers import ACTUATORS, kind_of, network_text, rig, title, zero_weights
from .workspace import Refused

DEFAULTS = {"rounds": 8, "trials": 10, "epochs": 20, "rate": 0.003, "seed": 1, "start": "scratch"}
SECONDS_PER_SAMPLE = 5e-6


def start(jobs, network, teacher, task, options=None, place="auto", who="user", confirmed=False):
    """Queue the training of `network` (a path) by `teacher` and on `task` (choices: path, configuration, values)."""
    book, o = jobs.book, {**DEFAULTS, **{k: v for k, v in (options or {}).items() if v is not None}}
    unknown = set(o) - set(DEFAULTS)
    if unknown:
        raise Refused(f"unknown options: {', '.join(sorted(unknown))}")
    if kind_of(network) != "network":
        raise Refused("only a neural network can be trained")
    if jobs.of(network):
        raise Refused("this network is already being trained")
    n = book.controller(network)
    if any(x.get("recurrent") or x.get("activation") == "accumulate" for x in n.content.get("layers", [])):
        raise Refused("a network with memory (a recurrent layer) cannot be distilled")
    if not any(o["name"] in ACTUATORS for o in n.outputs):
        raise Refused("name the network's outputs after what they drive (speed, turn, deposit...) to train it alone")
    silent = [i["name"] for i in n.inputs if not i["reads"]]
    if silent:
        raise Refused(f"say which sensor these inputs read: {', '.join(silent)}")
    t, values = book.chosen(teacher, book.controller)
    tk, task_values = book.chosen(task, book.task)
    sc = book.scenario(tk, task_values)
    for c in (n, t):
        missing = book.missing_senses(c, sc)
        if missing:
            raise Refused(f"{title(c.name)} uses {', '.join(missing)}, which the task does not give")
    top, library = t.run_files(values)
    rounds = min(100, max(1, int(o["rounds"])))
    run = {
        "target": "network", "target_inline": rig(n, library), "teacher": top, "scenario": sc, "stages": [{"free": ["weights:net"], "generations": rounds}],
        "start": "current" if o["start"] == "current" else "scratch", "trials": min(200, max(1, int(o["trials"]))), "epochs": min(500, max(1, int(o["epochs"]))),
        "lr": float(o["rate"]), "seed": int(o["seed"]), "runs": 1, "cases": [], "test_seeds": "1001-1030",
    }
    robots, ticks = sc["robots"]["n"], sc["duration"] / sc.get("dt", 0.1)
    from .experiments import SECONDS_PER_STEP

    samples = run["trials"] * robots * ticks / 5
    cost = (rounds * (run["trials"] + 20) + 120) * robots * ticks * SECONDS_PER_STEP * 2 + sum((k + 1) * samples for k in range(rounds)) * run["epochs"] * SECONDS_PER_SAMPLE
    place = jobs.choose(place, cost, confirmed)
    files = {f"in/lib/{k}": v for k, v in library.items()}
    files["in/run.json"] = json.dumps(run)
    files.setdefault("in/lib/.keep", "")
    job = {
        "kind": "training", "path": network, "conditions": [], "total": 1, "unit": "training", "cost": cost, "cpus": 16,
        "tasks": [{"k": 0, "args": ["evolve", "in/run.json", "out/0.d", "--library", "in/lib", "--only", "1"], "cost": cost, "trials": 1, "block": 0}],
        "teacher": {**teacher, "title": title(teacher["path"])}, "task": task, "options": o, "sources": {**t.sources, **tk["sources"], **n.sources},
    }
    return jobs._start(job, files, place, who)


def finish(book, job, result):
    """Write what was learnt into the network."""
    path = job["path"]
    d = json.loads(book.w.read(path)["text"])
    d["weights"] = {k: v for k, v in result["genome"]["modules"]["net"].items() if k != "note"}
    case = lambda x: x if isinstance(x, dict) else {}
    d["training"] = {
        "from": job["teacher"]["path"], **({"configuration": job["teacher"]["configuration"]} if job["teacher"].get("configuration") else {}), "task": job["task"]["path"], "options": job["options"],
        "error": round(case(result.get("test")).get("loss") or 0, 5), "time": time.strftime("%Y-%m-%d %H:%M"), "sources": job["sources"],
    }
    book.w.write(path, network_text(d), who="program")


def lines(jobs, i, n=40):
    """The latest lines of a training that runs, as rounds with their error."""
    p = jobs.root / jobs.get(i)["id"] / "log" / "0.txt"
    out = []
    for line in p.read_text().splitlines()[-n:] if p.exists() else []:
        f = line.split("\t")
        if len(f) > 5 and f[2].isdigit():
            out.append({"round": int(f[2]), "error": float(f[5]) if f[5] not in ("", "-") else None, "training": float(f[4]) if f[4] not in ("", "-") else None})
    return out


def blank(inputs, layers, outputs, description=""):
    """A new network with weights at zero."""
    d = {"description": description, "inputs": inputs, "layers": layers, "outputs": outputs}
    d["weights"] = zero_weights(d)
    return d
