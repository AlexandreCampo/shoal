"""One trial, recorded: what the page replays, and what the AI is told and shown of it."""

import json
import math
import tempfile

import numpy as np
import zstandard

from . import engine
from .controllers import title
from .workspace import Refused, digest

MOST_FRAMES = 1200
KEEP = 400_000_000  # bytes of recordings; older ones are made again when asked for


def record(book, controller, task, seed=1, noise="standard"):
    """Run one trial and return its recording. The same trial is not run twice."""
    c, values = book.chosen(controller, book.controller)
    t, task_values = book.chosen(task, book.task)
    sc = book.scenario(t, task_values)
    missing = book.missing_senses(c, sc)
    if missing:
        raise Refused(f"{title(c.name)} uses {', '.join(missing)}, which the task {title(t['name'])} does not give")
    top, library = c.run_files(values)
    key = digest(json.dumps([top, library, sc, noise, int(seed), engine.version(), 3], sort_keys=True))
    folder = book.w.own / "replays"
    folder.mkdir(exist_ok=True)
    file = folder / f"{key}.json.zst"
    if file.exists():
        file.touch()
        return json.loads(zstandard.ZstdDecompressor().decompress(file.read_bytes(), max_output_size=1 << 31))
    every = max(0.2, math.ceil(sc["duration"] / MOST_FRAMES * 10) / 10)
    with tempfile.TemporaryDirectory(prefix="shoal-") as tmp:
        report = engine.run(tmp, top, library, sc, str(int(seed)), noise, 1, f"{tmp}/trace.json", every)
        with open(f"{tmp}/trace.json") as f:
            raw = json.load(f)
    out = compact(raw, c, sc, report)
    out.update(key=key, controller=c.name, task=t["name"], seed=int(seed), noise=noise, values={"controller": values, "task": task_values})
    file.write_bytes(zstandard.ZstdCompressor(level=5).compress(json.dumps(out, separators=(",", ":")).encode()))
    files = sorted(folder.glob("*.zst"), key=lambda p: p.stat().st_mtime, reverse=True)
    size = 0
    for p in files:
        size += p.stat().st_size
        if size > KEEP:
            p.unlink()
    return out


def compact(raw, c, sc, report):
    """Only what is drawn: positions, states, loads, marks, and the measures over time."""
    frames = raw["frames"]
    names, variables = {}, raw["variables"]
    if raw["machines"]:
        for k, m in enumerate(raw["machines"]):
            names[m["name"]] = {"states": m["states"], "of": ("st", k)}
    else:

        def programs(x, path=""):
            if x.kind == "program":
                yield path, x.program
            elif x.kind == "assembly":
                for i, p in x.modules.items():
                    yield from programs(p["controller"], f"{path}/{i}".lstrip("/"))
                for i, g in x.regulators.items():
                    if g["program"]:
                        yield f"{path}/{i}".lstrip("/"), g["program"]

        for path, p in programs(c):
            for m, states in p.machines.items():
                key = f"{path}@{m}"
                if len(states) > 1 and key in variables:
                    names[path if m == "main" else f"{path} {m}"] = {"states": states, "of": ("vars", variables.index(key))}
    out = {k: raw.get(k) for k in ("duration", "arena", "areas", "light", "robot_radius", "trail", "success", "load", "docks") if raw.get(k) is not None}
    out["t"] = [f["t"] for f in frames]
    for k in ("x", "y", "th"):
        out[k] = [f[k] for f in frames]
    for k in ("led", "carry", "obj", "load", "area_values", "lamp"):
        if any(k in f and np.any(np.array(f[k], dtype=object)) for f in (frames[0], frames[len(frames) // 2], frames[-1])):
            out[{"load": "load_at"}.get(k, k)] = [f.get(k) for f in frames]
    out["states"] = [{"name": n, "states": d["states"], "at": [f[d["of"][0]][d["of"][1]] for f in frames]} for n, d in names.items()]
    if raw.get("drops"):
        d = raw["drops"]
        ev = d.pop("events")
        out["drops"] = {**d, "t": [round(e[0], 1) for e in ev], "x": [round(e[1], 3) for e in ev], "y": [round(e[2], 3) for e in ev], "a": [round(e[3], 3) for e in ev]}
    labels = [m.get("label") or m["name"] for m in raw["measures"]]
    out["measures"] = []
    for k, (n, m) in enumerate(zip(labels, raw["measures"])):
        v = [f["mv"][k] for f in frames]
        out["measures"].append({"name": n, "value": report["runs"][0]["values"].get(n), "min": m.get("min"), "max": m.get("max"), "over_time": v if any(x is not None for x in v) else None})
    if any("delivered" in f for f in frames):
        for k, a in enumerate(raw["areas"]):
            if a.get("kind") == "source":
                out["measures"].append({"name": f"Delivered from source {a['id']}", "value": frames[-1]["delivered"][k], "min": None, "max": None, "over_time": [f["delivered"][k] for f in frames], "count": True})
    return out


def account(r):
    """A trial in words and numbers, for the AI."""
    x, y, t = np.array(r["x"], float), np.array(r["y"], float), np.array(r["t"], float)
    dt = np.diff(t)
    step = np.hypot(np.diff(x, axis=0), np.diff(y, axis=0)) / dt[:, None]
    out = {
        "measures": {m["name"]: m["value"] for m in r["measures"]}, "seed": r["seed"], "duration_s": r["duration"], "robots": x.shape[1],
        "mean_speed_m_s": round(float(step.mean()), 4), "robots_that_hardly_moved": int((step.mean(0) < 0.005).sum()),
        "share_of_time_in_each_state": {s["name"] or "controller": {n: round(float(np.mean(np.array(s["at"]) == k)), 3) for k, n in enumerate(s["states"])} for s in r["states"]},
    }
    thirds = np.array_split(np.arange(len(t)), 3)
    out["measures_over_time"] = {m["name"]: [m["over_time"][i[-1]] for i in thirds] for m in r["measures"] if m["over_time"]}
    d = np.hypot(x[:, :, None] - x[:, None, :], y[:, :, None] - y[:, None, :])
    if x.shape[1] > 1:
        near = d[-1] + np.eye(x.shape[1]) * 9
        out["mean_distance_to_nearest_robot_at_the_end_m"] = round(float(near.min(1).mean()), 3)
    return out


def picture(r, moments=6):
    """Six moments of a trial as one image: robots, where they come from, areas and marks."""
    from matplotlib import rc_context
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Rectangle

    from .figures import LOCK, STYLE, output

    n = len(r["t"])
    ks = [round(i * (n - 1) / (moments - 1)) for i in range(moments)]
    with LOCK, rc_context({**STYLE, "axes.grid": False}):
        fig = Figure(figsize=(10.5, 7.2), layout="constrained")
        for ax, k in zip(fig.subplots(2, 3).flat, ks):
            shape = r["arena"]
            if "circle" in shape:
                cx, cy, rad = shape["circle"]
                ax.add_patch(Circle((cx, cy), rad, fc="#f7fafb", ec="#16262e", lw=1))
                ax.set(xlim=(cx - rad * 1.03, cx + rad * 1.03), ylim=(cy - rad * 1.03, cy + rad * 1.03))
            else:
                x0, y0, w, h = box(shape["rect"])
                ax.add_patch(Rectangle((x0, y0), w, h, fc="#f7fafb", ec="#16262e", lw=1))
                ax.set(xlim=(x0 - w * 0.03, x0 + w * 1.03), ylim=(y0 - h * 0.03, y0 + h * 1.03))
            for a in r.get("areas") or []:
                colour = {"nest": "#a8246e", "source": "#2f7d32"}.get(a.get("kind"), "#9a6b00")
                if "circle" in a:
                    ax.add_patch(Circle(a["circle"][:2], a["circle"][2], fc=colour, alpha=0.18, ec=colour))
                elif "rect" in a:
                    x0, y0, w, h = box(a["rect"])
                    ax.add_patch(Rectangle((x0, y0), w, h, fc=colour, alpha=0.18, ec=colour))
            if r.get("light"):
                ax.plot(r["light"]["x"], r["light"]["y"], "*", ms=13, color="#f2a600", mec="#16262e", mew=0.5)
            now, d = r["t"][k], r.get("drops")
            if d:
                td, amount = np.array(d["t"]), np.array(d["a"])
                left = amount * (0.5 ** ((now - td) / d["half_life"]) if d["half_life"] else 1)
                ok = (td <= now) & (left > 0.004)
                if ok.any():
                    ax.scatter(np.array(d["x"])[ok], np.array(d["y"])[ok], s=9, c="#1b64be", alpha=np.clip(left[ok] * 2, 0.05, 0.8), lw=0)
            back = max(0, k - max(1, round(20 / max(0.1, r["t"][1] - r["t"][0]))))
            ax.plot(np.array(r["x"][back : k + 1]), np.array(r["y"][back : k + 1]), color="#51646e", lw=0.6, alpha=0.6)
            load = r["carry"][k] if "carry" in r else [0] * len(r["x"][k])
            ax.scatter(r["x"][k], r["y"][k], s=20, c=["#2f7d32" if q else "#16262e" for q in load], zorder=5)
            ax.set(aspect="equal", title=f"{now:.0f} s")
            ax.tick_params(labelsize=8)
        return output(fig, "png")[0]


def box(rect):
    """The simulator's rectangle [centre x, centre y, width, height] as left, bottom, width, height."""
    a, b, c, d = rect
    return a - c / 2, b - d / 2, c, d
