"""Figures of experiments and models: one drawing for the page, for the AI and for a paper.

Every figure says what its axes are, how many trials a point has and what the bars mean, and comes with its numbers.
Colours are given in a fixed order that people with colour blindness can tell apart; no more than eight are used.
"""

import io
import json
import math
import threading

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib import ticker  # noqa: E402, F401

from . import experiments, latex, models  # noqa: E402
from .controllers import title  # noqa: E402
from .workspace import Refused  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKS = ["o", "s", "^", "D", "v", "P", "X", "h"]
INK, SOFT, LINE = "#16262e", "#51646e", "#d5dee2"
DEPTHS = LinearSegmentedColormap.from_list("depths", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
KINDS = ("curve", "bars", "distribution", "histogram", "map", "time", "scatter")
MODEL_KINDS = ("curve", "map", "time", "steady")
LOCK = threading.Lock()
STYLE = {
    "font.family": ["Source Sans 3", "Source Sans Pro", "DejaVu Sans"], "font.size": 10.5, "axes.edgecolor": SOFT, "axes.labelcolor": INK, "text.color": INK, "xtick.color": SOFT, "ytick.color": SOFT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8, "axes.grid": True, "axes.grid.axis": "y", "grid.color": LINE, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "lines.linewidth": 1.8, "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 100,
}


def fmt(v):
    if v is None:
        return "–"
    if isinstance(v, float) and not math.isfinite(v):
        return "–"
    return f"{v:.3g}" if abs(v) < 1000 else f"{v:,.0f}"


def param_label(name, parameters, long=True):
    p = parameters.get(name) or {}
    short = name.split(".", 1)[1].replace("_", " ") if "." in name else name
    text = (p.get("about") or "").rstrip(".") if long else ""
    text = text if 0 < len(text) <= 60 else short
    unit = p.get("unit")
    if text != name.removeprefix("m."):  # a symbol of a model keeps its case
        text = text[:1].upper() + text[1:]
    return text + (f" ({unit})" if unit and unit not in text else "")


def axes_grid(n, size=(6.2, 3.9)):
    cols = min(3, n)
    rows = math.ceil(n / cols)
    w = size[0] if n == 1 else min(12.0, 3.9 * cols + 0.4)
    fig = Figure(figsize=(w, size[1] if n == 1 else 3.1 * rows + 0.3), layout="constrained")
    ax = fig.subplots(rows, cols, squeeze=False, sharey=True)
    for k in range(n, rows * cols):
        ax.flat[k].set_visible(False)
    return fig, list(ax.flat)[:n]


def legend(fig, ax, n, name=None):
    if n > 1:
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper left", ncols=min(4, len(labels)), title=name, alignment="left", handletextpad=0.5, columnspacing=1.4)


def limits(ax, s):
    if s.get("log_x"):
        ax.set_xscale("log")
    if s.get("log_y"):
        ax.set_yscale("log")
    if s.get("y_from") is not None:
        ax.set_ylim(bottom=float(s["y_from"]))
    if s.get("y_to") is not None:
        ax.set_ylim(top=float(s["y_to"]))
    if s.get("reference") and s["reference"].get("value") is not None:
        r = s["reference"]
        ax.axhline(float(r["value"]), color=SOFT, lw=1.3, ls=(0, (5, 3)), zorder=1)
        ax.annotate(f"{r.get('label') or 'reference'}: {fmt(float(r['value']))}", (0.995, float(r["value"])), xycoords=("axes fraction", "data"), ha="right", va="bottom", fontsize=9, color=SOFT)


def output(fig, form):
    b = io.BytesIO()
    fig.savefig(b, format=form, dpi=170 if form == "png" else None, facecolor="white")
    return b.getvalue().decode() if form == "svg" else b.getvalue(), [panel(ax) for ax in fig.axes if ax.get_visible() and ax.get_label() != "<colorbar>"]


def panel(ax):
    """Where a panel is in the picture (shares of its width and height, from the top left) and what its axes span: with
    this, a rectangle drawn on the page becomes a range of values."""
    p = ax.get_position()

    def axis(a, lim, scale, label):
        names = [[float(t), x.get_text()] for t, x in zip(a.get_ticklocs(), a.get_ticklabels())] if isinstance(a.get_major_formatter(), ticker.FixedFormatter) else None
        return {"from": float(lim[0]), "to": float(lim[1]), "log": scale == "log", "label": label, **({"names": names} if names else {})}

    return {"box": [p.x0, 1 - p.y1, p.width, p.height], "title": ax.get_title(), "x": axis(ax.xaxis, ax.get_xlim(), ax.get_xscale(), ax.get_xlabel()), "y": axis(ax.yaxis, ax.get_ylim(), ax.get_yscale(), ax.get_ylabel())}


# ---------------------------------------------------------------------------------------------- experiments


def defaults(p, spec):
    """Fill what the user did not say: x is the longest varied parameter, colours are the controllers."""
    s = {k: v for k, v in spec.items() if v not in (None, "")}
    sizes = {n: len({repr(c["settings"].get(n)) for c in p["conditions"]}) for n in p["varied"]}
    many = len(p["labels"]) > 1
    s.setdefault("kind", "curve" if any(v > 2 for v in sizes.values()) else "bars")
    if s["kind"] not in KINDS:
        raise Refused(f"kind is one of {', '.join(KINDS)}")
    s.setdefault("y", p["measures"][0] if p["measures"] else "")
    left = sorted(p["varied"], key=lambda n: -sizes[n])
    left = [n for n in left if n not in (s.get("group"), s.get("panel"), s.get("x"), *(s.get("fixed") or {}))]
    if s["kind"] not in ("histogram", "time", "scatter"):
        if "x" not in s:
            s["x"] = left.pop(0) if left else "controller"
        if s["kind"] == "map" and "y_axis" not in s:
            if not left:
                raise Refused("a map needs two varied parameters")
            s["y_axis"] = left.pop(0)
            s.setdefault("panel", "controller" if many else None)
    if "group" not in s and s["kind"] != "map":
        s["group"] = "controller" if many and s.get("x") != "controller" else (left.pop(0) if left else None)
    if "panel" not in s and left:
        s["panel"] = left.pop(0) if sizes[left[0]] <= 9 else None
    if s["kind"] == "histogram" and not s.get("panel") and s.get("group"):
        n = len(p["labels"]) if s["group"] == "controller" else sizes[s["group"]]
        if n > 2:
            s["panel"], s["group"] = s["group"], None
    s.setdefault("spread", "sd")
    for k in ("x", "group", "panel", "y_axis"):
        if s.get(k) and s[k] != "controller" and s[k] not in p["varied"]:
            raise Refused(f"“{s[k]}” is not varied in this experiment (varied: {', '.join(p['varied']) or 'nothing'})")
    return s


def of_experiment(book, name, spec, form="svg"):
    """Draw one figure of an experiment: {image, caption, columns, rows, spec}."""
    d, p, rows, _stored = experiments.current(book, name)
    s = defaults(p, spec)
    want = [str(x) for x in experiments.seeds_wanted(p)]
    at = lambda c, k: c["label"] if k == "controller" else c["settings"].get(k)
    fixed = dict(s.get("fixed") or {})
    used = {s.get(k) for k in ("x", "group", "panel", "y_axis")}
    said = []
    for n in p["varied"]:
        if n in used:
            continue
        v = fixed.get(n, next((c["settings"].get(n) for c, _ in rows if c["settings"].get(n) is not None), None))
        fixed[n] = v
        said.append(f"{param_label(n, p['parameters'], False)} = {fmt(v)}")
    if len(p["labels"]) > 1 and "controller" not in used:
        fixed.setdefault("controller", p["labels"][0])
        said.append(f"controller: {fixed['controller']}")
    rows = [(c, e) for c, e in rows if e and all(at(c, k) == v or (k != "controller" and at(c, k) is None) for k, v in fixed.items())]
    if not any(any(x in e["trials"] for x in want) for _, e in rows):
        raise Refused("no result yet: run the experiment first")
    order = lambda k: list(dict.fromkeys(at(c, k) for c, _ in rows)) if k else [None]
    say = lambda k, v: str(v) if k == "controller" else ("–" if v is None else fmt(v))
    values = lambda e, what: [v for v in (experiments.value_of(e, x, what, p['fitness']) for x in want if x in e["trials"]) if math.isfinite(v)]
    ys = s["y"]
    y_label = s.get("y_label") or (ys if ys in p["measures"] or s["kind"] == "time" else ys.replace("'", ""))
    groups, panels = order(s.get("group")), order(s.get("panel"))
    if len(groups) > 8:
        raise Refused(f"{len(groups)} curves cannot be told apart; use “{s['group']}” for the horizontal axis or for panels")
    if len(panels) > 12:
        raise Refused(f"{len(panels)} panels are too many")
    table, columns, ns = [], [], set()
    with LOCK, matplotlib.rc_context(STYLE):
        fig, axes = axes_grid(len(panels))
        for ax, pv in zip(axes, panels):
            here = [(c, e) for c, e in rows if not s.get("panel") or at(c, s["panel"]) == pv]
            if s.get("panel"):
                ax.set_title(f"{pv}" if s["panel"] == "controller" else f"{param_label(s['panel'], p['parameters'], False)} = {fmt(pv)}")
            base = {**({s["panel"]: pv} if s.get("panel") else {})}
            if s["kind"] in ("curve", "bars", "distribution"):
                xs_all = order(s["x"])
                numeric = s["kind"] == "curve" and all(isinstance(x, (int, float)) for x in xs_all)
                place = {x: (x if numeric else i) for i, x in enumerate(sorted(xs_all) if all(isinstance(x, (int, float)) for x in xs_all) else xs_all)}
                columns = [*base, *([s["group"]] if s.get("group") else []), s["x"], "n", "mean", "SD", "95% interval ±"]
                width = min(0.8 / len(groups), 0.34)
                for g, gv in enumerate(groups):
                    pts = []
                    for c, e in here:
                        if s.get("group") and at(c, s["group"]) != gv:
                            continue
                        x = at(c, s["x"])
                        v = values(e, ys)
                        q = experiments.summary(v)
                        if not q["n"]:
                            continue
                        ns.add(q["n"])
                        table.append([*base.values(), *([gv] if s.get("group") else []), x, q["n"], q["mean"], q["sd"], q["ci"]])
                        pts.append((place[x], q["mean"], (q["ci"] if s["spread"] == "ci" else q["sd"]) or 0, v))
                    pts.sort(key=lambda t: t[0])
                    if not pts:
                        continue
                    colour, label = SERIES[g], say(s.get("group"), gv) if s.get("group") else None
                    px, py, pe = (np.array([t[i] for t in pts], float) for i in range(3))
                    pe = np.zeros_like(pe) if s["spread"] == "none" else pe
                    shift = (g - (len(groups) - 1) / 2) * width
                    if s["kind"] == "curve":
                        ax.errorbar(px, py, pe, color=colour, marker=MARKS[g], ms=6.5, mec="white", mew=1.1, capsize=2.5, elinewidth=1.1, label=label, zorder=3)
                    elif s["kind"] == "bars":
                        ax.bar(px + shift, py, width * 0.92, color=colour, label=label, zorder=2)
                        ax.errorbar(px + shift, py, pe, fmt="none", ecolor=INK, elinewidth=1, capsize=2.5, zorder=3)
                    else:
                        rng = np.random.default_rng(1)
                        for t in pts:
                            ax.scatter(t[0] + shift + rng.uniform(-0.3, 0.3, len(t[3])) * width, t[3], s=11, color=colour, alpha=0.45, lw=0, zorder=2)
                        ax.errorbar(px + shift, py, pe, fmt="_", color=INK, ms=13, mew=1.8, elinewidth=1.2, capsize=0, zorder=4)
                        ax.scatter([], [], s=30, color=colour, label=label)
                if not numeric:
                    ax.set_xticks(list(place.values()), [say(s["x"], x) for x in place])
                    ax.set_xlim(-0.6, len(place) - 0.4)
                    if s["x"] == "controller" and len(place) > 2:
                        ax.tick_params(axis="x", labelrotation=18)
                ax.set_xlabel("" if s["x"] == "controller" else s.get("x_label") or param_label(s["x"], p["parameters"]))
                if s.get("model"):
                    draw_model(book, ax, s, p, here, numeric, base, table, columns)
            elif s["kind"] == "histogram":
                every = [v for _, e in rows for v in values(e, ys)]
                lo, hi = (min(every), max(every)) if every else (0, 1)
                bins = np.linspace(lo, hi if hi > lo else lo + 1, int(s.get("bins") or 20) + 1)
                columns = [*base, *([s["group"]] if s.get("group") else []), "from", "to", "share of trials"]
                for g, gv in enumerate(groups):
                    v = [x for c, e in here if not s.get("group") or at(c, s["group"]) == gv for x in values(e, ys)]
                    ns.add(len(v))
                    h = np.histogram(v, bins)[0] / max(1, len(v))
                    ax.stairs(h, bins, fill=len(groups) == 1, color=SERIES[g], lw=1.8, alpha=1 if len(groups) > 1 else 0.85, label=say(s.get("group"), gv) if s.get("group") else None)
                    table += [[*base.values(), *([gv] if s.get("group") else []), float(a), float(b), float(q)] for a, b, q in zip(bins, bins[1:], h)]
                ax.set_xlabel(y_label)
            elif s["kind"] == "map":
                xs, vs = sorted(order(s["x"])), sorted(order(s["y_axis"]))
                z = np.full((len(vs), len(xs)), np.nan)
                columns = [*base, s["x"], s["y_axis"], "n", "mean", "SD"]
                for c, e in here:
                    q = experiments.summary(values(e, ys))
                    if q["n"]:
                        ns.add(q["n"])
                        z[vs.index(at(c, s["y_axis"])), xs.index(at(c, s["x"]))] = q["mean"]
                        table.append([*base.values(), at(c, s["x"]), at(c, s["y_axis"]), q["n"], q["mean"], q["sd"]])
                image = ax.pcolormesh(np.arange(len(xs) + 1), np.arange(len(vs) + 1), z, cmap=DEPTHS, vmin=s.get("y_from"), vmax=s.get("y_to"), edgecolors="white", lw=1.5)
                if len(xs) * len(vs) <= 80:
                    mid = np.nanmean([np.nanmin(z), np.nanmax(z)])
                    for i in range(len(vs)):
                        for j in range(len(xs)):
                            if np.isfinite(z[i, j]):
                                ax.text(j + 0.5, i + 0.5, fmt(float(z[i, j])), ha="center", va="center", fontsize=8.5, color="white" if z[i, j] > mid else INK)
                ax.set_xticks(np.arange(len(xs)) + 0.5, [fmt(x) for x in xs], rotation=45 if len(xs) > 10 else 0)
                ax.set_yticks(np.arange(len(vs)) + 0.5, [fmt(x) for x in vs])
                ax.grid(False)
                ax.set_xlabel(param_label(s["x"], p["parameters"]))
                if ax is axes[0]:
                    ax.set_ylabel(param_label(s["y_axis"], p["parameters"]))
                fig.colorbar(image, ax=ax, label=y_label if ax is axes[-1] else None)
            elif s["kind"] == "time":
                columns = [*base, *([s["group"]] if s.get("group") else []), "time (s)", "n", "mean", "SD"]
                for g, gv in enumerate(groups):
                    for c, e in here:
                        if s.get("group") and at(c, s["group"]) != gv:
                            continue
                        q = e.get("series")
                        if not q:
                            raise Refused("this experiment kept no measures over time: set “Record over time” and run it again")
                        names = {n: i for i, n in enumerate(q["names"])}
                        y = spec.get("y") or next(iter(names))
                        y_label = s.get("y_label") or y.replace("'", "")
                        runs = [q["trials"][x] for x in want if x in q["trials"]]
                        if y in names:
                            m = np.array([r[names[y]] for r in runs], float)
                        else:
                            from .formula import evaluate

                            m = np.array([[evaluate(y, dict(zip(names, col))) for col in zip(*r)] for r in runs], float)
                        t, mean, sd = np.array(q["t"], float), np.nanmean(m, 0), np.nanstd(m, 0, ddof=1) if len(m) > 1 else np.zeros(m.shape[1])
                        ns.add(len(m))
                        ax.plot(t / 60, mean, color=SERIES[g], label=say(s.get("group"), gv) if s.get("group") else None, zorder=3)
                        if s["spread"] != "none":
                            ax.fill_between(t / 60, mean - sd, mean + sd, color=SERIES[g], alpha=0.13, lw=0)
                        table += [[*base.values(), *([gv] if s.get("group") else []), float(a), len(m), float(b), float(c2)] for a, b, c2 in zip(t, mean, sd)]
                        break
                ax.set_xlabel("Time (min)")
            else:  # scatter: one point per trial, two measures
                other = s.get("x_measure") or p["measures"][min(1, len(p["measures"]) - 1)]
                columns = [*base, *([s["group"]] if s.get("group") else []), other, ys]
                if len(groups) > 3:
                    raise Refused("points of more than three groups cannot be told apart; use panels")
                for g, gv in enumerate(groups):
                    pts = [(experiments.value_of(e, x, other, p['fitness']), experiments.value_of(e, x, ys, p['fitness'])) for c, e in here if not s.get("group") or at(c, s["group"]) == gv for x in want if x in e["trials"]]
                    ns.add(len(pts))
                    if pts:
                        ax.scatter(*zip(*pts), s=22, color=SERIES[g], marker=MARKS[g], alpha=0.6, lw=0, label=say(s.get("group"), gv) if s.get("group") else None)
                    table += [[*base.values(), *([gv] if s.get("group") else []), a, b] for a, b in pts]
                ax.set_xlabel(s.get("x_label") or other)
            if s["kind"] != "map":
                if ax is axes[0] or len(panels) > 3 and ax in axes[::3]:
                    ax.set_ylabel("Share of trials" if s["kind"] == "histogram" else y_label)
                limits(ax, s)
        if s["kind"] in ("curve", "bars", "time", "histogram") and s.get("y_from") is None and not s.get("log_y"):
            low = min((r[columns.index("mean")] - (r[columns.index("SD")] or 0) for r in table if r[columns.index("mean")] is not None), default=0) if "mean" in columns else 0
            if low >= 0:
                axes[0].set_ylim(bottom=0)
        legend(fig, axes[0], max(len(axes[0].get_legend_handles_labels()[1]), 0 if not s.get("group") else len(groups)), None if s.get("group") in (None, "controller") else param_label(s["group"], p["parameters"], False))
        image, axes = output(fig, form)
    n = f"n = {min(ns)}" if len(ns) == 1 else f"n = {min(ns)} to {max(ns)}"
    what = {"curve": "Mean", "bars": "Mean", "map": "Mean", "time": "Mean over the trials", "distribution": "One dot per trial; the line is the mean", "histogram": "Share of trials", "scatter": "One point per trial"}[s["kind"]]
    spread = {"sd": " ± SD", "ci": " ± 95% confidence interval", "none": ""}[s["spread"]] if s["kind"] in ("curve", "bars", "time", "distribution") else ""
    per = "trials per condition" if s["kind"] != "histogram" else "trials per histogram"
    names = ", ".join(p["labels"]) if s.get("group") != "controller" and "controller" not in fixed else ""
    caption = f"{what}{spread}, {n} {per}. Task: {title(p['task'])}" + (f"; controller: {names}" if names and len(p["labels"]) == 1 else "") + (f"; {'; '.join(said)}" if said else "") + "."
    if d.get("noise", "standard") != "standard":
        caption += f" Noise: {d['noise']}."
    if s.get("model") and s["kind"] == "curve":
        caption += f" Dashed: model {title(s['model']['path'])}, {s['model'].get('y')}."
    if d.get("vary") is not None:
        done = experiments.progress(book, name)
        if done["old_simulator"]:
            caption += " Some trials were made with an earlier version of the simulator."
        elif done["done"] < done["wanted"]:
            caption += f" Incomplete: {done['done']:,} of {done['wanted']:,} trials done."
    return {"image": image, "axes": axes, "caption": caption, "columns": [param_label(c, p["parameters"], False) if "." in c else c for c in columns], "rows": table, "spec": s, "title": s.get("title") or ""}


def of_evolution(book, name, spec, form="svg", under_way=None):
    """How an evolution goes: one line per run over the generations."""
    from . import evolution

    s = {k: v for k, v in spec.items() if v not in (None, "")}
    s.setdefault("kind", "")
    if s["kind"] not in ("", "progress", "case"):
        raise Refused("kind is progress (share of successes) or case (one case of the fitness function)")
    _design, e, _now = evolution.current(book, name)
    runs = {int(k): r["history"] for k, r in e.get("runs", {}).items()} | {int(k): h for k, h in (under_way or {}).items()}
    runs = {k: h for k, h in sorted(runs.items()) if h}
    if not runs:
        raise Refused("no generation is finished yet")
    cases = e.get("cases") or evolution.plan(book, json.loads(book.w.read(name)["text"]))["fitness"]["cases"]
    which = 0
    s["kind"] = s["kind"] or ("progress" if any(c.get("enough") is not None for c in cases) else "case")
    if s["kind"] == "case":
        labels = [c["measure"] for c in cases]
        which = labels.index(s["y"]) if s.get("y") in labels else 0
        s["y"] = labels[which]
    value = (lambda g: g[1]) if s["kind"] == "progress" else (lambda g: g[4][which] if g[4][which] is not None else np.nan)
    with LOCK, matplotlib.rc_context(STYLE):
        fig, (ax,) = axes_grid(1)
        for k, (r, h) in enumerate(runs.items()):
            done = str(r) in e.get("runs", {})
            ax.plot([g[0] + 1 for g in h], [value(g) for g in h], color=SERIES[0], lw=1.3, alpha=0.45 if len(runs) > 1 else 1, zorder=2, ls="-" if done or len(runs) == 1 else (0, (4, 2)))
        if len(runs) > 1:
            n = min(len(h) for h in runs.values())
            longest = max(len(h) for h in runs.values())
            # a run that ended early because it had solved the task keeps its last value
            m = np.array([[value(h[min(i, len(h) - 1)]) for i in range(longest)] for r, h in runs.items() if str(r) in e.get("runs", {}) or len(h) == longest] or [[value(h[i]) for i in range(n)] for h in runs.values()], float)
            ax.plot(np.arange(m.shape[1]) + 1, np.nanmean(m, 0), color=INK, lw=2.2, zorder=3, label="mean of the runs")
            ax.plot([], [], color=SERIES[0], alpha=0.5, lw=1.3, label="each run")
            legend(fig, ax, 2)
        c = cases[which]
        ax.set(xlabel="Generation", ylabel=s.get("y_label") or ("Successful trials of the best (share)" if s["kind"] == "progress" else c["measure"]))
        if s["kind"] == "progress":
            ax.set_ylim(0, 1.03)
        elif c.get("enough") is not None:
            s.setdefault("reference", {"value": c["enough"], "label": "enough"})
        limits(ax, s)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        image, axes = output(fig, form)
    rows = [[r, g[0] + 1, g[1], g[2], g[3], *g[4]] for r, h in runs.items() for g in h]
    d = e.get("content") or json.loads(book.w.read(name)["text"])
    caption = f"{'Share of successful trials' if s['kind'] == 'progress' else cases[which]['measure'] + ', mean over the trials'} of the best controller at each generation, on the {d.get('trials', 5)} trials of that generation; {len(runs)} independent run{'s' if len(runs) > 1 else ''}. Fitness: {d.get('fitness')}; task: {title(d['task']['path'])}."
    if len(runs) > 1:
        caption += " Dashed: still running." if any(str(r) not in e.get("runs", {}) for r in runs) else ""
    return {"image": image, "axes": axes, "caption": caption, "columns": ["run", "generation", "best, share of successes", "mean, share of successes", "trials so far", *(c["measure"] for c in cases)], "rows": rows, "spec": s, "title": s.get("title") or ""}


def draw_model(book, ax, s, p, here, numeric, base, table, columns):
    """The curve of a model over the points of an experiment."""
    if s["kind"] != "curve" or not numeric:
        raise Refused("a model can be drawn over a curve whose horizontal axis is a number")
    m = s["model"]
    model = models.load(book, m.get("path") or "")
    x = m.get("x") or s["x"].split(".", 1)[1]
    pts = [c["settings"][s["x"]] for c, _ in here]
    xs = np.geomspace(min(pts), max(pts), 120) if s.get("log_x") else np.linspace(min(pts), max(pts), 120)
    values = dict(m.get("values") or {})
    if m.get("configuration"):
        values = {**book.configuration(m["path"], m["configuration"])["values"], **values}
    lines = [(None, values)]
    by = m.get("group")  # a parameter of the model that follows the colours of the experiment
    if by and s.get("group"):
        lines = [(gv, {**values, by: gv}) for gv in dict.fromkeys(c["settings"].get(s["group"]) for c, _ in here) if gv is not None]
    for k, (gv, v) in enumerate(lines):
        ax.plot(xs, model.curve(m.get("y") or "", x, xs, v, m.get("until")), color=SERIES[k] if gv is not None else INK, lw=1.5, ls=(0, (5, 2.5)), zorder=2, label=None if gv is not None and k else m.get("label") or "model")


# ---------------------------------------------------------------------------------------------- models


def of_model(book, path, spec, values=None, form="svg", model=None):
    """Draw one figure of a model: {image, caption, columns, rows, spec}. `values` replace parameter values."""
    model = model or models.load(book, path)
    s = {k: v for k, v in spec.items() if v not in (None, "")}
    s.setdefault("kind", "time" if model.rates and not s.get("x") else "curve")
    if s["kind"] not in MODEL_KINDS:
        raise Refused(f"kind is one of {', '.join(MODEL_KINDS)}")
    fixed = {**(s.get("values") or {}), **(values or {})}
    outputs = [*model.rates, *model.definitions]
    ys = s.get("y") or ([*model.rates] if s["kind"] == "time" else [outputs[-1]] if outputs else [])
    ys = [ys] if isinstance(ys, str) else list(ys)
    if s["kind"] == "steady":
        ys = ys[:1] if ys and ys[0] in model.rates else list(model.rates)[:1]
    if not ys or len(ys) > 8:
        raise Refused("choose between one and eight quantities to draw")
    par = {f"m.{k}": v for k, v in model.parameters.items()}
    lab = lambda n: s.get("x_label") or param_label(f"m.{n}", par)
    s["y"] = ys

    def span(name, a="from", b="to"):
        q = model.parameters.get(name) or {}
        lo, hi = s.get(a, q.get("low")), s.get(b, q.get("high"))
        v = q.get("value")
        lo = 0.0 if lo is None else float(lo)
        hi = (2 * float(v) if v else 1.0) if hi is None else float(hi)
        if hi <= lo:
            raise Refused(f"{name}: the range goes from low to high")
        return lo, hi

    group = s.get("group") or {}
    lines = [(None, fixed)] if not group.get("parameter") else [(v, {**fixed, group["parameter"]: float(v)}) for v in group.get("values") or []]
    if len(lines) * len(ys) > 8:
        raise Refused("more than eight curves cannot be told apart")
    columns, table = [], []
    with LOCK, matplotlib.rc_context(STYLE):
        fig, (ax,) = axes_grid(1)
        labels = 0
        if s["kind"] == "map":
            x, v = s.get("x"), s.get("y_axis")
            if not x or not v:
                raise Refused("a map needs two parameters, x and y_axis")
            (a, b), (c, d) = span(x), span(v, "y_low", "y_high")
            n = min(200, int(s.get("points") or 80))
            xs, vs = np.linspace(a, b, n), np.linspace(c, d, n)
            e = model.expression(ys[0])
            if model.moves(e):
                xs, vs = xs[:: max(1, n // 25)], vs[:: max(1, n // 25)]
            z = np.array([model.curve(ys[0], x, xs, {**fixed, v: float(q)}, s.get("until")) for q in vs])
            image = ax.pcolormesh(xs, vs, z, cmap=DEPTHS, shading="nearest", rasterized=True)
            fig.colorbar(image, ax=ax, label=s.get("y_label") or ys[0])
            ax.set(xlabel=lab(x), ylabel=param_label(f"m.{v}", par))
            ax.grid(False)
            columns, table = [x, v, ys[0]], [[float(p), float(q), float(z[j, i])] for j, q in enumerate(vs) for i, p in enumerate(xs)]
            caption = f"{ys[0]} for {x} and {v}"
        elif s["kind"] == "time":
            until = float(s.get("until") or model.settings.get("until") or 1000)
            columns = [*([group["parameter"]] if group.get("parameter") else []), "t", *ys]
            for g, (gv, v) in enumerate(lines):
                t, found = model.solve(v, until, int(s.get("points") or 300))
                env = model.env(v, **found, t=t)
                cols = [np.broadcast_to(np.asarray(latex.value(model.expression(y), env), float), t.shape) for y in ys]
                for k, (y, c) in enumerate(zip(ys, cols)):
                    ax.plot(t, c, color=SERIES[labels % 8], label=" · ".join(filter(None, [y if len(ys) > 1 or gv is None else None, f"{group.get('parameter')} = {fmt(gv)}" if gv is not None else None])))
                    labels += 1
                table += [[*([gv] if gv is not None else []), float(t[i]), *(float(c[i]) for c in cols)] for i in range(0, len(t), max(1, len(t) // 100))]
            ax.set(xlabel=s.get("x_label") or "Time (s)", ylabel=s.get("y_label") or ", ".join(ys))
            caption = f"{', '.join(ys)} over time"
        else:
            x = s.get("x")
            if not x:
                raise Refused("say which parameter is on the horizontal axis (x)")
            a, b = span(x)
            log = s.get("scale") == "log" or s.get("log_x")
            if log and a <= 0:
                raise Refused("a logarithmic axis starts above 0")
            n = int(s.get("points") or 200)
            if s["kind"] == "steady":
                n = min(n, 160)
            xs = np.geomspace(a, b, n) if log else np.linspace(a, b, n)
            if s["kind"] == "steady":
                y = ys[0]
                columns = [x, y, "stable"]
                for q in xs:
                    for st in model.steady({**fixed, x: float(q)}, seeds=24):
                        table.append([float(q), st["states"][y], st["stable"]])
                for stable, colour, name in ((True, SERIES[0], "stable"), (False, SERIES[1], "unstable")):
                    pts = [(r[0], r[1]) for r in table if r[2] is stable]
                    if pts:
                        ax.scatter(*zip(*pts), s=9, color=colour, lw=0, label=name)
                        labels += 1
                caption = f"Steady states of {y} for {x}"
            else:
                if any(model.moves(model.expression(y)) for y in ys):
                    xs = xs[:: max(1, n // 60)]
                columns = [*([group["parameter"]] if group.get("parameter") else []), x, *ys]
                for g, (gv, v) in enumerate(lines):
                    cols = [model.curve(y, x, xs, v, s.get("until")) for y in ys]
                    for y, c in zip(ys, cols):
                        ax.plot(xs, c, color=SERIES[labels % 8], label=" · ".join(filter(None, [y if len(ys) > 1 or gv is None else None, f"{group.get('parameter')} = {fmt(gv)}" if gv is not None else None])))
                        labels += 1
                    table += [[*([gv] if gv is not None else []), float(xs[i]), *(float(c[i]) for c in cols)] for i in range(0, len(xs), max(1, len(xs) // 100))]
                caption = f"{', '.join(ys)} for {x}"
            ax.set(xlabel=lab(x), ylabel=s.get("y_label") or ", ".join(ys))
            if log:
                ax.set_xscale("log")
        if s["kind"] != "map":
            limits(ax, {**s, "log_x": False})
            legend(fig, ax, labels)
        image, axes = output(fig, form)
    shown = {s.get("x"), s.get("y_axis"), group.get("parameter")}
    others = [f"{k} = {fmt(float(fixed.get(k, (model.parameters.get(k) or {}).get('value') or 0)))}" for k in model.needed() if k not in shown]
    return {"image": image, "axes": axes, "caption": caption + (f". {', '.join(others)}." if others else "."), "columns": columns, "rows": table, "spec": s, "title": s.get("title") or ""}
