"""Mathematical models: LaTeX that is computed.

A model is a folder: model.tex, the text with its equations, and model.json, the values and ranges of its parameters
and the plots asked for. Equations on lines of their own define quantities (y = ...), functions (f(x) = ...),
differential equations (dx/dt = ...) and starting values (x(0) = ...). Everything else is shown and not computed.
"""

import json
import math

import numpy as np

from . import latex
from .latex import Unreadable
from .workspace import Refused

EMPTY = {"parameters": {}, "states": {}, "plots": []}


class Env:
    """The value of every quantity, computed when it is asked for."""

    def __init__(self, model, given, trail=()):
        self.m, self.given, self.trail = model, given, trail

    def __call__(self, n):
        if n in self.given:
            return self.given[n]
        if n in self.m.definitions:
            if n in self.trail:
                raise Refused(f"{n} is defined by itself")
            return latex.value(self.m.definitions[n], Env(self.m, self.given, (*self.trail, n)))
        if n in self.m.parameters and self.m.parameters[n].get("value") is not None:
            return float(self.m.parameters[n]["value"])
        if n == "e":
            return math.e
        if n == "pi":
            return math.pi
        raise Refused(f"{n} has no value yet")

    def bind(self, more):
        return Env(self.m, {**self.given, **more}, self.trail)

    def function(self, n):
        if n not in self.m.functions:
            raise Refused(f"the function {n} is not defined")
        args, body = self.m.functions[n]
        return lambda *v: latex.value(body, self.bind(dict(zip(args, v))))


class Model:
    def __init__(self, text, settings=None):
        self.settings = {**EMPTY, **(settings or {})}
        self.parameters = self.settings["parameters"]
        self.equations, self.definitions, self.functions, self.rates, self.starts = [], {}, {}, {}, {}
        self.parts = latex.pieces(text)
        self.html = []
        rows = []
        for kind, body, line in self.parts:
            if kind == "text":
                self.html.append({"html": latex.text_html(body)})
                continue
            entry = {"latex": body, "line": line, "kind": "shown", "name": None, "note": None}
            try:
                box = latex.parse(body)
                entry["html"] = latex.mathml(box, True)
                rows.append((entry, box[1]))
            except Unreadable as e:
                entry.update(html=None, note=str(e), kind="unreadable")
            self.equations.append(entry)
            self.html.append({"equation": len(self.equations) - 1})
        # first what each line defines, so that f(x) is a function and x(t) a state wherever they are used
        heads = []
        for entry, items in rows:
            while items and items[-1] in (("op", ","), ("op", "."), ("op", ";")):
                items = items[:-1]
            cut = next((i for i, b in enumerate(items) if b == ("op", "=")), None)
            if cut is None:
                entry["note"] = "no = sign: shown, not computed"
                continue
            left, right = items[:cut], items[cut + 1 :]
            more = next((i for i, b in enumerate(right) if b in (("op", "="), ("op", "≈"))), None)
            head = self._head(left)
            if head is None:
                entry["note"] = "the left side is not a single quantity: shown, not computed"
                continue
            entry.update(kind=head[0], name=head[1])
            heads.append((entry, head, right if more is None else right[:more]))
        functions = {h[1] for _, h, _ in heads if h[0] == "function"}
        states = {h[1] for _, h, _ in heads if h[0] == "rate"}
        for entry, head, right in heads:
            try:
                body = latex.Reading(right, functions, states).all()
            except Unreadable as e:
                entry.update(kind="shown", note=f"{e}: shown, not computed")
                continue
            kind, name = head[0], head[1]
            table = {"definition": self.definitions, "function": self.functions, "rate": self.rates, "start": self.starts}[kind]
            if name in table:
                entry["note"] = f"{name} is defined twice; the first one is used"
                continue
            table[name] = (head[2], body) if kind == "function" else body
        self.functions = {k: v for k, v in self.functions.items()}
        for entry in self.equations:
            if entry["kind"] == "start" and entry["name"] not in self.rates:
                entry.update(kind="shown", note="a value at 0 for a quantity without a differential equation")
                self.starts.pop(entry["name"], None)

    @staticmethod
    def _head(left):
        """What the left side of an equation defines: (kind, name, arguments)."""
        left = [b for b in latex.Reading.open(left) if b[0] != "space"]
        if len(left) == 1 and left[0][0] == "frac":
            top, bottom = (latex.Reading.open(x[1] if x[0] == "row" else [x]) for x in left[0][1:3])
            is_d = lambda b: b in (("sym", "d"), ("word", "d", "mathrm"), ("op", "∂"))
            if len(top) >= 2 and is_d(top[0]) and len(bottom) == 2 and is_d(bottom[0]) and bottom[1] == ("sym", "t"):
                n = latex.name_of(top[1]) if len(top) == 2 or top[2] == ("op", "(") else None
                return ("rate", n) if n else None
        if len(left) == 1 and left[0][0] == "accent" and left[0][1] == "dot":
            n = latex.name_of(left[0][2])
            return ("rate", n) if n else None
        n = latex.name_of(left[0]) if left else None
        if n is None:
            return None
        if len(left) == 1:
            return ("definition", n)
        if left[1] == ("op", "(") and left[-1] == ("op", ")"):
            inside = left[2:-1]
            if inside == [("num", "0")]:
                return ("start", n)
            args, now = [], []
            for b in [*inside, ("op", ",")]:
                if b == ("op", ","):
                    a = latex.name_of(("row", now)) if now else None
                    if a is None:
                        return None
                    args.append(a)
                    now = []
                else:
                    now.append(b)
            return ("function", n, args)
        return None

    # ------------------------------------------------------------------------------------------ what it needs

    def needed(self):
        """The quantities that need a value from the user."""
        out = set()
        for e in [*self.definitions.values(), *self.rates.values(), *self.starts.values()]:
            out |= latex.names_in(e)
        for args, body in self.functions.values():
            out |= latex.names_in(body, tuple(args))
        out = {n for n in out if isinstance(n, str)}
        return sorted(out - set(self.definitions) - set(self.rates) - {"t", "e", "pi"}, key=str.lower)

    def env(self, values=None, **given):
        for k in values or {}:
            if k not in self.parameters and k not in self.needed():
                raise Refused(f"the model has no parameter {k}")
        return Env(self, {**{k: float(v) for k, v in (values or {}).items()}, **given})

    def expression(self, text):
        """A quantity of the model by name, or a formula in LaTeX over its quantities."""
        if text in self.definitions or text in self.rates or text in self.parameters:
            return ("name", text)
        try:
            return latex.expression(text, self.functions, self.rates)
        except Unreadable as e:
            raise Refused(f"cannot compute “{text}”: {e}") from None

    def moves(self, e):
        """Whether an expression depends on a state, through definitions."""
        seen, todo = set(), {n for n in latex.names_in(e) if isinstance(n, str)}
        while todo:
            n = todo.pop()
            if n in self.rates or n == "t":
                return True
            if n in seen:
                continue
            seen.add(n)
            if n in self.definitions:
                todo |= {x for x in latex.names_in(self.definitions[n]) if isinstance(x, str)}
        return False

    # ------------------------------------------------------------------------------------------ over time

    def start_of(self, env):
        out = []
        for s in self.rates:
            given = (self.settings["states"].get(s) or {}).get("start")
            out.append(float(latex.value(self.starts[s], env)) if s in self.starts else float(given if given is not None else 0.0))
        return np.array(out)

    def solve(self, values, until, points=200):
        """The states over time: (times, {state: values})."""
        from scipy.integrate import solve_ivp

        if not self.rates:
            raise Refused("this model has no differential equation")
        env, names = self.env(values), list(self.rates)

        def rate(t, y):
            e = env.bind({**dict(zip(names, y)), "t": t})
            return [float(latex.value(self.rates[n], e)) for n in names]

        ts = np.linspace(0, until, points)
        r = solve_ivp(rate, (0, until), self.start_of(env), method="LSODA", t_eval=ts, rtol=1e-7, atol=1e-9)
        if not r.success:
            raise Refused(f"the equations could not be solved: {r.message}")
        return r.t, dict(zip(names, r.y))

    def steady(self, values, seeds=60):
        """The steady states: [{states, stable}], searched between the lowest and highest value of each state."""
        from scipy.optimize import brentq, fsolve

        env, names = self.env(values), list(self.rates)
        if not names:
            raise Refused("this model has no differential equation")
        bounds = [((self.settings["states"].get(n) or {}).get("low", 0.0), (self.settings["states"].get(n) or {}).get("high", 1.0)) for n in names]
        rate = lambda y: np.array([float(latex.value(self.rates[n], env.bind({**dict(zip(names, y)), "t": 0.0}))) for n in names])
        found = []
        if len(names) == 1:
            lo, hi = bounds[0]
            xs = np.linspace(lo, hi, 601)
            fs = np.broadcast_to(np.asarray(latex.value(self.rates[names[0]], env.bind({names[0]: xs, "t": 0.0})), float), xs.shape)
            for a, b, fa, fb in zip(xs, xs[1:], fs, fs[1:]):
                if fa == 0:
                    found.append(np.array([a]))
                elif np.isfinite(fa) and np.isfinite(fb) and fa * fb < 0:
                    found.append(np.array([brentq(lambda x: rate([x])[0], a, b)]))
            if fs[-1] == 0:
                found.append(np.array([xs[-1]]))
        else:
            rng = np.random.default_rng(1)
            for k in range(seeds):
                y0 = [lo + (hi - lo) * (rng.random() if k else 0.5) for lo, hi in bounds]
                with np.errstate(all="ignore"):
                    y, _i, ok, _m = fsolve(rate, y0, full_output=True)
                size = [abs(hi - lo) or 1 for lo, hi in bounds]
                inside = all(lo - 1e-6 * s <= v <= hi + 1e-6 * s for v, (lo, hi), s in zip(y, bounds, size))
                if ok == 1 and inside and np.all(np.abs(rate(y)) < 1e-6) and not any(np.all(np.abs(y - z) < 1e-4 * np.array(size)) for z in found):
                    found.append(y)
        out = []
        for y in found:
            n, jac = len(y), np.zeros((len(y), len(y)))
            for j in range(n):
                h = 1e-6 * max(1e-3, abs(y[j]))
                up, down = np.array(y), np.array(y)
                up[j] += h
                down[j] -= h
                jac[:, j] = (rate(up) - rate(down)) / (2 * h)
            stable = bool(np.all(np.linalg.eigvals(jac).real < 0)) if np.all(np.isfinite(jac)) else None
            out.append({"states": dict(zip(names, map(float, y))), "stable": stable})
        return sorted(out, key=lambda s: tuple(s["states"].values()))

    # ------------------------------------------------------------------------------------------ values and curves

    def at(self, text, values, until=None):
        """One number: a quantity, taken after a long time when it depends on the states."""
        e = self.expression(text)
        if self.moves(e):
            t, ys = self.solve(values, until or self.settings.get("until") or 1000.0, 3)
            return float(latex.value(e, self.env(values, **{n: float(y[-1]) for n, y in ys.items()}, t=float(t[-1]))))
        return float(np.asarray(latex.value(e, self.env(values)), float))

    def curve(self, y, x, xs, values=None, until=None):
        """y for each value of the parameter x."""
        e, xs = self.expression(y), np.asarray(xs, float)
        if x not in self.parameters and x not in self.needed():
            raise Refused(f"the model has no parameter {x}")
        if self.moves(e):
            return np.array([self.at(y, {**(values or {}), x: v}, until) for v in xs])
        out = np.asarray(latex.value(e, self.env({**(values or {})}, **{x: xs})), float)
        return np.broadcast_to(out, xs.shape).copy()

    def fit(self, y, x, xs, ys, names, values=None, errors=None):
        """Choose the values of `names` that bring y closest to measured points. Returns values, their errors and R²."""
        from scipy.optimize import least_squares

        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        if len(xs) <= len(names):
            raise Refused(f"{len(names)} parameters need more than {len(names)} points")
        w = 1 / np.maximum(np.asarray(errors, float), 1e-12) if errors is not None else np.ones(len(ys))
        limits = []
        for n in names:
            p = self.parameters.get(n) or {}
            if p.get("value") is None:
                raise Refused(f"give {n} a first value to start from")
            limits.append((float(p.get("low", -np.inf) if p.get("low") is not None else -np.inf), float(p.get("high", np.inf) if p.get("high") is not None else np.inf)))
        start = [min(max(float((values or {}).get(n, self.parameters[n]["value"])), lo), hi) for n, (lo, hi) in zip(names, limits)]
        scale = np.array([abs(s) or 1.0 for s in start])

        def off(q):
            v = self.curve(y, x, xs, {**(values or {}), **dict(zip(names, map(float, q * scale)))})
            return np.where(np.isfinite(v), (v - ys) * w, 1e6)

        r = least_squares(off, np.array(start) / scale, bounds=(np.array([a for a, _ in limits]) / scale, np.array([b for _, b in limits]) / scale))
        best = r.x * scale
        free = len(xs) - len(names)
        try:
            cov = np.linalg.inv(r.jac.T @ r.jac) * (2 * r.cost / free)
            err = [float(v) for v in np.sqrt(np.diag(cov)) * scale]
        except np.linalg.LinAlgError:
            err = [None] * len(names)
        fitted = self.curve(y, x, xs, {**(values or {}), **dict(zip(names, map(float, best)))})
        total = float(np.sum((ys - ys.mean()) ** 2))
        return {"values": dict(zip(names, map(float, best))), "errors": dict(zip(names, err)), "r2": 1 - float(np.sum((ys - fitted) ** 2)) / total if total else None, "points": len(xs)}

    def same(self, a, b, draws=200):
        """Whether two formulas agree, tested with random values: a check of a derivation, not a proof."""
        ea, eb = self.expression(a), self.expression(b)
        names = sorted({n for e in (ea, eb) for n in latex.names_in(e) if isinstance(n, str)} - {"e", "pi"})
        rng, worst, used, against = np.random.default_rng(7), 0.0, 0, None
        for _ in range(draws):
            v = {}
            for n in names:
                p = self.parameters.get(n) or {}
                lo, hi = p.get("low"), p.get("high")
                lo, hi = (0.05, 5.0) if lo is None or hi is None else (lo, hi)
                v[n] = float(rng.uniform(lo, hi))
            env = Env(self, v)
            va, vb = (float(np.asarray(latex.value(e, env), float)) for e in (ea, eb))
            if not (math.isfinite(va) and math.isfinite(vb)):
                continue
            used += 1
            d = abs(va - vb) / max(1e-9, abs(va), abs(vb))
            if d > worst:
                worst, against = d, {**v, "first": va, "second": vb}
        return {"agree": used > 0 and worst < 1e-6, "tested": used, "largest_difference": worst, "worst_case": against if worst >= 1e-6 else None}


def settings_of(text):
    try:
        d = json.loads(text) if text and text.strip() else {}
    except ValueError as e:
        raise Refused(f"model.json is not valid JSON: {e}") from None
    return {**EMPTY, **d}


def load(book, path):
    doc = book.w.read(path)
    return Model(doc["text"], settings_of(doc["settings"]))


def describe(text, settings):
    s = settings_of(settings)
    m = Model(text, s)
    need = m.needed()
    return {
        "html": m.html, "equations": m.equations, "needed": need, "missing": [n for n in need if (s["parameters"].get(n) or {}).get("value") is None],
        "parameters": {n: s["parameters"].get(n) or {} for n in need} | {k: v for k, v in s["parameters"].items() if k not in need and k not in m.definitions},
        "states": {n: {"start": None, "low": 0, "high": 1, **(s["states"].get(n) or {}), "from_text": n in m.starts} for n in m.rates},
        "outputs": [*m.rates, *m.definitions], "functions": {k: v[0] for k, v in m.functions.items()}, "plots": s["plots"], "until": s.get("until") or 1000.0,
    }
