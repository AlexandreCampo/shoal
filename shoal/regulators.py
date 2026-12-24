"""Regulators: what decides, in an assembly, how much of each signal passes.

A regulator reads signals and gives a gain g to each thing it controls: a module, one output of a module, or the wires
of a gate. What passes is g times the signal. It is a neural network (weights, by name) or a state machine (a gain for
each state). See reference/networks and assemblies.md for how it is written.
"""

import ast
import math
import re

from . import language
from .workspace import Refused

MOST = 10  # the largest gain, as the engine's
TOOLS = {"time_in_state", "t_state", "time", "t", "dt", "pi", "noise", "noise2", "chance", "min", "max", "True", "False", *language.FUNCTIONS}


def is_number(x):
    return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x)


def read(assembly, given, activations):
    """Check the regulators of an assembly. {id: {reads: {signal: end}, delayed, switches: {target: node}, neurons, program}}.

    The nodes of a network are {bias, weights, activation, slope, memory}, those of a state machine {gains}."""
    a, out = assembly, {}
    switched = {w["to"][0]: "a wire" for w in a.wires if w["to"][1] == "active"}
    gates = {w["gate"] for w in a.wires if w["gate"]}
    if not isinstance(given, list):
        raise Refused(f"{a.name}: “regulators” is a list")
    for g in given:
        i = g.get("id", "") if isinstance(g, dict) else ""
        if not i.isidentifier() or i != i.lower() or i in ("in", "out", "sensor", "gate") or i in a.modules or i in out:
            raise Refused(f"{a.name}: “{i}” cannot name a regulator (lowercase letters, digits and _, not the name of a module)")
        reads = {}

        def signal(name, i=i, reads=reads):
            if name not in reads:
                reads[name] = a._end(name, True, f"{i} reads {name}")
            return reads[name]

        for r in g.get("reads") or []:
            signal(r)
        r = {"reads": reads, "neurons": {}, "program": None}
        if "states" in g:
            if g.get("neurons"):
                raise Refused(f"{a.name}: {i} is a state machine and has no neurons; its switches have a gain for each state")
            r["program"], r["inputs"] = machine(f"{a.name}: {i}", g, signal)
            r["switches"] = {k: gains(f"{a.name}: {i}, {k}", v, r["program"].states) for k, v in table(a, i, g, "switches").items()}
        else:
            r["neurons"] = {k: node(f"{a.name}: {i}, neuron {k}", v, activations, signal) for k, v in table(a, i, g, "neurons").items()}
            for k, n in r["neurons"].items():
                if not k.isidentifier():
                    raise Refused(f"{a.name}: “{k}” cannot name a neuron of {i}")
                for m in n["memory"]:
                    if m not in r["neurons"]:
                        raise Refused(f"{a.name}: {i}, neuron {k}: its memory names “{m}”, which is not a neuron of {i}")
            r["switches"] = {k: node(f"{a.name}: {i}, {k}", v, activations, lambda name, r=r, signal=signal: name in r["neurons"] or signal(name), switch=True) for k, v in table(a, i, g, "switches").items()}
        r["delayed"] = list(g.get("delayed") or [])
        for s in r["delayed"]:
            if s not in reads:
                raise Refused(f"{a.name}: {i}: “delayed” names {s}, which it does not read")
        for k in r["switches"]:
            module, _, port = k.partition(".")
            if module == "gate" and port:
                if port not in gates:
                    raise Refused(f"{a.name}: {i} switches {k}, but no wire has \"gate\": \"{port}\"")
            elif module not in a.modules:
                raise Refused(f"{a.name}: {i} switches “{module}”, which is not a module of this assembly")
            elif port and port not in {o["name"] for o in a.modules[module]["controller"].outputs}:
                raise Refused(f"{a.name}: {i} switches {k}, but {module} has no output “{port}”")
            if k in switched:
                raise Refused(f"{a.name}: {k} is switched by {switched[k]} and by {i}. Keep one.")
            switched[k] = i
        out[i] = r
    return out


def table(a, i, g, key):
    t = g.get(key) or {}
    if not isinstance(t, dict):
        raise Refused(f"{a.name}: the {key} of {i} are written {{NAME: {{…}}}}, not {t}")
    return {k: v if isinstance(v, dict) else {} for k, v in t.items()}


def node(who, v, activations, allowed, switch=False):
    """A neuron or a switch of a network: it adds up its bias and its weights times the signals, and answers with g."""
    n = {"bias": v.get("bias", 0), "weights": dict(v.get("weights") or {}), "activation": v.get("activation", "on/off"), "slope": v.get("slope", 1), "memory": dict(v.get("memory") or {})}
    if "gains" in v:
        raise Refused(f"{who}: gains are for a state machine; give this regulator “states”, or this switch a bias and weights")
    if n["activation"] not in activations:
        raise Refused(f"{who}: the activation is one of {', '.join(activations)}")
    if switch and n["memory"]:
        raise Refused(f"{who}: only neurons have a memory; let the switch read a neuron")
    if not is_number(n["slope"]) or not 0 < n["slope"] <= 1000 or ("slope" in v and n["activation"] != "sigmoid"):
        raise Refused(f"{who}: “slope” is a number from 0 to 1000, for a sigmoid. The steepest sigmoid is the activation “on/off”.")
    for name, x in (("bias", n["bias"]), *n["weights"].items(), *n["memory"].items()):
        if not is_number(x):
            raise Refused(f"{who}: {name} must be a number")
    for name in n["weights"]:
        allowed(name)
    return n


def gains(who, v, states):
    g = v.get("gains") or {}
    if set(v) - {"gains"}:
        raise Refused(f"{who}: in a state machine a switch is {{\"gains\": {{STATE: number}}}}; bias and weights are for a network")
    for s, x in g.items():
        if s not in states:
            raise Refused(f"{who}: there is no state “{s}” (there are {', '.join(states)})")
        if not is_number(x) or not 0 <= x <= MOST:
            raise Refused(f"{who}: the gain in state {s} goes from 0 to {MOST}")
    return {"gains": {s: float(g.get(s, 0)) for s in states}}


def condition(who, text, signal, names, parameters):
    """A condition in the words of the document, with the signals replaced by the names of the program's inputs."""
    try:
        tree = ast.parse(re.sub(r"(?<![\w.])in\.(?=[A-Za-z_])", "in_.", str(text).strip()), mode="eval")
    except SyntaxError as e:
        raise Refused(f"{who}: “{text}” is not a condition ({e.msg})") from None
    calls = {n.func for n in ast.walk(tree) if isinstance(n, ast.Call)}

    class Words(ast.NodeTransformer):
        def visit_Attribute(self, n):
            if not isinstance(n.value, ast.Name):
                raise Refused(f"{who}: signals are written MODULE.OUTPUT, sensor.NAME or in.NAME")
            s = f"{'in' if n.value.id == 'in_' else n.value.id}.{n.attr}"
            try:
                signal(s)
            except Refused as e:
                raise Refused(f"{who}: {str(e).split(': ', 1)[-1]}") from None
            return ast.Name(names.setdefault(s, f"signal_{len(names) + 1}"))

        def visit_Name(self, n):
            if n.id in parameters or n.id in TOOLS or n in calls:
                return n
            hint = f"write sensor.{n.id}" if n.id in language.SENSES or n.id in language.ARRAYS else "it is neither a parameter of the regulator nor a signal such as MODULE.OUTPUT or sensor.NAME"
            raise Refused(f"{who}: “{n.id}” is unknown here: {hint}")

    return ast.unparse(ast.fix_missing_locations(Words().visit(tree)))


def machine(who, g, signal):
    """The program of a state machine, and its inputs {signal: name}. Its outputs gain_1, gain_2… follow the switches.

    What a state hands over to acts at once: the gains are those of the new state in the step where the condition holds."""
    states, parameters, names = g["states"], g.get("parameters") or {}, {}
    if not isinstance(states, dict) or not states:
        raise Refused(f"{who}: “states” is {{STATE: [{{\"to\": STATE, \"when\": condition}}]}}, with at least one state")
    if not isinstance(parameters, dict):
        raise Refused(f"{who}: “parameters” is {{NAME: number}}")
    switches = g.get("switches") or {}
    lines, where = [], {}

    def put(text, place):
        lines.append(text)
        where[sum(x.count("\n") + 1 for x in lines[:-1]) + 1] = place

    for k, v in parameters.items():
        v = v if isinstance(v, dict) else {"value": v}
        if not is_number(v.get("value")) or not str(k).isidentifier():
            raise Refused(f"{who}: the parameter {k} needs a number")
        put(f"{k} = parameter({v['value']!r}, " + ", ".join(f"{x}={v[x]!r}" for x in ("about", "unit", "low", "high") if v.get(x) is not None) + ")", f"parameter {k}")
    exits = {}
    for s, go in states.items():
        if not str(s).isidentifier():
            raise Refused(f"{who}: “{s}” cannot name a state (lowercase letters, digits and _)")
        if not isinstance(go, list) or not all(isinstance(x, dict) and x.get("to") and x.get("when") not in (None, "") for x in go):
            raise Refused(f"{who}, state {s}: what follows it is written [{{\"to\": STATE, \"when\": condition}}]")
        for x in go:
            if x["to"] not in states:
                raise Refused(f"{who}, state {s}: it leads to “{x['to']}”, which is not a state")
        exits[s] = [(x["to"], condition(f"{who}, from {s} to {x['to']}", x["when"], signal, names, parameters)) for x in go]
    for x in names.values():
        put(f"{x} = input()", "signals")
    row = lambda s, pad: "".join(f"{pad}gain_{k + 1} = {float(((v or {}).get('gains') or {}).get(s, 0) or 0)!r}\n" for k, v in enumerate(switches.values()) if is_number(((v or {}).get("gains") or {}).get(s, 0))) or f"{pad}pass\n"
    first = next(iter(states))
    for k, v in enumerate(switches.values()):
        x = ((v or {}).get("gains") or {}).get(first, 0)
        put(f"gain_{k + 1} = output(\"level\", value={float(x) if is_number(x) else 0.0!r})", "switches")
    for s in states:
        put(f"@state\ndef {s}():", f"state {s}")
        for to, when in exits[s]:
            put(f"    if {when}:\n{row(to, '        ')}        return {to}", f"from {s} to {to}")
        put(row(s, "    ").rstrip("\n"), f"state {s}")
    try:
        return language.Program("\n".join(lines)), names
    except language.ProgramError as e:
        place = where.get(max((k for k in where if k <= (e.line or 0)), default=0), "")
        raise Refused(f"{who}{', ' + place if place else ''}: {re.sub(r'^Line [0-9]+: ', '', str(e))}") from None


def scaled(n):
    """The bias and the weights as the engine takes them: a slope multiplies all that a sigmoid adds up."""
    k = float(n["slope"]) if n["activation"] == "sigmoid" else 1.0
    return float(n["bias"]) * k, {s: float(x) * k for s, x in n["weights"].items()}, {s: float(x) * k for s, x in n["memory"].items()}


def exact_slope(n):
    """The slope to write a node with when its numbers come back from the engine: a power of two, which divides without
    rounding. The response is the same, because the weights make up for the difference."""
    return 2.0 ** round(math.log2(n["slope"])) if n["activation"] == "sigmoid" else 1.0
