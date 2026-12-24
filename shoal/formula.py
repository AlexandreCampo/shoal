"""Arithmetic written in task files and results, such as "=nest_x + distance * cos(angle)". Never executed as code."""

import ast
import math

FUNCTIONS = {k: getattr(math, k) for k in ("sin", "cos", "tan", "atan2", "sqrt", "exp", "log", "hypot", "floor", "ceil", "radians", "degrees")}
FUNCTIONS |= {"abs": abs, "min": min, "max": max, "round": round}
OPS = {
    ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b if b else math.nan,
    ast.Pow: lambda a, b: a**b, ast.Mod: lambda a, b: a % b, ast.FloorDiv: lambda a, b: a // b,
    ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
    ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b,
}


def evaluate(text, values):
    """The value of a formula. `values` gives the names; a name with spaces is written between [ ] or as a text."""
    try:
        tree = ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        raise ValueError(f"cannot read the formula {text!r}") from None

    def go(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        name = n.id if isinstance(n, ast.Name) else n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else None
        if name is not None:
            if name in values:
                return values[name]
            if name == "pi":
                return math.pi
            raise ValueError(f"the formula {text!r} uses `{name}`, which is not known here")
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](go(n.left), go(n.right))
        if isinstance(n, ast.UnaryOp):
            v = go(n.operand)
            return -v if isinstance(n.op, ast.USub) else (not v) if isinstance(n.op, ast.Not) else v
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            return OPS[type(n.ops[0])](go(n.left), go(n.comparators[0]))
        if isinstance(n, ast.BoolOp):
            vs = [go(v) for v in n.values]
            return all(vs) if isinstance(n.op, ast.And) else any(vs)
        if isinstance(n, ast.IfExp):
            return go(n.body) if go(n.test) else go(n.orelse)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FUNCTIONS and not n.keywords:
            return FUNCTIONS[n.func.id](*(go(a) for a in n.args))
        raise ValueError(f"the formula {text!r} can only use numbers, names, + - * / ** and {', '.join(sorted(FUNCTIONS))}")

    return go(tree)


def fill(value, names):
    """Replace every text that starts with "=" by its value, everywhere in a structure."""
    if isinstance(value, str) and value.startswith("="):
        v = evaluate(value[1:], names)
        return round(v, 10) if isinstance(v, float) else v
    if isinstance(value, list):
        return [fill(v, names) for v in value]
    if isinstance(value, dict):
        return {k: fill(v, names) for k, v in value.items()}
    return value
