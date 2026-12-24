"""Controllers written in Python: read a program and translate it for the engine.

A program is a short Python file. Its states are functions marked @state, and a state hands over to another with
`return other_state`. The file is never executed: it is read as a syntax tree, and only what the robots can do is
accepted. See reference/controllers.md for the language as the user sees it.
"""

import ast
import math

SENSES = {  # name: (group of senses the task must give, meaning)
    "t": (None, "own clock (s); robots share no clock"),
    "dt": (None, "length of a step, 0.1 s"),
    "t_state": (None, "time spent in this state (s)"),
    "type": (None, "own type, in swarms of several types"),
    "noise": (None, "random number between -1 and 1, new at each step"),
    "noise2": (None, "a second random number between -1 and 1"),
    "prox_x": ("proximity", "the proximity readings together as a vector, forward component (-1 to 1)"),
    "prox_y": ("proximity", "the proximity readings together as a vector, left component (-1 to 1)"),
    "prox_max": ("proximity", "largest proximity reading"),
    "heading": ("compass", "own heading (rad)"),
    "pheromone": ("pheromone", "strongest mark in front of the robot (0 to 1)"),
    "pheromone_dir": ("pheromone", "direction of that mark (rad, positive to the left)"),
    "ground": ("ground", "what the floor sensor reads: 0 outside the areas, otherwise the area's number"),
    "ground_value": ("ground", "value of the area under the robot"),
    "light": ("light", "light where the robot stands (0 to 1)"),
    "light_dir": ("light_direction", "direction of the lamp (rad, positive to the left)"),
    "carrying": ("gripper", "1 while the robot carries an item"),
    "odo_d": ("odometry", "movement in the last step, from the wheels: -1 to 1, 1 at full speed"),
    "odo_dth": ("odometry", "turning in the last step, from the wheels: -1 to 1, positive to the left, 1 at the fastest turn"),
    "obj_count": ("objects", "objects on the floor within reach"),
    "obj_dist": ("objects", "distance of the nearest object, 0 to 1: 1 is as far as objects are perceived"),
    "obj_bearing": ("objects", "direction of the nearest object (rad)"),
    "load_seen": ("load", "1 when the load is perceived"),
    "load_dist": ("load", "distance of the load, 0 to 1: 1 is as far as it is perceived"),
    "load_bearing": ("load", "direction of the load (rad)"),
    "battery": ("energy", "charge of the battery (0 to 1)"),
    "pad": ("energy", "1 on a free charging pad"),
    "id": ("identity", "own number; most tasks do not give it"),
    "msg_count": ("messages", "messages received, n / (n + 5)"),
    "msg_mean": ("messages", "mean of the messages received"),
    "msg_max": ("messages", "largest message received"),
    "msg_x": ("messages", "where messages come from, forward component"),
    "msg_y": ("messages", "where messages come from, left component"),
}
ARRAYS = {  # name[k]: (engine prefix, first, last, group, meaning)
    "prox": ("prox", 0, 7, "proximity", "proximity reading, 0 (nothing) to 1 (contact); 0 front, then every 45° to the left"),
    "field": ("field", 1, 4, "fields", "value of a field where the robot stands"),
    "msg_in": ("msg", 0, 7, "messages", "message received in each of 8 directions"),
    "msg_int": ("msg_int", 0, 7, "messages", "strength of the message received in each direction"),
}
ACTIONS = {
    "speed": (None, "forward speed, -1 to 1: 1 is full speed"),
    "turn": (None, "turning rate, -1 to 1, positive to the left: 1 is the fastest turn"),
    "led": ("led", "colour of the LED: 0 (off), 1, 2 or 3"),
    "grip": ("gripper", "1 closes the gripper, 0 opens it"),
    "deposit": ("pheromone", "amount of pheromone left in this step (0 to 1)"),
    "msg": ("messages", "message sent to the neighbours (-1 to 1)"),
    "observe": ("energy", "1 to read the fields, 0 to save energy"),
    "dock": ("energy", "1 to ask for a charging pad"),
}
ACTION_ARRAYS = {"msg_out": ("msg_out", 0, 7, "messages", "message sent in one of 8 directions")}
# The logic of a controller knows nothing of the body: orders and readings go from -1 to 1 or from 0 to 1, and are
# translated here. A program that says physical_units() keeps those of the simulator (m/s, rad/s, m).
PHYSICAL = {
    "vmax": "speed goes from -1 to 1 and 1 is full speed: for `speed = vmax` write `speed = 1`",
    "wmax": "turn goes from -1 to 1 and 1 is the fastest turn: for `turn = wmax` write `turn = 1`",
    "nb_range": "the distance of a neighbour goes from 0 to 1, and 1 is as far as neighbours are perceived",
}
SCALED = {
    "speed": "(speed / vmax)", "turn": "(turn / wmax)", "odo_d": "(odo_d / (vmax * dt))", "odo_dth": "(odo_dth / (wmax * dt))",
    "obj_dist": "(obj_dist / obj_range)", "load_dist": "(load_dist / load_range)",
    "prox_x": f"(prox_x / {1 + math.sqrt(2)!r})", "prox_y": f"(prox_y / {1 + math.sqrt(2)!r})",  # all sensors of one side at contact
}
ALIASES = {"time_in_state": "t_state", "time": "t"}
FUNCTIONS = {
    "abs": 1, "sqrt": 1, "exp": 1, "log": 1, "sin": 1, "cos": 1, "tan": 1, "atan2": 2, "floor": 1, "ceil": 1,
    "round": 1, "clamp": 3, "sign": 1, "wrap": 1, "logistic": 1, "hypot": 2, "rand": 0, "randn": 0,
}
NEIGHBOUR = {"dist": "neighbours", "bearing": "neighbours", "led": "neighbours", "heading": "neighbour_headings"}
AGGREGATES = {"count": "count", "sum": "sum", "mean": "mean", "min": "nmin", "max": "nmax", "nearest": "nearest"}
DECLARATIONS = ("parameter", "input", "output", "variable", "message")
RESERVED = (
    set(SENSES) | set(PHYSICAL) | set(ARRAYS) | set(ACTIONS) | set(ACTION_ARRAYS) | set(ALIASES) | set(FUNCTIONS) | set(DECLARATIONS)
    | {"pi", "min", "max", "sum", "count", "mean", "nearest", "chance", "entering", "physical_units", "obj_range", "load_range", "state", "neighbours", "nb", "robot",
       "true", "false", "then", "nmin", "nmax", "msg"}
)
BINARY = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Mod: "%", ast.Pow: "^"}
COMPARE = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}


class ProgramError(ValueError):
    """What is wrong in a program, with the line where it is."""

    def __init__(self, message, line=None):
        self.line = line
        super().__init__(f"Line {line}: {message}" if line else message)


def number(x):
    text = repr(float(x))
    return text[:-2] if text.endswith(".0") else text


def constant(node):
    """The value of a number written in a declaration, such as 0.5, -1, pi / 2 or None."""
    allowed = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}
    if isinstance(node, ast.Constant) and (node.value is None or isinstance(node.value, (int, float, str))):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -constant(node.operand)
    if isinstance(node, ast.Name) and node.id == "pi":
        return math.pi
    if isinstance(node, ast.BinOp) and type(node.op) in allowed:
        return allowed[type(node.op)](constant(node.left), constant(node.right))
    raise ProgramError("write a plain number here", node.lineno)


class Program:
    """A controller read from its source: what it declares, its states, and its translation for the engine."""

    def __init__(self, source):
        self.source = source
        self.description = ""
        self.parameters, self.inputs, self.outputs, self.variables, self.messages = {}, {}, {}, {}, {}
        self.machines, self.states, self.functions, self.locals = {}, {}, {}, set()
        self.senses, self.uses, self.transitions = set(), set(), []
        self._loop, self._names, self._neighbour = {}, {}, None
        try:
            tree = ast.parse(source)
        except SyntaxError as e:
            raise ProgramError(f"this is not valid Python ({e.msg})", e.lineno) from None
        self.description = ast.get_docstring(tree) or ""
        says = lambda n: isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name) and n.value.func.id == "physical_units" and not n.value.args
        self.physical = any(says(n) for n in tree.body)
        for k, node in enumerate(tree.body):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) or says(node):
                continue
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if isinstance(node, ast.ImportFrom) and node.module == "robot":
                    continue
                raise ProgramError("a controller cannot import anything (`from robot import *` is accepted and does nothing)", node.lineno)
            if isinstance(node, ast.Assign):
                self._declare(node)
            elif isinstance(node, ast.FunctionDef):
                self._function(node)
            else:
                raise ProgramError("outside the states, only declarations such as `gain = parameter(1.5)` and functions are accepted", node.lineno)
        if not self.states:
            raise ProgramError("no state: mark at least one function with @state")
        self.engine = self._translate()

    # ------------------------------------------------------------------------------------------ declarations

    def _new_name(self, name, line):
        if name in RESERVED:
            raise ProgramError(f"`{name}` already means something for the robot, choose another name", line)
        if name != name.lower() or not name.isascii() or name.startswith("_") or "__" in name:
            raise ProgramError(f"`{name}`: use lowercase letters, digits and single _", line)
        if name in self.parameters or name in self.inputs or name in self.variables or name in self.messages or name in self.states or name in self.functions or name in self.outputs:
            raise ProgramError(f"`{name}` is declared twice", line)

    def _declare(self, node):
        call = node.value
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            raise ProgramError("declare one name per line", node.lineno)
        name = node.targets[0].id
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in DECLARATIONS):
            raise ProgramError(f"say what `{name}` is: parameter(...), variable(...), input(...), output(...) or message(...)", node.lineno)
        kind = call.func.id
        fields = {"parameter": ["value", "about", "unit", "low", "high"], "input": ["type", "value", "about"], "output": ["type", "about", "value"],
                  "variable": ["value", "about"], "message": ["value", "about"]}[kind]
        if len(call.args) > len(fields):
            raise ProgramError(f"{kind}(...) takes {', '.join(fields)}", node.lineno)
        given = dict(zip(fields, call.args))
        for k in call.keywords:
            if k.arg not in fields or k.arg in given:
                raise ProgramError(f"{kind}(...) takes {', '.join(fields)}", node.lineno)
            given[k.arg] = k.value
        if kind == "output" and name in ACTIONS or name == "msg_out":
            if name in self.outputs:
                raise ProgramError(f"`{name}` is declared twice", node.lineno)
        else:
            self._new_name(name, node.lineno)
        start = given.pop("value", None)
        d = {k: constant(v) for k, v in given.items()}
        d["line"] = node.lineno
        for k in ("about", "unit", "type"):
            if k in d and not isinstance(d[k], str):
                raise ProgramError(f"{k} must be a text", node.lineno)
        if kind in ("variable", "message") or (kind == "output" and name not in ACTIONS):
            d["start"] = start  # may be a formula, such as rand()
        else:
            d["value"] = constant(start) if start is not None else 0
            if not isinstance(d["value"], (int, float)):
                raise ProgramError("the value must be a number", node.lineno)
        if kind == "output":
            d.setdefault("type", "motor" if name in ("speed", "turn") else "level")
        if kind == "input":
            d.setdefault("type", "level")
        {"parameter": self.parameters, "input": self.inputs, "output": self.outputs, "variable": self.variables, "message": self.messages}[kind][name] = d

    def _function(self, node):
        machine = None
        for dec in node.decorator_list:
            if isinstance(dec, ast.Name) and dec.id == "state":
                machine = "main"
            elif isinstance(dec, ast.Call) and isinstance(dec.func, ast.Name) and dec.func.id == "state" and len(dec.args) == 1 and isinstance(dec.args[0], ast.Constant):
                machine = str(dec.args[0].value)
            else:
                raise ProgramError("the only mark a function can have is @state, or @state(\"name\") for a second machine", node.lineno)
        self._new_name(node.name, node.lineno)
        a = node.args
        if a.vararg or a.kwarg or a.kwonlyargs or a.defaults or a.posonlyargs:
            raise ProgramError("a function takes plain arguments only", node.lineno)
        if machine is None:
            self.functions[node.name] = node
            return
        if a.args:
            raise ProgramError("a state takes no argument", node.lineno)
        self.states[node.name] = (machine, node)
        self.machines.setdefault(machine, []).append(node.name)

    # ------------------------------------------------------------------------------------------ formulas

    def _need(self, group, name):
        if group:
            self.senses.add(group)
        self.uses.add(name)

    def _name(self, node):
        name = ALIASES.get(node.id, node.id)
        if name in self._loop:
            return self._loop[name]
        if name in self._names:
            return self._names[name]
        if name == "pi":
            return "pi"
        if name in PHYSICAL:
            if not self.physical:
                raise ProgramError(f"`{name}` is not needed: {PHYSICAL[name]}. (Or say physical_units() at the top to write everything in m/s, rad/s and m.)", node.lineno)
            self._need("neighbours" if name == "nb_range" else None, name)
            return name
        if name in SENSES:
            self._need(SENSES[name][0], name)
            return self._scaled(name)
        if name in ("speed", "turn"):
            return self._scaled(name)  # the order as last given
        if name in ACTIONS:
            raise ProgramError(f"`{name}` is an order to the robot and cannot be read; keep its value in a variable", node.lineno)
        if name in self.parameters or name in self.inputs or name in self.variables or name in self.outputs:
            return name
        if name in self.messages:
            return f"msg.{name}"
        if name in self._assigned:
            return name
        if name in ARRAYS:
            raise ProgramError(f"say which one: {name}[0], {name}[1]...", node.lineno)
        if name in self.states:
            raise ProgramError(f"`{name}` is a state; go to it with `return {name}`", node.lineno)
        raise ProgramError(f"`{name}` is unknown here; declare it, or give it a value first", node.lineno)

    def _scaled(self, name):
        return name if self.physical else SCALED.get(name, name)

    def _index(self, node, table):
        prefix, first, last, group, _ = table[node.value.id]
        text = self.formula(node.slice)
        try:
            k = int(float(text))
        except ValueError:
            raise ProgramError("the number in brackets must be known in advance (a number, or the counter of a loop)", node.lineno) from None
        if not first <= k <= last:
            raise ProgramError(f"{node.value.id}[k] goes from {first} to {last}", node.lineno)
        self._need(group, f"{node.value.id}[{k}]")
        return f"{prefix}{k}"

    def _range(self, node):
        if isinstance(node, (ast.Tuple, ast.List)):
            return [float(self.formula(x)) for x in node.elts]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
            try:
                return list(range(*(int(float(self.formula(a))) for a in node.args)))
            except (ValueError, TypeError):
                pass
        raise ProgramError("a loop goes over range(...) of fixed numbers, or a list of numbers", node.lineno)

    def _generator(self, name, gen, line):
        """count, sum, mean, min, max, nearest over neighbours, or over a fixed range (written out)."""
        if len(gen.generators) != 1 or not isinstance(gen.generators[0].target, ast.Name):
            raise ProgramError("use one `for` only", line)
        g = gen.generators[0]
        var = g.target.id
        conditions = g.ifs
        if isinstance(g.iter, ast.Name) and g.iter.id == "neighbours":
            if self._neighbour:
                raise ProgramError("a sum over neighbours cannot contain another one", line)
            self._need("neighbours", "neighbours")
            self._neighbour = var
            try:
                test = " and ".join(f"({self.formula(c)})" for c in conditions)
                whole = name == "count" and isinstance(gen.elt, ast.Name) and gen.elt.id == var
                body = "1" if whole else self.formula(gen.elt)
            finally:
                self._neighbour = None
            fn = AGGREGATES[name]
            if name == "count":
                parts = [p for p in (test, None if isinstance(gen.elt, (ast.Constant, ast.Name)) else f"({body})") if p]
                return f"count({' and '.join(parts)})"
            return f"{fn}({body}, {test})" if test else f"{fn}({body})"
        terms = []
        for v in self._range(g.iter):
            old = self._loop.get(var)
            self._loop[var] = number(v)
            t = self.formula(gen.elt)
            for c in conditions:
                if name not in ("sum", "count"):
                    raise ProgramError(f"{name}(...) over a range cannot have a condition", line)
                t = f"(({self.formula(c)}) ? ({t}) : 0)"
            terms.append(f"(({t}) != 0)" if name == "count" else f"({t})")
            if old is None:
                del self._loop[var]
            else:
                self._loop[var] = old
        if not terms:
            raise ProgramError("this loop is empty", line)
        if name in ("sum", "count"):
            return "(" + " + ".join(terms) + ")"
        if name == "mean":
            return "((" + " + ".join(terms) + f") / {len(terms)})"
        if name in ("min", "max"):
            return f"{name}({', '.join(terms)})"
        raise ProgramError(f"{name}(...) works on neighbours only", line)

    def _call(self, node):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ProgramError("only the robot's own functions and yours can be called", node.lineno)
        name, args = node.func.id, node.args
        if name in AGGREGATES and len(args) == 1 and isinstance(args[0], ast.GeneratorExp):
            return self._generator(name, args[0], node.lineno)
        if name in ("any", "all") and len(args) == 1 and isinstance(args[0], ast.GeneratorExp):
            n = self._generator("count", args[0], node.lineno) if name == "any" else None
            if n:
                return f"({n} > 0)"
            raise ProgramError("write `not any(...)` instead of all(...)", node.lineno)
        if name == "count" and len(args) == 1 and isinstance(args[0], ast.Name) and args[0].id == "neighbours" or (name == "len" and args and isinstance(args[0], ast.Name) and args[0].id == "neighbours"):
            self._need("neighbours", "neighbours")
            return "count()"
        if name in ("min", "max"):
            if len(args) < 2:
                raise ProgramError(f"{name}(...) needs at least two values", node.lineno)
            return f"{name}({', '.join(self.formula(a) for a in args)})"
        if name == "chance":
            if len(args) != 1:
                raise ProgramError("chance(rate) takes a rate per second", node.lineno)
            return f"(rand() < 1 - exp(-({self.formula(args[0])}) * dt))"
        if name in FUNCTIONS:
            if len(args) != FUNCTIONS[name]:
                raise ProgramError(f"{name} takes {FUNCTIONS[name]} value(s)", node.lineno)
            return f"{name}({', '.join(self.formula(a) for a in args)})"
        if name in self.functions:
            f = self.functions[name]
            body = [s for s in f.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
            if len(body) != 1 or not isinstance(body[0], ast.Return) or body[0].value is None:
                raise ProgramError(f"to use {name}(...) in a formula, its body must be one line: `return formula`", node.lineno)
            if len(args) != len(f.args.args):
                raise ProgramError(f"{name} takes {len(f.args.args)} value(s)", node.lineno)
            if name in self._stack:
                raise ProgramError(f"{name} calls itself", node.lineno)
            values = {a.arg: f"({self.formula(v)})" for a, v in zip(f.args.args, args)}
            for k, v in values.items():
                if ("rand" in v) and sum(isinstance(x, ast.Name) and x.id == k for x in ast.walk(body[0])) > 1:
                    raise ProgramError("keep the random number in a variable first, or it would be drawn twice", node.lineno)
            saved, self._names, saved_loop, self._loop = self._names, values, self._loop, {}
            self._stack.append(name)
            try:
                return f"({self.formula(body[0].value)})"
            finally:
                self._stack.pop()
                self._names, self._loop = saved, saved_loop
        raise ProgramError(f"`{name}(...)` is unknown", node.lineno)

    def formula(self, node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return "1" if node.value else "0"
            if isinstance(node.value, (int, float)):
                return number(node.value)
            raise ProgramError("only numbers can be used in a formula", node.lineno)
        if isinstance(node, ast.Name):
            return self._name(node)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id == "robot":
                return self._name(ast.copy_location(ast.Name(node.attr), node))
            if self._neighbour and node.value.id == self._neighbour:
                if node.attr in NEIGHBOUR:
                    self._need(NEIGHBOUR[node.attr], f"neighbour.{node.attr}")
                    return "(nb.dist / nb_range)" if node.attr == "dist" and not self.physical else f"nb.{node.attr}"
                if node.attr in self.messages:
                    return f"nb.{node.attr}"
                raise ProgramError(f"a neighbour has {', '.join(list(NEIGHBOUR) + list(self.messages))}, not `{node.attr}`", node.lineno)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in ARRAYS:
            return self._index(node, ARRAYS)
        if isinstance(node, ast.BinOp):
            a, b = self.formula(node.left), self.formula(node.right)
            if type(node.op) in BINARY:
                return f"({a} {BINARY[type(node.op)]} {b})"
            if isinstance(node.op, ast.FloorDiv):
                return f"floor({a} / {b})"
        if isinstance(node, ast.UnaryOp):
            a = self.formula(node.operand)
            if isinstance(node.op, ast.USub):
                return f"-{a}" if a.replace(".", "").isalnum() else f"(-{a})"
            if isinstance(node.op, ast.UAdd):
                return a
            if isinstance(node.op, ast.Not):
                return f"(not {a})"
        if isinstance(node, ast.BoolOp):
            word = " and " if isinstance(node.op, ast.And) else " or "
            return "(" + word.join(self.formula(v) for v in node.values) + ")"
        if isinstance(node, ast.Compare):
            values = [node.left, *node.comparators]
            parts = []
            for a, op, b in zip(values, node.ops, values[1:]):
                if type(op) not in COMPARE:
                    raise ProgramError("compare with <, <=, >, >=, == or !=", node.lineno)
                parts.append(f"({self.formula(a)} {COMPARE[type(op)]} {self.formula(b)})")
            return parts[0] if len(parts) == 1 else "(" + " and ".join(parts) + ")"
        if isinstance(node, ast.IfExp):
            return f"({self.formula(node.test)} ? {self.formula(node.body)} : {self.formula(node.orelse)})"
        if isinstance(node, ast.Call):
            return self._call(node)
        raise ProgramError("this cannot be used in a formula", getattr(node, "lineno", None))

    # ------------------------------------------------------------------------------------------ instructions

    def _target(self, node):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "robot":
            node = ast.copy_location(ast.Name(node.attr), node)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in ACTION_ARRAYS:
            return self._index(node, ACTION_ARRAYS), None
        if not isinstance(node, ast.Name):
            raise ProgramError("give a value to one name at a time", node.lineno)
        name = node.id
        if name in ACTIONS:
            self._need(ACTIONS[name][0], name)
            return name, None
        if name in self.messages:
            self.senses.add("messages")
            return f"msg.{name}", None
        if name in self.variables or name in self.outputs:
            return name, None
        if name in self.inputs:
            raise ProgramError(f"`{name}` is an input: only what is wired to it changes it", node.lineno)
        if name in self.parameters:
            raise ProgramError(f"`{name}` is a parameter and keeps its value; use a variable for something that changes", node.lineno)
        if name in self._names or name in self._loop:
            raise ProgramError(f"`{name}` is an argument and keeps its value", node.lineno)
        if name in RESERVED or name in self.states or name in self.functions:
            raise ProgramError(f"`{name}` already means something else", node.lineno)
        if name != name.lower() or not name.isascii() or name.startswith("_") or "__" in name:
            raise ProgramError(f"`{name}`: use lowercase letters, digits and single _", node.lineno)
        return name, name

    def _has_return(self, nodes):
        return any(isinstance(x, ast.Return) for n in nodes for x in ast.walk(n))

    def _block(self, nodes, returns):
        """Instructions, one string each. `returns` (state name -> number) lets `return state` stand anywhere."""
        out = []
        for k, node in enumerate(nodes):
            if isinstance(node, ast.Pass) or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
                continue
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                if isinstance(node, ast.Assign) and len(node.targets) != 1:
                    raise ProgramError("give a value to one name at a time", node.lineno)
                target = node.targets[0] if isinstance(node, ast.Assign) else node.target
                if node.value is None:
                    raise ProgramError("a value is missing", node.lineno)
                if isinstance(node, ast.AugAssign):
                    if type(node.op) not in BINARY:
                        raise ProgramError("use +=, -=, *= or /=", node.lineno)
                    if isinstance(target, ast.Name) and target.id in ACTIONS:
                        value = f"({self._scaled(target.id)} {BINARY[type(node.op)]} {self.formula(node.value)})"
                        name, local = self._target(target)
                    else:
                        value = f"({self.formula(target)} {BINARY[type(node.op)]} {self.formula(node.value)})"
                        name, local = self._target(target)
                else:
                    value = self.formula(node.value)
                    name, local = self._target(target)
                if name in ("speed", "turn") and not self.physical:  # the engine wants m/s and rad/s
                    value = f"({'vmax' if name == 'speed' else 'wmax'} * {value})"
                if local:
                    self._assigned.add(local)
                    self.locals.add(local)
                out.append(f"{name} = {value}")
            elif isinstance(node, ast.If):
                if isinstance(node.test, ast.Name) and node.test.id == "entering":
                    raise ProgramError("`if entering:` comes first in the state", node.lineno)
                test = self.formula(node.test)
                before = set(self._assigned)
                a = self._block(node.body, returns)
                after_a, self._assigned = self._assigned, set(before)
                b = self._block(node.orelse, returns)
                self._assigned = after_a & self._assigned if node.orelse else before
                if not a and not b:
                    continue
                text = f"if {test} then {{ {'; '.join(a)} }}"
                if b:
                    text += f" else {{ {'; '.join(b)} }}"
                out.append(text)
                if self._has_return([node]):
                    rest = self._block(nodes[k + 1:], returns)
                    if rest:
                        out.append(f"if go__ == 0 then {{ {'; '.join(rest)} }}")
                    return out
            elif isinstance(node, ast.For):
                if not isinstance(node.target, ast.Name) or node.orelse:
                    raise ProgramError("write `for k in range(8):`", node.lineno)
                if self._has_return(node.body):
                    raise ProgramError("a loop cannot change state; keep what it finds in a name and test it afterwards", node.lineno)
                for v in self._range(node.iter):
                    self._loop[node.target.id] = number(v)
                    out += self._block(node.body, returns)
                self._loop.pop(node.target.id, None)
            elif isinstance(node, ast.Return):
                if returns is None:
                    raise ProgramError("only a state can hand over to another state", node.lineno)
                out.append(f"go__ = {self._goto(node, returns)}")
                if k + 1 < len(nodes):
                    raise ProgramError("what follows `return` is never done", nodes[k + 1].lineno)
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                out.append(self._procedure(node.value))
            elif isinstance(node, ast.Global):
                continue
            else:
                raise ProgramError("a state can compute, test with `if`, repeat with `for`, call your functions, and return another state", node.lineno)
        return out

    def _procedure(self, node):
        name = node.func.id if isinstance(node.func, ast.Name) else None
        if name not in self.functions or node.keywords:
            raise ProgramError("only your own functions can be called on a line of their own", node.lineno)
        f = self.functions[name]
        if len(node.args) != len(f.args.args):
            raise ProgramError(f"{name} takes {len(f.args.args)} value(s)", node.lineno)
        if name in self._stack:
            raise ProgramError(f"{name} calls itself", node.lineno)
        args = [self.formula(a) for a in node.args]
        if name not in self._procedures:
            self._stack.append(name)
            saved = self._names, self._loop, self._assigned
            self._names, self._loop, self._assigned = {a.arg: f"{a.arg}" for a in f.args.args}, {}, set()
            for a in f.args.args:
                if a.arg in RESERVED or a.arg in self.parameters or a.arg in self.variables or a.arg in self.inputs or a.arg in self.outputs:
                    raise ProgramError(f"argument `{a.arg}` has the name of something else", f.lineno)
            try:
                body = self._block(f.body, None)
            finally:
                self._names, self._loop, self._assigned = saved
                self._stack.pop()
            self._procedures[name] = {"params": [a.arg for a in f.args.args], "do": ["; ".join(body)]}
        return f"{name}({', '.join(args)})"

    def _goto(self, node, returns):
        if not isinstance(node.value, ast.Name) or node.value.id not in self.states:
            raise ProgramError("return the name of a state", node.lineno)
        if node.value.id not in returns:
            raise ProgramError(f"`{node.value.id}` belongs to another machine", node.lineno)
        return returns[node.value.id]

    def _exits(self, node, returns):
        """The transitions of a statement that only hands over to other states, or None when it does something else."""
        if isinstance(node, ast.Return):
            self._goto(node, returns)
            return [{"to": node.value.id}]
        if not isinstance(node, ast.If) or len(node.body) != 1 or not isinstance(node.body[0], ast.Return):
            return None
        rest = []
        if node.orelse:
            if len(node.orelse) != 1:
                return None
            rest = self._exits(node.orelse[0], returns)
            if rest is None:
                return None
        self._goto(node.body[0], returns)
        tests = node.test.values if isinstance(node.test, ast.BoolOp) and isinstance(node.test.op, ast.And) else [node.test]
        is_chance = lambda n: isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "chance" and len(n.args) == 1
        t = {"to": node.body[0].value.id}
        if is_chance(tests[-1]) and not any(is_chance(x) for x in tests[:-1]):
            if rest:
                return None  # an `else` after a chance: written out in full instead
            t["rate"] = self.formula(tests[-1].args[0])
            tests = tests[:-1]
        if tests:
            t["if"] = self.formula(tests[0]) if len(tests) == 1 else "(" + " and ".join(self.formula(x) for x in tests) + ")"
        return [t, *rest]

    def _state(self, name, returns):
        machine, node = self.states[name]
        body = list(node.body)
        self._assigned = set()
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            body.pop(0)
        out = {}
        if body and isinstance(body[0], ast.If) and isinstance(body[0].test, ast.Name) and body[0].test.id == "entering":
            if body[0].orelse:
                raise ProgramError("`if entering:` has no else", body[0].lineno)
            if self._has_return(body[0].body):
                raise ProgramError("a state cannot hand over while it is entered", body[0].lineno)
            out["enter"] = self._block(body.pop(0).body, None)
            self._assigned = set()
        cut = len(body)
        while cut > 0:
            n = body[cut - 1]
            simple = isinstance(n, ast.Return) or (isinstance(n, ast.If) and self._has_return([n]) and self._only_exits(n))
            if not simple:
                break
            cut -= 1
        first, last = body[:cut], body[cut:]
        free = self._has_return(first)
        do = self._block(first, returns if free else None)
        transitions = []
        for n in last:
            e = self._exits(n, returns)
            if e is None:  # a chance followed by else
                free = True
                do += [f"if go__ == 0 then {{ {'; '.join(self._block([n], returns))} }}"]
                transitions = [dict(t, **{"if": f"go__ == {k}"}) for t, k in []] + transitions
                continue
            transitions += e
        if free:
            do = ["go__ = 0", *do]
            transitions = [{"to": s, "if": f"go__ == {k}"} for s, k in returns.items() if f"go__ = {k}" in " ".join(do)] + transitions
            self.locals.add("go__")
        out["do"] = do
        if transitions:
            out["transitions"] = transitions
        for t in transitions:
            self.transitions.append({"from": name, "to": t["to"], "machine": machine})
        return out

    def _only_exits(self, node):
        if isinstance(node, ast.Return):
            return True
        return isinstance(node, ast.If) and len(node.body) == 1 and isinstance(node.body[0], ast.Return) and (not node.orelse or (len(node.orelse) == 1 and self._only_exits(node.orelse[0])))

    def _translate(self):
        self._stack, self._procedures, self._assigned = [], {}, set()
        machines = []
        for m, names in self.machines.items():
            returns = {s: k + 1 for k, s in enumerate(names)}
            machines.append({"name": m, "initial": names[0], "states": {s: self._state(s, returns) for s in names}})
        self._assigned = set()
        variables = {}
        for group in (self.variables, {k: v for k, v in self.outputs.items() if k not in ACTIONS and k != "msg_out"}):
            for name, d in group.items():
                variables[name] = self.formula(d["start"]) if d.get("start") is not None else 0
        for name in sorted(self.locals):
            variables.setdefault(name, 0)
        out = {
            "description": self.description,
            "params": {k: v["value"] for k, v in self.parameters.items()},
            "variables": {k: (float(v) if _is_number(v) else v) for k, v in variables.items()},
            "inputs": [{"name": k, "type": v["type"], "value": v["value"]} for k, v in self.inputs.items()],
            "machines": machines,
        }
        if self.outputs:
            out["outputs"] = [{"name": k, "type": v["type"]} for k, v in self.outputs.items()]
        if self.messages:
            self.senses.add("messages")
            out["messages"] = {k: (self.formula(v["start"]) if v.get("start") is not None else 0) for k, v in self.messages.items()}
        if self._procedures:
            out["functions"] = self._procedures
        return out

    # ------------------------------------------------------------------------------------------ what others need

    def ports(self):
        """Inputs and outputs, as another controller sees them. Each state is also an output: 1 while it acts."""
        ins = [{"name": k, "type": v["type"], "about": v.get("about", ""), "value": v["value"]} for k, v in self.inputs.items()]
        if self.outputs:
            outs = [{"name": k, "type": v["type"], "about": v.get("about", "") or ACTIONS.get(k, ("", ""))[1]} for k, v in self.outputs.items()]
        else:
            used = [a for a in ACTIONS if a in self.uses]
            outs = [{"name": a, "type": "motor" if a in ("speed", "turn") else "level", "about": ACTIONS[a][1]} for a in used]
        states = [{"name": f"at_{s}", "type": "level", "about": f"1 while the state {s} acts"} for s in self.states]
        return ins, outs, states

    def compiled(self, values=None, states_out=False):
        """The engine's version with these parameter and input values; `states_out` adds the outputs at_STATE."""
        out = {**self.engine, "params": dict(self.engine["params"]), "variables": dict(self.engine["variables"]), "inputs": [dict(i) for i in self.engine["inputs"]]}
        for k, v in (values or {}).items():
            if k in out["params"]:
                out["params"][k] = float(v)
            elif k in self.inputs:
                next(i for i in out["inputs"] if i["name"] == k)["value"] = float(v)
            else:
                raise ProgramError(f"this controller has no parameter `{k}`")
        if states_out:
            outs = out.get("outputs")
            if outs is None:
                outs = [{"name": p["name"], "type": p["type"]} for p in self.ports()[1]]
            out["outputs"] = outs + [{"name": f"at_{s}", "type": "level"} for s in self.states]
            machines = []
            for m in self.engine["machines"]:
                names = list(m["states"])
                out["variables"].update({f"at_{s}": 0 for s in names})
                machines.append({**m, "states": {s: {**body, "do": ["; ".join(f"at_{n} = {int(n == s)}" for n in names), *body["do"]]} for s, body in m["states"].items()}})
            out["machines"] = machines
        return out


def _is_number(v):
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False
