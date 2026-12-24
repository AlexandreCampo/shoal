"""LaTeX that can be read by people and by the computer.

One parser gives two results: MathML, which browsers draw themselves, and, for the part of mathematics that models are
made of, an expression that can be computed. What cannot be computed is still shown.
"""

import html
import math
import re

import numpy as np

GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "ϑ", "iota": "ι", "kappa": "κ",
    "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "upsilon": "υ", "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω", "ell": "ℓ",
}
SYMBOLS = {
    "cdot": "·", "times": "×", "pm": "±", "mp": "∓", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "ne": "≠", "neq": "≠", "approx": "≈", "simeq": "≃", "sim": "∼", "propto": "∝",
    "to": "→", "rightarrow": "→", "Rightarrow": "⇒", "longrightarrow": "⟶", "leftrightarrow": "↔", "infty": "∞", "partial": "∂", "nabla": "∇", "in": "∈", "forall": "∀", "exists": "∃",
    "ldots": "…", "cdots": "⋯", "dots": "…", "langle": "⟨", "rangle": "⟩", "ll": "≪", "gg": "≫", "equiv": "≡", "quad": "\u2003", "qquad": "\u2003\u2003", ",": "\u2009", ";": "\u2005", ":": "\u2005", " ": "\u00a0",
    "%": "%", "_": "_", "&": "&", "#": "#", "$": "$", "{": "{", "}": "}", "|": "‖", "ast": "∗", "star": "⋆", "circ": "∘", "degree": "°", "prime": "′", "mid": "∣", "div": "÷", "wedge": "∧", "vee": "∨",
}
FUNCTIONS = {
    "exp": np.exp, "ln": np.log, "log": np.log, "sin": np.sin, "cos": np.cos, "tan": np.tan, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh, "arcsin": np.arcsin,
    "arccos": np.arccos, "arctan": np.arctan, "min": None, "max": None,
}
SILENT = {"left", "right", "displaystyle", "textstyle", "limits", "nolimits", "nonumber", "notag", "big", "Big", "bigl", "bigr", "Bigl", "Bigr", "bigg", "Bigg", "!"}
SPACES = {"quad", "qquad", ",", ";", ":", " "}
TOKEN = re.compile(r"\\([A-Za-z]+|.)|(\d+(?:\.\d+)?|\.\d+)|([^\s])|(\s+)", re.S)


class Unreadable(ValueError):
    pass


# ---------------------------------------------------------------------------------------------- reading


def tokens(text):
    """The tokens, and for each whether a space comes before it (it matters inside \\text)."""
    out, spaces, space = [], [], False
    for m in TOKEN.finditer(text):
        if m[4]:
            space = True
            continue
        out.append("\\" + m[1] if m[1] is not None else m[2] or m[3])
        spaces.append(space)
        space = False
    return out, spaces


class Parser:
    """LaTeX as a tree of boxes: ("row", [...]), ("frac", a, b), ("script", base, below, above), ..."""

    def __init__(self, text):
        (self.t, self.spaces), self.k = tokens(text), 0

    def peek(self):
        return self.t[self.k] if self.k < len(self.t) else None

    def next(self):
        if self.k >= len(self.t):
            raise Unreadable("the formula ends too early")
        self.k += 1
        return self.t[self.k - 1]

    def row(self, *until):
        out = []
        while self.peek() is not None and self.peek() not in until:
            b = self.box()
            if b:
                out.append(b)
        return ("row", out)

    def group(self):
        """What a command applies to: {...} or the next box."""
        if self.peek() == "{":
            self.next()
            r = self.row("}")
            if self.peek() != "}":
                raise Unreadable("a { is never closed")
            self.next()
            return r
        return self.box(scripts=False)

    def raw(self):
        """The words between { }, as they are."""
        if self.peek() != "{":
            return self.next()
        self.next()
        depth, out = 1, []
        while True:
            t = self.next()
            depth += (t == "{") - (t == "}")
            if self.spaces[self.k - 1]:
                out.append(" ")
            if not depth:
                return "".join(out)
            out.append(t[1:] if t in ("\\_", "\\%", "\\&", "\\ ") else t)

    def box(self, scripts=True):
        b = self.atom()
        if b is None or not scripts:
            return b
        below = above = None
        primes = 0
        while self.peek() in ("_", "^", "'"):
            t = self.next()
            if t == "'":
                primes += 1
            elif t == "_":
                below = self.group()
            else:
                above = self.group()
        if primes:
            p = ("op", "′" * primes)
            above = p if above is None else ("row", [p, above])
        return ("script", b, below, above) if below or above else b

    def atom(self):
        t = self.next()
        if t == "{":
            self.k -= 1
            return self.group()
        if t == "}":
            raise Unreadable("a } has no {")
        if t[0].isdigit() or (t[0] == "." and len(t) > 1):
            return ("num", t)
        if t[0] != "\\":
            return ("sym", t) if t.isalpha() else ("op", t)
        c = t[1:]
        if c in ("left", "right", "big", "Big", "bigl", "bigr", "Bigl", "Bigr", "bigg", "Bigg"):
            d = self.next()
            d = d[1:] if d[0] == "\\" and d[1:] in SYMBOLS else d
            return None if d == "." else ("op", SYMBOLS.get(d, d) if len(d) > 1 else d)
        if c in SILENT:
            return None
        if c in ("frac", "dfrac", "tfrac"):
            return ("frac", self.group(), self.group())
        if c == "sqrt":
            index = None
            if self.peek() == "[":
                self.next()
                index = self.row("]")
                self.next()
            return ("sqrt", self.group(), index)
        if c in ("mathrm", "text", "textrm", "mathit", "operatorname", "mathbf", "textbf", "textit", "mathsf"):
            return ("word", self.raw(), c)
        if c in ("dot", "ddot", "bar", "hat", "tilde", "vec", "overline"):
            return ("accent", c, self.group())
        if c in GREEK:
            return ("sym", c)
        if c in FUNCTIONS:
            return ("func", c)
        if c in ("sum", "prod", "int"):
            return ("big", c)
        if c == "begin":
            name = self.raw()
            if name not in ("cases", "matrix", "pmatrix", "bmatrix", "aligned", "array"):
                raise Unreadable(f"\\begin{{{name}}} is not known in a formula")
            if name == "array":
                self.raw()
            rows, row = [], []
            while True:
                row.append(self.row("&", "\\\\", "\\end"))
                if self.peek() is None:
                    raise Unreadable(f"\\begin{{{name}}} has no \\end")
                e = self.next()
                if e == "&":
                    continue
                if any(cell[1] for cell in row):
                    rows.append(row)
                row = []
                if e == "\\end":
                    self.raw()
                    return ("table", name, rows)
        if c in ("label", "tag"):
            self.raw()
            return None
        if c in SPACES:
            return ("space", c)
        if c in SYMBOLS:
            return ("op", SYMBOLS[c])
        raise Unreadable(f"\\{c} is not known")


def parse(text):
    p = Parser(text)
    r = p.row()
    if p.peek() is not None:
        raise Unreadable(f"unexpected {p.peek()}")
    return r


# ---------------------------------------------------------------------------------------------- drawing


def mathml(box, display=False):
    def go(b):
        if b is None:
            return "<mrow></mrow>"
        k = b[0]
        if k == "row":
            return go(b[1][0]) if len(b[1]) == 1 else "<mrow>" + "".join(go(x) for x in b[1]) + "</mrow>"
        if k == "num":
            return f"<mn>{b[1]}</mn>"
        if k == "sym":
            s = GREEK.get(b[1], b[1])
            return f'<mi mathvariant="normal">{s}</mi>' if s in "ΓΔΘΛΞΠΣΦΨΩ" else f"<mi>{html.escape(s)}</mi>"
        if k == "word":
            return f"<mtext>{html.escape(b[1]).replace(' ', '&#160;')}</mtext>" if b[2] != "mathbf" else f'<mi mathvariant="bold">{html.escape(b[1])}</mi>'
        if k == "func":
            return f"<mi>{b[1]}</mi><mo>&#x2061;</mo>"
        if k == "op":
            stretchy = ' stretchy="false"' if b[1] in "()[]|" else ""
            return f"<mo{stretchy}>{html.escape({'-': '−', '*': '∗'}.get(b[1], b[1]))}</mo>"
        if k == "space":
            return f'<mspace width="{ {"quad": 1, "qquad": 2}.get(b[1], 0.2)}em"></mspace>'
        if k == "frac":
            return f"<mfrac>{go(b[1])}{go(b[2])}</mfrac>"
        if k == "sqrt":
            return f"<mroot>{go(b[1])}{go(b[2])}</mroot>" if b[2] else f"<msqrt>{go(b[1])}</msqrt>"
        if k == "accent":
            mark = {"dot": "˙", "ddot": "¨", "bar": "¯", "overline": "¯", "hat": "^", "tilde": "~", "vec": "→"}[b[1]]
            return f'<mover accent="true">{go(b[2])}<mo>{mark}</mo></mover>'
        if k == "big":
            return f'<mo largeop="true">{ {"sum": "∑", "prod": "∏", "int": "∫"}[b[1]]}</mo>'
        if k == "script":
            _, base, lo, hi = b
            wide = base[0] == "big" and base[1] != "int" or base[0] == "func" and base[1] in ("min", "max")
            names = ("munderover", "munder", "mover") if wide and display else ("msubsup", "msub", "msup")
            if lo and hi:
                return f"<{names[0]}>{go(base)}{go(lo)}{go(hi)}</{names[0]}>"
            return f"<{names[1]}>{go(base)}{go(lo)}</{names[1]}>" if lo else f"<{names[2]}>{go(base)}{go(hi)}</{names[2]}>"
        if k == "table":
            left, right = {"cases": ("{", ""), "pmatrix": ("(", ")"), "bmatrix": ("[", "]")}.get(b[1], ("", ""))
            align = ' columnalign="left"' if b[1] == "cases" else ""
            rows = "".join("<mtr>" + "".join(f"<mtd>{go(c)}</mtd>" for c in r) + "</mtr>" for r in b[2])
            return f"<mrow><mo>{left}</mo><mtable{align}>{rows}</mtable><mo>{right}</mo></mrow>"
        raise Unreadable(k)

    return f'<math display="{"block" if display else "inline"}">{go(box)}</math>'


# ---------------------------------------------------------------------------------------------- computing


def name_of(b):
    """The name a box gives to a quantity: x, beta, k_on, N_star, mean_speed. None when it is not a name."""
    if b[0] == "row" and len(b[1]) == 1:
        return name_of(b[1][0])
    if b[0] == "sym":
        return b[1]
    if b[0] == "word":
        w = re.sub(r"\W+", "_", b[1]).strip("_")
        return w or None
    if b[0] == "accent" and b[1] in ("bar", "hat", "tilde", "overline"):
        n = name_of(b[2])
        return n and f"{n}_{'bar' if b[1] == 'overline' else b[1]}"
    if b[0] == "script":
        n = name_of(b[1])
        if not n:
            return None
        if b[2]:
            inner = flat(b[2])
            if inner is None:
                return None
            n += "_" + inner
        if b[3]:
            s = flat(b[3])
            if s not in ("star", "prime", "max", "min", "plus", "minus"):
                return None
            n += "_" + s
        return n
    return None


def flat(b):
    """An index written as a name: 1, i, on, i1, star."""
    items = b[1] if b[0] == "row" else [b]
    out = []
    for x in items:
        if x[0] == "num":
            out.append(x[1])
        elif x[0] in ("sym", "word"):
            out.append(re.sub(r"\W+", "_", x[1]))
        elif x[0] == "func" and x[1] in ("min", "max"):
            out.append(x[1])
        elif x[0] == "op" and x[1] in ("*", "∗", "⋆", "′", "+", "-", ","):
            out.append({"*": "star", "∗": "star", "⋆": "star", "′": "prime", "+": "plus", "-": "minus", ",": "_"}[x[1]])
        else:
            return None
    return "".join(out)


class Reading:
    """A row of boxes read as an expression: a tree of ("num", x), ("name", n), ("call", f, args), ("+", a, b)..."""

    def __init__(self, items, functions=(), states=()):
        self.x = [i for i in self.open(items) if i[0] != "space"]
        self.k, self.functions, self.states = 0, set(functions), set(states)

    @staticmethod
    def open(items):
        return [y for i in items for y in (Reading.open(i[1]) if i[0] == "row" and len(i[1]) == 1 else [i])]

    def peek(self):
        return self.x[self.k] if self.k < len(self.x) else None

    def is_op(self, *s):
        b = self.peek()
        return b is not None and b[0] == "op" and b[1] in s

    def sub(self, b):
        r = Reading([b] if b[0] != "row" else b[1], self.functions, self.states)
        e = r.sum()
        if r.peek() is not None:
            raise Unreadable(f"cannot compute “{describe(r.peek())}”")
        return e

    def all(self):
        e = self.compare()
        if self.peek() is not None:
            raise Unreadable(f"cannot compute “{describe(self.peek())}”")
        return e

    def compare(self):
        a = self.sum()
        while self.is_op("<", ">", "≤", "≥"):
            o = self.x[self.k][1]
            self.k += 1
            a = (o, a, self.sum())
        return a

    def sum(self):
        if self.is_op("-", "+"):
            s = self.x[self.k][1]
            self.k += 1
            a = self.product()
            a = ("neg", a) if s == "-" else a
        else:
            a = self.product()
        while self.is_op("+", "-"):
            o = self.x[self.k][1]
            self.k += 1
            a = (o, a, self.product())
        return a

    def product(self):
        a = self.factor()
        while True:
            if self.is_op("·", "×", "*", "∗"):
                self.k += 1
                a = ("*", a, self.signed())
            elif self.is_op("/", "÷"):
                self.k += 1
                a = ("/", a, self.signed())
            elif self.starts():
                a = ("*", a, self.factor())
            else:
                return a

    def signed(self):
        if self.is_op("-"):
            self.k += 1
            return ("neg", self.factor())
        return self.factor()

    def starts(self):
        b = self.peek()
        return b is not None and (b[0] != "op" or b[1] in "([{" or b[1] == "|" and self.bar == 0)

    bar = 0

    def until(self, close):
        """The expression up to a closing bracket."""
        depth, k = 0, self.k
        while k < len(self.x):
            b = self.x[k]
            if b[0] == "op" and b[1] == close and depth == 0 or b[0] == "script" and b[1] == ("op", close) and depth == 0:
                return self.x[self.k:k], k
            if b[0] == "op":
                depth += (b[1] in "([{") - (b[1] in ")]}") if close != "|" else 0
            elif b[0] == "script" and b[1][0] == "op" and b[1][1] in ")]}":
                depth -= 1
            k += 1
        raise Unreadable("a bracket is never closed")

    def bracket(self):
        """( ... ), with its exponent if any. Returns the list of its comma-separated parts and the exponent."""
        o = self.x[self.k][1]
        self.k += 1
        inner, k = self.until({"(": ")", "[": "]", "{": "}", "|": "|"}[o])
        end = self.x[k]
        self.k = k + 1
        parts, now, depth = [], [], 0
        for b in inner:
            if b == ("op", ",") and depth == 0:
                parts.append(now)
                now = []
                continue
            if b[0] == "op":
                depth += (b[1] in "([{") - (b[1] in ")]}")
            now.append(b)
        parts.append(now)
        exps = [self.sub(("row", p)) for p in parts]
        power = end[3] if end[0] == "script" else None
        return o, exps, power

    def factor(self):
        b = self.peek()
        if b is None:
            raise Unreadable("something is missing")
        if b[0] == "op":
            if b[1] not in "([{|":
                raise Unreadable(f"cannot compute “{b[1]}” here")
            o, exps, power = self.bracket()
            if len(exps) != 1:
                raise Unreadable("a comma is not expected here")
            e = ("call", "abs", exps) if o == "|" else exps[0]
            return ("^", e, self.sub(power)) if power else e
        self.k += 1
        return self.value(b)

    def value(self, b):
        k = b[0]
        if k == "num":
            return ("num", float(b[1]))
        if k == "row":
            return self.sub(b)
        if k == "frac":
            return ("/", self.sub(b[1]), self.sub(b[2]))
        if k == "sqrt":
            return ("^", self.sub(b[1]), ("/", ("num", 1.0), self.sub(b[2]))) if b[2] else ("call", "sqrt", [self.sub(b[1])])
        if k == "table" and b[1] == "cases":
            out = []
            for r in b[2]:
                cond = None
                if len(r) > 1:
                    items = [x for x in r[1][1] if not (x[0] == "word" and x[1].strip() in ("if", "for", "when"))]
                    if not (len(items) == 1 and items[0][0] == "word" and items[0][1].strip() in ("otherwise", "else")):
                        cond = Reading(items, self.functions, self.states).all()
                value = [x for x in r[0][1]]
                while value and value[-1] == ("op", ","):
                    value.pop()
                out.append((self.sub(("row", value)), cond))
            return ("cases", out)
        if k in ("func",) or (k == "script" and b[1][0] == "func" and name_of(b) is None or k == "script" and b[1][0] == "func"):
            f = b[1] if k == "func" else b[1][1]
            power = b[3] if k == "script" else None
            if self.is_op("(", "[", "{"):
                _o, args, outer = self.bracket()
            else:
                args, outer = [self.argument()], None
            e = ("call", f, args)
            if outer:
                e = ("^", e, self.sub(outer))
            return ("^", e, self.sub(power)) if power else e
        if k == "script" and b[1] == ("big", "sum") or k == "script" and b[1] == ("big", "prod"):
            if not b[2] or not b[3]:
                raise Unreadable("a sum needs its two limits to be computed")
            low = b[2][1] if b[2][0] == "row" else [b[2]]
            eq = low.index(("op", "=")) if ("op", "=") in low else -1
            index = name_of(("row", low[:eq])) if eq > 0 else None
            if not index:
                raise Unreadable("write the limits of a sum as i=1")
            return (b[1][1], index, self.sub(("row", low[eq + 1 :])), self.sub(b[3]), self.product())
        n = name_of(b)
        if n:
            if n == "e" and "e" not in self.states:
                return ("name", "e")
            if self.is_op("(") and n in self.functions:
                _o, args, power = self.bracket()
                e = ("call", n, args)
                return ("^", e, self.sub(power)) if power else e
            if self.is_op("(") and n in self.states:  # x(t) is x
                at = self.k
                _o, args, _p = self.bracket()
                if args != [("name", "t")]:
                    self.k = at
            return ("name", n)
        if k == "script":
            if b[2]:
                inner = name_of(("script", b[1], b[2], None))
                if not inner:
                    raise Unreadable(f"cannot compute “{describe(b)}”")
                base = ("name", inner)
            else:
                base = self.value(b[1])
            return ("^", base, self.sub(b[3]))
        raise Unreadable(f"cannot compute “{describe(b)}”")

    def argument(self):
        """What a function without brackets applies to: \\sin 2x."""
        a = self.factor()
        while self.starts() and self.peek()[0] in ("num", "sym", "script", "frac"):
            a = ("*", a, self.factor())
        return a


def describe(b):
    return re.sub(r"<[^>]+>", "", mathml(b)).strip() or b[0]


def names_in(e, bound=()):
    """The quantities an expression needs."""
    if e[0] == "name":
        return set() if e[1] in bound else {e[1]}
    if e[0] == "num":
        return set()
    if e[0] == "call":
        return set().union({("function", e[1])} if e[1] not in FUNCTIONS and e[1] not in ("abs", "sqrt") else set(), *(names_in(a, bound) for a in e[2]))
    if e[0] in ("sum", "prod"):
        return names_in(e[2], bound) | names_in(e[3], bound) | names_in(e[4], (*bound, e[1]))
    if e[0] == "cases":
        return set().union(*(names_in(v, bound) | (names_in(c, bound) if c else set()) for v, c in e[1]))
    return set().union(*(names_in(x, bound) for x in e[1:]))


def value(e, env):
    """Compute an expression; `env(name)` gives numbers or arrays, `env.function(name)` a function."""
    k = e[0]
    if k == "num":
        return e[1]
    if k == "name":
        return env(e[1])
    if k == "neg":
        return -value(e[1], env)
    if k in ("+", "-", "*", "/", "^", "<", ">", "≤", "≥"):
        a, b = np.asarray(value(e[1], env), float), np.asarray(value(e[2], env), float)
        with np.errstate(all="ignore"):
            return {"+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b, "/": lambda: a / b, "^": lambda: np.power(a, b), "<": lambda: a < b, ">": lambda: a > b, "≤": lambda: a <= b, "≥": lambda: a >= b}[k]()
    if k == "call":
        args = [np.asarray(value(a, env), float) for a in e[2]]
        if e[1] in ("min", "max"):
            out = args[0]
            for a in args[1:]:
                out = np.minimum(out, a) if e[1] == "min" else np.maximum(out, a)
            return out
        with np.errstate(all="ignore"):
            if e[1] in ("abs", "sqrt"):
                return getattr(np, e[1])(args[0])
            if e[1] in FUNCTIONS:
                return FUNCTIONS[e[1]](args[0])
        return env.function(e[1])(*args)
    if k in ("sum", "prod"):
        lo, hi = float(np.max(value(e[2], env))), float(np.max(value(e[3], env)))
        if hi - lo > 100_000:
            raise Unreadable("this sum has too many terms")
        out = 0.0 if k == "sum" else 1.0
        for i in range(math.ceil(lo), math.floor(hi) + 1):
            v = value(e[4], env.bind({e[1]: float(i)}))
            out = out + v if k == "sum" else out * v
        return out
    if k == "cases":
        out = None
        for v, c in reversed(e[1]):
            x = value(v, env)
            out = x if c is None or out is None and c is None else np.where(value(c, env), x, np.nan if out is None else out)
        return out
    raise Unreadable(k)


def expression(text, functions=(), states=()):
    row = parse(text)
    return Reading(row[1], functions, states).all()


# ---------------------------------------------------------------------------------------------- a document

DISPLAY = re.compile(r"\\\[(.+?)\\\]|\$\$(.+?)\$\$|\\begin\{(equation|align|gather|displaymath|eqnarray)(\*?)\}(.+?)\\end\{\3\4\}", re.S)


def pieces(text):
    """A LaTeX document as [("text", ...), ("formula", latex, line)]: the formulas on lines of their own."""
    body = re.sub(r"(?<!\\)%[^\n]*", "", text)
    lead = 0
    if "\\begin{document}" in body:
        head, body = body.split("\\begin{document}", 1)
        lead = head.count("\n")
        body = body.split("\\end{document}", 1)[0]
    out, at = [], 0
    for m in DISPLAY.finditer(body):
        out.append(("text", body[at : m.start()], 0))
        inner = m[1] or m[2] or m[5]
        line = lead + body[: m.start()].count("\n") + 1
        many = m[3] in ("align", "gather", "eqnarray")
        for row in split_rows(inner) if many else [inner]:
            if row.strip():
                out.append(("formula", row.replace("&", " ").strip() if many else row.strip(), line))
        at = m.end()
    out.append(("text", body[at:], 0))
    return out


def split_rows(text):
    """The lines of an align, without cutting the \\\\ of what is inside it (cases)."""
    out, depth, now, k = [], 0, "", 0
    while k < len(text):
        if text.startswith("\\begin{", k):
            depth += 1
        elif text.startswith("\\end{", k):
            depth -= 1
        if depth == 0 and text.startswith("\\\\", k):
            out.append(now)
            now, k = "", k + 2
            continue
        now += text[k]
        k += 1
    return [*out, now]


def inline(text):
    """Running text as HTML: $...$, bold, emphasis."""
    out = []
    for k, part in enumerate(re.split(r"(?<!\\)\$", text)):
        if k % 2:
            try:
                out.append(mathml(parse(part)))
            except Unreadable as e:
                out.append(f'<code title="{html.escape(str(e))}">${html.escape(part)}$</code>')
            continue
        s = html.escape(part, quote=False)
        s = re.sub(r"\\label\{[^}]*\}", "", s)
        s = re.sub(r"\\(?:eq)?ref\{([^}]*)\}", r"(\1)", s)
        s = re.sub(r"\\cite[pt]?\{([^}]*)\}", r"[\1]", s)
        s = re.sub(r"\\textbf\{([^{}]*)\}", r"<b>\1</b>", s)
        s = re.sub(r"\\(?:emph|textit)\{([^{}]*)\}", r"<i>\1</i>", s)
        s = re.sub(r"\\url\{([^}]*)\}", r"\1", s)
        s = s.replace("~", "\u00a0").replace("---", "—").replace("--", "–").replace("``", "“").replace("''", "”")
        out.append(re.sub(r"\\([%&_#$ ])", r"\1", s).replace("&amp;amp;", "&amp;"))
    return "".join(out)


def text_html(text):
    out = []
    for block in re.split(r"\n\s*\n", text):
        b = block.strip()
        while b:
            m = re.match(r"\\(section|subsection|subsubsection|paragraph|title)\*?\{([^}]*)\}", b)
            if m:
                h = {"title": "h2", "section": "h3", "subsection": "h4"}.get(m[1], "h5")
                out.append(f"<{h}>{inline(m[2])}</{h}>")
                b = b[m.end() :].strip()
                continue
            m = re.match(r"\\begin\{(itemize|enumerate)\}(.*?)\\end\{\1\}", b, re.S)
            if m:
                tag = "ul" if m[1] == "itemize" else "ol"
                out.append(f"<{tag}>" + "".join(f"<li>{inline(i.strip())}</li>" for i in m[2].split("\\item")[1:]) + f"</{tag}>")
                b = b[m.end() :].strip()
                continue
            m = re.search(r"\\(?:sub)*section\*?\{|\\paragraph\{|\\begin\{(?:itemize|enumerate)\}", b)
            cut = m.start() if m and m.start() else len(b)
            p = re.sub(r"\\(maketitle|noindent|medskip|bigskip|smallskip|centering)\b", "", b[:cut]).strip()
            if p:
                out.append(f"<p>{inline(p)}</p>")
            b = b[cut:].strip()
    return "\n".join(out)
