"""Evaluating user expressions such as ``sqrt(x**2 + y**2)``.

All public NumPy names are available directly (sqrt, abs, arctan2, unwrap,
mean, fft, ...), plus ``np``, the helpers below and ``d`` (the whole file).
Add your own helper functions to HELPERS to make them usable in expressions.
"""

import builtins
import io
import keyword
import tokenize
from functools import lru_cache
from typing import Any

import numpy as np


def movavg(a, n: int):
    """Moving average over n points (same length as input)."""
    a = np.asarray(a)
    return np.convolve(a, np.ones(int(n)) / int(n), mode="same")


def db(a):
    """20·log10(|a|)"""
    return 20 * np.log10(np.abs(a))


def normalize(a):
    """Scale to the range 0..1."""
    a = np.asarray(a, dtype=float)
    return (a - np.nanmin(a)) / (np.nanmax(a) - np.nanmin(a))


HELPERS = {
    "movavg": movavg,
    "db": db,
    "normalize": normalize,
    "deg": np.rad2deg,
    "rad": np.deg2rad,
}

_SAFE_BUILTINS = {
    k: getattr(builtins, k)
    for k in (
        "abs", "min", "max", "sum", "round", "len", "range", "float", "int",
        "complex", "bool", "str", "list", "tuple", "dict", "zip", "enumerate",
        "isinstance", "slice", "True", "False", "None",
    )
}


def _import(*args, **kwargs):
    """NumPy methods (e.g. a.std()) import internally. Called from here, the import runs
    with the normal builtins - PySide6 replaces __import__ with a hook that looks for its
    original there and aborts the whole program if it is missing."""
    return builtins.__import__(*args, **kwargs)


_SAFE_BUILTINS["__import__"] = _import


# Names from the user's own user_functions.py (userscript.py); set by set_user_namespace.
USER_NAMES: dict[str, Any] = {}
USER_VERSION = ""
USER_SOURCE: str | None = None  # the code the names came from (helper processes run it too)


def base_namespace() -> dict[str, Any]:
    ns: dict[str, Any] = {}
    ns.update({name: getattr(np, name) for name in dir(np) if not name.startswith("_")})
    ns.update(np=np, pi=np.pi, e=np.e, j=1j)
    ns.update(HELPERS)
    ns.update(USER_NAMES)
    from .fileagg import raise_error
    ns["__fileagg_error"] = raise_error  # misuse of fmean & co. (fileagg.expand)
    return ns


def set_user_namespace(names: dict[str, Any], version: str, source: str | None = None) -> None:
    """Make the user's functions available in expressions (clears derived caches).
    source: the code that defined them (else helper processes cannot use them)."""
    global USER_NAMES, USER_VERSION, USER_SOURCE, _GLOBALS, _BASE_LOOKUP
    USER_NAMES, USER_VERSION, USER_SOURCE = dict(names), version, source
    _GLOBALS = None
    _BASE_LOOKUP = None
    for fn in (elementwise, rowwise, rowwise_code):
        fn.cache_clear()
    for hook in _USER_HOOKS:
        hook()


_USER_HOOKS: list = []  # called after set_user_namespace (e.g. evaluation's cached base)


def rename_in_expression(expr: str, old: str, new: str) -> str:
    """Rename variable `old` to `new`, leaving strings and attributes alone.

    ``d['meta']['T'] * T`` with T -> temp gives ``d['meta']['T'] * temp``.
    """
    import io
    import tokenize

    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(expr).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return expr  # unfinished expression: leave it as it is
    out, prev = [], None
    for tok in tokens:
        is_attr = prev is not None and prev.type == tokenize.OP and prev.string == "."
        if tok.type == tokenize.NAME and tok.string == old and not is_attr:
            tok = tok._replace(string=new)
        out.append(tok)
        if tok.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT):
            prev = tok
    # rebuild with the original column positions, then fix the length change
    pieces, line_end = [], 0
    for tok in out:
        if tok.type in (tokenize.ENDMARKER, tokenize.NEWLINE, tokenize.NL):
            continue
        start = tok.start[1]
        pieces.append(expr[line_end:start] if start > line_end else "")
        pieces.append(tok.string)
        line_end = tok.end[1]
    return "".join(pieces) + expr[line_end:]


@lru_cache(maxsize=4096)
def compiled(expr: str):
    """The expression compiled once (cached - evaluated for thousands of files)."""
    if not expr or not expr.strip():
        raise ValueError("empty expression")
    return compile(expr.strip(), "<expression>", "eval")


def evaluate(expr: str, namespace: dict[str, Any]) -> Any:
    return eval(compiled(expr), {"__builtins__": _SAFE_BUILTINS, **namespace})  # noqa: S307


_GLOBALS: dict | None = None


def evaluate_fast(expr: str, local: dict[str, Any]) -> Any:
    """evaluate() with the NumPy names shared instead of copied (`local` holds the
    rest). Only for expressions without nested scopes (comprehensions, lambdas),
    e.g. those accepted by elementwise()."""
    global _GLOBALS
    if _GLOBALS is None:
        _GLOBALS = {"__builtins__": _SAFE_BUILTINS, **base_namespace()}
    return eval(compiled(expr), _GLOBALS, local)  # noqa: S307


# ------------------------------------------------- element-wise expressions ---
# Functions that work element by element besides NumPy ufuncs, with the allowed
# numbers of (positional) arguments.
_ELEMENTWISE_FUNCS = {
    "where": {3}, "clip": {3}, "nan_to_num": {1}, "real": {1}, "imag": {1},
    "angle": {1}, "round": {1, 2}, "around": {1, 2}, "sinc": {1}, "db": {1},
}


class Elementwise:
    """What an element-wise expression needs: names of values, names of functions."""

    def __init__(self, values: tuple, funcs: tuple):
        self.values = values  # free names used as values
        self.funcs = funcs    # names that must be the NumPy/helper functions (not file keys)


@lru_cache(maxsize=4096)
def elementwise(expr: str) -> "Elementwise | None":
    """Elementwise(...) if the expression works element by element, else None.

    Then evaluating it on arrays stacked along a new first axis (one row per
    file) gives, row by row, exactly what evaluating it per file gives - so many
    small files can be computed with one NumPy call. Allowed: numbers, names,
    arithmetic (+ - * / // % **, no @), comparisons, & | ^ ~, .real / .imag,
    and calls of NumPy ufuncs (sqrt, arctan2, exp, abs, ...) or the functions in
    _ELEMENTWISE_FUNCS with positional arguments only. Everything else
    (mean, fft, indexing, d[...], ...) is computed per file.
    """
    import ast

    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except (SyntaxError, ValueError):
        return None
    base = _base_lookup()
    values, funcs = [], []

    def func_ok(node, nargs) -> bool:
        if isinstance(node, ast.Name):
            name, obj = node.id, base.get(node.id)
            owner = name
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "np":
            name, obj, owner = node.attr, getattr(np, node.attr, None), "np"
        else:
            return False
        if isinstance(obj, np.ufunc):
            ok = obj.nin == nargs
        elif getattr(obj, "_npyviewer_kind", None) == "elementwise":
            ok = True
        else:
            ok = nargs in _ELEMENTWISE_FUNCS.get(name, ()) and (owner == "np" or base.get(name) is not None)
        if ok:
            funcs.append(owner)
        return ok

    def check(node) -> bool:
        if isinstance(node, ast.Expression):
            return check(node.body)
        if isinstance(node, ast.Constant):
            return type(node.value) in (int, float, complex, bool)
        if isinstance(node, ast.Name):
            values.append(node.id)
            return True
        if isinstance(node, ast.BinOp):
            return not isinstance(node.op, ast.MatMult) and check(node.left) and check(node.right)
        if isinstance(node, ast.UnaryOp):
            return not isinstance(node.op, ast.Not) and check(node.operand)
        if isinstance(node, ast.Compare):
            return len(node.ops) == 1 and check(node.left) and check(node.comparators[0])
        if isinstance(node, ast.Attribute):
            return node.attr in ("real", "imag") and check(node.value)
        if isinstance(node, ast.Call):
            return (not node.keywords and not any(isinstance(a, ast.Starred) for a in node.args)
                    and func_ok(node.func, len(node.args)) and all(check(a) for a in node.args))
        return False

    if not check(tree):
        return None
    return Elementwise(tuple(dict.fromkeys(values)), tuple(dict.fromkeys(funcs)))


_BASE_LOOKUP: dict | None = None


def _base_lookup() -> dict:
    global _BASE_LOOKUP
    if _BASE_LOOKUP is None:
        _BASE_LOOKUP = base_namespace()
    return _BASE_LOOKUP


@lru_cache(maxsize=4096)
def expression_names(expr: str) -> tuple[str, ...]:
    """Free names in an expression (no attributes, keyword args or keywords)."""
    try:
        toks = [t for t in tokenize.generate_tokens(io.StringIO(expr).readline)
                if t.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT,
                                  tokenize.ENDMARKER)]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return []
    names = []
    for i, t in enumerate(toks):
        if t.type != tokenize.NAME or keyword.iskeyword(t.string):
            continue
        prev = toks[i - 1] if i else None
        nxt = toks[i + 1] if i + 1 < len(toks) else None
        if prev is not None and prev.string == ".":
            continue
        if nxt is not None and nxt.string == "=" and prev is not None and prev.string in "(,":
            continue  # keyword argument
        names.append(t.string)
    return tuple(names)


# --------------------------------------------------- row-wise expressions ---
# With every file a row of a stacked array, these work row by row: one call on the
# stack gives what one call per file gives. Rewrites make functions that would
# otherwise look at the whole array work along the rows (the last axis).
def _row_normalize(a):
    a = np.asarray(a, dtype=float)
    low = np.nanmin(a, axis=-1, keepdims=True)
    return (a - low) / (np.nanmax(a, axis=-1, keepdims=True) - low)


_ROW_EXTRAS = {"__rw_normalize": _row_normalize,
               "__rw_col": lambda a: np.asarray(a).reshape(-1, 1)}  # one number per row -> a column

_REDUCTIONS = ("mean", "sum", "std", "var", "min", "max", "amin", "amax", "median", "prod", "ptp",
               "average", "any", "all", "argmax", "argmin", "nanmean", "nansum", "nanstd", "nanvar",
               "nanmin", "nanmax", "nanmedian", "nanprod", "nanargmax", "nanargmin")
_REDUCE_METHODS = ("mean", "sum", "std", "var", "min", "max", "prod", "any", "all", "argmax", "argmin")


def _row_table():
    """numpy function -> (kind, max extra positional args, extra keywords)."""
    t = {}
    for f in (np.fft.fft, np.fft.ifft, np.fft.rfft, np.fft.irfft, np.fft.hfft, np.fft.ihfft):
        t[f] = ("row", 1, {})          # along the last axis already; n may be given
    t[np.diff] = ("row", 1, {})
    t[np.unwrap] = ("row", 1, {})
    t[np.sort] = ("row", 0, {})
    for f in (np.cumsum, np.cumprod, np.nancumsum, np.nancumprod, np.flip):
        t[f] = ("row", 0, {"axis": -1})
    t[np.roll] = ("row_need1", 1, {"axis": -1})
    t[np.fft.fftshift] = ("row", 0, {"axes": -1})
    t[np.fft.ifftshift] = ("row", 0, {"axes": -1})
    for name in _REDUCTIONS:
        t[getattr(np, name)] = ("reduce", 0, {"axis": -1, "keepdims": True})
    return t


_ROW_TABLE: dict | None = None


class _NotRowwise(Exception):
    pass


class _RowAnalyzer:
    """Checks an expression and rewrites it for stacked rows.

    ranks: name -> 0 (one number per file) or 1 (a 1-D array per file); None to
    only collect the names (every unknown name counts as a per-file array).
    Rank of a subexpression: 0, 1, or None (the same for all files: numbers, pi...).
    """

    def __init__(self, ranks):
        global _ROW_TABLE
        if _ROW_TABLE is None:
            _ROW_TABLE = _row_table()
        self.ranks, self.base = ranks, _base_lookup()
        self.values, self.funcs = [], []

    def rank_of(self, name):
        if self.ranks is None:
            self.values.append(name)
            obj = self.base.get(name)
            return None if isinstance(obj, (int, float, complex)) and not isinstance(obj, bool) else 1
        if name in self.ranks:
            return self.ranks[name]
        obj = self.base.get(name)
        if isinstance(obj, (int, float, complex)) and not isinstance(obj, bool):
            return None
        raise _NotRowwise(name)

    @staticmethod
    def _join(*ranks):
        ranks = [r for r in ranks if r is not None]
        return max(ranks) if ranks else None

    def _callee(self, node):
        """(numpy object, root name) of a function like sort, np.fft.rfft, fft.rfft."""
        if isinstance(node, ast_mod().Name):
            if self.ranks is not None and node.id in self.ranks:
                return None, None
            return self.base.get(node.id), node.id
        if isinstance(node, ast_mod().Attribute):
            obj, root = self._callee(node.value)
            if obj is None or not (isinstance(obj, type(np)) or obj is np):
                return None, None
            return getattr(obj, node.attr, None), root
        return None, None

    def visit(self, node):
        ast = ast_mod()
        if isinstance(node, ast.Constant):
            if type(node.value) in (int, float, complex, bool):
                return node, None
            raise _NotRowwise("constant")
        if isinstance(node, ast.Name):
            return node, self.rank_of(node.id)
        if isinstance(node, ast.BinOp) and not isinstance(node.op, ast.MatMult):
            node.left, a = self.visit(node.left)
            node.right, b = self.visit(node.right)
            return node, self._join(a, b)
        if isinstance(node, ast.UnaryOp) and not isinstance(node.op, ast.Not):
            node.operand, a = self.visit(node.operand)
            return node, a
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            node.left, a = self.visit(node.left)
            node.comparators[0], b = self.visit(node.comparators[0])
            return node, self._join(a, b)
        if isinstance(node, ast.Attribute) and node.attr in ("real", "imag"):
            node.value, a = self.visit(node.value)
            return node, a
        if isinstance(node, ast.Subscript):
            return self._subscript(node)
        if isinstance(node, ast.Call):
            return self._call(node)
        raise _NotRowwise(type(node).__name__)

    def _subscript(self, node):
        ast = ast_mod()
        node.value, a = self.visit(node.value)
        if a != 1:
            raise _NotRowwise("indexing a number")
        sl = node.slice
        try:
            if isinstance(sl, ast.Slice):
                parts = [None if p is None else ast.literal_eval(p) for p in (sl.lower, sl.upper, sl.step)]
                if not all(p is None or type(p) is int for p in parts):
                    raise _NotRowwise("slice")
                index, rank = sl, 1
            else:
                k = ast.literal_eval(sl)
                if type(k) is not int:
                    raise _NotRowwise("index")
                # x[k] -> x[..., k:k+1] (keeps a column, i.e. one number per file)
                index = ast.Slice(lower=ast.Constant(k), upper=None if k == -1 else ast.Constant(k + 1), step=None)
                rank = 0
        except (ValueError, TypeError, SyntaxError):
            raise _NotRowwise("index") from None
        node.slice = ast.Tuple(elts=[ast.Constant(Ellipsis), index], ctx=ast.Load())
        return node, rank

    def _constant_arg(self, node):
        ast = ast_mod()
        try:
            v = ast.literal_eval(node)
        except (ValueError, TypeError, SyntaxError):
            raise _NotRowwise("argument") from None
        if type(v) not in (int, float, complex, bool):
            raise _NotRowwise("argument")
        return node

    def _call(self, node):
        ast = ast_mod()
        if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
            raise _NotRowwise("starred")
        func = node.func
        # methods: x.mean(), x.cumsum(), x.conj()
        if isinstance(func, ast.Attribute) and self._callee(func)[0] is None:
            if node.args or node.keywords:
                raise _NotRowwise("method arguments")
            func.value, a = self.visit(func.value)
            if a is None:
                raise _NotRowwise("method of a constant")
            if func.attr in _REDUCE_METHODS:
                node.keywords = [ast.keyword("axis", ast.Constant(-1)), ast.keyword("keepdims", ast.Constant(True))]
                return node, 0
            if func.attr in ("cumsum", "cumprod"):
                node.keywords = [ast.keyword("axis", ast.Constant(-1))]
                return node, a
            if func.attr == "conj":
                return node, a
            raise _NotRowwise("method")
        obj, root = self._callee(func)
        if obj is None:
            raise _NotRowwise("function")
        if self.ranks is None:
            self.funcs.append(root)
        nargs = len(node.args)
        # element-wise: ufuncs and the element-wise helpers
        if isinstance(obj, np.ufunc) or (isinstance(func, ast.Name) and func.id in _ELEMENTWISE_FUNCS):
            if node.keywords or (isinstance(obj, np.ufunc) and obj.nin != nargs) or (
                    not isinstance(obj, np.ufunc) and nargs not in _ELEMENTWISE_FUNCS[func.id]):
                raise _NotRowwise("arguments")
            ranks = []
            for k, arg in enumerate(node.args):
                node.args[k], r = self.visit(arg)
                ranks.append(r)
            return node, self._join(*ranks)
        user_kind = getattr(obj, "_npyviewer_kind", None)
        if user_kind == "elementwise":  # the user's @elementwise function
            ranks = []
            for k, arg in enumerate(node.args):
                node.args[k], r = self.visit(arg)
                ranks.append(r)
            for kw in node.keywords:
                self._constant_arg(kw.value)
            return node, self._join(*ranks)
        if user_kind in ("rows", "reduce"):  # the user's @rowwise function
            if nargs < 1:
                raise _NotRowwise("arguments")
            node.args[0], a = self.visit(node.args[0])
            if a != 1:
                raise _NotRowwise("row function of a number")
            for k in range(1, nargs):
                node.args[k] = self._constant_arg(node.args[k])
            for kw in node.keywords:
                self._constant_arg(kw.value)
            if user_kind == "reduce":
                return ast.Call(func=ast.Name("__rw_col", ast.Load()), args=[node], keywords=[]), 0
            return node, 1
        if obj is normalize and nargs == 1 and not node.keywords:
            node.args[0], a = self.visit(node.args[0])
            node.func = ast.Name("__rw_normalize", ast.Load())
            return node, a
        spec = _ROW_TABLE.get(obj) if not isinstance(obj, type(np)) else None
        if spec is None:
            raise _NotRowwise("function")
        kind, extra, kwargs = spec
        if nargs < 1 or nargs - 1 > extra or (kind == "row_need1" and nargs != 2):
            raise _NotRowwise("arguments")
        allowed = {"ddof"} if kind == "reduce" else set()
        for kw in node.keywords:
            if kw.arg not in allowed:
                raise _NotRowwise("keyword")
            self._constant_arg(kw.value)
        node.args[0], a = self.visit(node.args[0])
        for k in range(1, nargs):
            node.args[k] = self._constant_arg(node.args[k])
        if a is None:
            raise _NotRowwise("constant argument")
        if kind != "reduce" and a != 1:
            raise _NotRowwise("row function of a number")
        node.keywords = node.keywords + [ast.keyword(k, ast.Constant(v)) for k, v in kwargs.items()]
        return node, (0 if kind == "reduce" else 1)


def ast_mod():
    import ast
    return ast


@lru_cache(maxsize=4096)
def rowwise(expr: str) -> "Elementwise | None":
    """Elementwise(names, functions) if the expression can work on stacked rows:
    element-wise operations plus functions along the rows (fft, rfft, diff, unwrap,
    sort, cumsum, mean/std/max... of a row, x[::n], x[k], ...). The exact check
    needs to know which inputs are numbers and which arrays: rowwise_code()."""
    ast = ast_mod()
    try:
        tree = ast.parse(expr.strip(), mode="eval")
        an = _RowAnalyzer(None)
        an.visit(tree.body)
    except (SyntaxError, ValueError, _NotRowwise, RecursionError):
        return None
    return Elementwise(tuple(dict.fromkeys(an.values)), tuple(dict.fromkeys(an.funcs)))


@lru_cache(maxsize=4096)
def rowwise_code(expr: str, ranks: tuple):
    """(code, rank of the result) of the expression rewritten for stacked rows -
    inputs: rank 1 names as (files, points), rank 0 names as (files, 1) - or None.
    ranks: ((name, 0 or 1), ...)."""
    ast = ast_mod()
    try:
        tree = ast.parse(expr.strip(), mode="eval")
        body, rank = _RowAnalyzer(dict(ranks)).visit(tree.body)
    except (SyntaxError, ValueError, _NotRowwise, RecursionError):
        return None
    if rank is None:
        return None
    tree = ast.fix_missing_locations(ast.Expression(body=body))
    return compile(tree, "<rows>", "eval"), rank


def evaluate_code(code, local: dict[str, Any]) -> Any:
    """Run code from rowwise_code() (NumPy names shared, `local` for the inputs)."""
    global _GLOBALS
    if _GLOBALS is None:
        _GLOBALS = {"__builtins__": _SAFE_BUILTINS, **base_namespace()}
    return eval(code, _GLOBALS, {**_ROW_EXTRAS, **local})  # noqa: S307
