"""Lines drawn over a subplot: Figure -> Layout... -> "Lines" (per subplot), and the
Plot setup styles "Vertical lines" / "Horizontal lines" of a variable.

The Lines text: entries separated by ";" (or new lines), each

    x = 5                      vertical line(s): a number, a list, or an expression
    y = 0                      horizontal line(s)
    line(x0, y0, x1, y1)       an endless straight line through two points
    slope(x0, y0, m)           an endless line through a point with slope m
    seg(x0, y0, x1, y1)        a line segment
    xspan(x0, x1)              a shaded band between two x values (yspan likewise)

optionally followed by a style in brackets (matplotlib's format, e.g. [r--], [C1:], [k])
and a legend label in quotes:  x = f0 [C3--] "resonance".
Values can be expressions: numbers, numpy (pi, sqrt, ...), and the plot variables - a
variable with the same value for all files of the subplot (e.g. a gparam or an fmean per
group, in a copy per group: that group's value) gives that value; a number per file gives
a line at every distinct value.

Self-contained (numpy and matplotlib only): exported scripts copy these functions.
"""

import re

import numpy as np

OVERLAY_NAMES = {k: getattr(np, k) for k in (
    "pi", "e", "inf", "nan", "sqrt", "exp", "log", "log10", "log2", "sin", "cos", "tan", "arcsin", "arccos",
    "arctan", "arctan2", "sinh", "cosh", "tanh", "abs", "mean", "median", "min", "max", "std", "sum", "floor",
    "ceil", "round", "hypot", "deg2rad", "rad2deg", "array", "arange", "linspace", "nanmean", "nanmedian",
    "nanmin", "nanmax", "real", "imag", "angle")}
OVERLAY_NAMES["np"] = np
OVERLAY_KINDS = ("x", "y", "line", "slope", "seg", "xspan", "yspan")


def overlay_entries(text):
    """Split the Lines text at ';' and new lines (not inside brackets, parentheses or quotes)."""
    out, depth, quote, cur = [], 0, "", ""
    for ch in str(text or ""):
        if quote:
            cur += ch
            if ch == quote:
                quote = ""
            continue
        if ch in "\"'":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch in ";\n" and depth == 0:
            if cur.strip():
                out.append(cur.strip())
            cur = ""
            continue
        cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def parse_overlay(entry):
    """One entry -> (kind, argument text, format, label)."""
    rest = entry.strip()
    label = ""
    m = re.search(r"""(["'])(.*?)\1\s*$""", rest)
    if m:
        label, rest = m.group(2), rest[:m.start()].strip()
    fmt = ""
    m = re.search(r"\s\[\s*([A-Za-z0-9#:.\-]*)\s*\]\s*$", rest)  # (a space before: not an index a[k])
    if m and not re.fullmatch(r"[\d.]*", m.group(1)) and not rest[:m.start()].rstrip().endswith(("=", ",", "(")):
        fmt, rest = m.group(1), rest[:m.start()].strip()
    m = re.match(r"^([xy])\s*=(?!=)\s*(.+)$", rest, re.S)
    if m:
        return m.group(1), m.group(2).strip(), fmt, label
    m = re.match(r"^(line|slope|seg|xspan|yspan)\s*\((.*)\)$", rest, re.S)
    if m:
        return m.group(1), m.group(2).strip(), fmt, label
    raise ValueError("not understood (x = ..., y = ..., line(...), slope(...), seg(...), xspan(...), yspan(...))")


def overlay_values(values):
    """A variable's value for overlay lines from its per-file values: the value itself when
    all files have the same, otherwise the distinct numbers (one line each)."""
    values = [v for v in values if v is not None and not isinstance(v, Exception)]
    if not values:
        raise ValueError("no value")
    first = values[0]
    try:
        if all(v is first or np.array_equal(np.asarray(v), np.asarray(first)) for v in values[1:]):
            return first
    except (TypeError, ValueError):
        pass
    flat = []
    for v in values:
        a = np.asarray(v)
        if a.dtype.kind not in "biuf":
            raise ValueError("differs between the files and is not a number")
        flat.extend(np.ravel(a).tolist())
    return np.unique(np.asarray(flat, dtype=float))


class _Names(dict):
    """Names in overlay expressions: numpy & co., then the plot variables (looked up on use)."""

    def __init__(self, lookup):
        super().__init__()
        self.lookup = lookup

    def __missing__(self, name):
        if name in OVERLAY_NAMES:
            return OVERLAY_NAMES[name]
        try:
            value = self.lookup(name)
        except KeyError:
            raise NameError(f"name '{name}' is not defined") from None
        self[name] = value
        return value


def overlay_eval(text, lookup):
    """The value(s) of an argument text: a number, an array, or a tuple of them."""
    return eval(compile(text, "<lines>", "eval"), {"__builtins__": {}}, _Names(lookup))  # noqa: S307


def overlay_style(fmt, label, kind):
    """matplotlib keywords for a line / band from a format like 'r--' and a label."""
    kw = {"color": "0.25", "linestyle": "--", "linewidth": 1.0, "zorder": 4}
    if kind in ("xspan", "yspan"):
        kw = {"color": "0.5", "alpha": 0.15, "linewidth": 0, "zorder": 0.5}
    if fmt:
        from matplotlib.axes._base import _process_plot_format
        if re.fullmatch(r"C\d+.*|#[0-9a-fA-F]{6}.*", fmt):
            m = re.match(r"(C\d+|#[0-9a-fA-F]{6})(.*)", fmt)
            color, style = m.group(1), m.group(2)
        else:
            color, style = None, fmt
        ls, _marker, c = _process_plot_format(style) if style else (None, None, None)
        if color or c is not None:
            kw["color"] = color or c
        if ls is not None and kind not in ("xspan", "yspan"):
            kw["linestyle"] = ls
        elif not style.strip("bgrcmykw") and kind not in ("xspan", "yspan"):
            kw["linestyle"] = "-" if color or c is not None else kw["linestyle"]
    if label:
        kw["label"] = label
    return kw


def _numbers(value):
    a = np.ravel(np.asarray(value, dtype=float))
    return a[np.isfinite(a)]


def draw_overlays(ax, text, lookup):
    """Draw the Lines text on ax; lookup(name) gives a variable's value (KeyError: unknown).
    Returns the errors (texts) - the other entries are still drawn."""
    errors = []
    for entry in overlay_entries(text):
        try:
            kind, args, fmt, label = parse_overlay(entry)
            kw = overlay_style(fmt, label, kind)
            value = overlay_eval(args, lookup)
            if kind in ("x", "y"):
                pos = _numbers(value)
                if not len(pos):
                    raise ValueError("no number")
                trans = ax.get_xaxis_transform() if kind == "x" else ax.get_yaxis_transform()
                kw.pop("zorder", None)
                if kind == "x":
                    ax.vlines(pos, 0, 1, transform=trans, zorder=4, **kw)
                else:
                    ax.hlines(pos, 0, 1, transform=trans, zorder=4, **kw)
                continue
            nums = [float(np.asarray(v, dtype=float)) for v in (value if isinstance(value, tuple) else (value,))]
            need = {"line": 4, "seg": 4, "slope": 3, "xspan": 2, "yspan": 2}[kind]
            if len(nums) != need:
                raise ValueError(f"{kind}(...) needs {need} numbers, got {len(nums)}")
            if kind == "line":
                ax.axline((nums[0], nums[1]), (nums[2], nums[3]), **kw)
            elif kind == "slope":
                ax.axline((nums[0], nums[1]), slope=nums[2], **kw)
            elif kind == "seg":
                ax.plot([nums[0], nums[2]], [nums[1], nums[3]], scalex=False, scaley=False, **kw)
            elif kind == "xspan":
                ax.axvspan(nums[0], nums[1], **kw)
            else:
                ax.axhspan(nums[0], nums[1], **kw)
        except Exception as e:  # noqa: BLE001 - shown in the subplot
            errors.append(f"Lines: {entry}: {type(e).__name__}: {e}" if not isinstance(e, (ValueError, NameError))
                          else f"Lines: {entry}: {e}")
    return errors


def legend_text(template, lookup, extra=None):
    """A legend label from a template like "mean of psd, f1 = {f1:g} Hz": every {expression}
    (with an optional :format) is evaluated like the Lines values - variables with one value
    for the line's files, numpy names, and `extra` names (name, file, group, n). A part that
    fails shows as {?expression}."""
    import string
    extra = extra or {}

    def look(name):
        if name in extra:
            return extra[name]
        return lookup(name)
    out = []
    for literal, field, spec, conv in string.Formatter().parse(str(template)):
        out.append(literal)
        if field is None:
            continue
        try:
            value = overlay_eval(field, look) if field.strip() else ""
            if isinstance(value, np.ndarray) and value.size == 1:
                value = value.item()
            if conv == "r":
                value = repr(value)
            elif conv == "s":
                value = str(value)
            out.append(format(value, spec or ""))
        except Exception:  # noqa: BLE001 - shown in place, the rest still works
            out.append("{?" + field + "}")
    return "".join(out)
