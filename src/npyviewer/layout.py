"""Free subplot layouts: a small text grid, like matplotlib's subplot_mosaic.

    A A B
    A A C
    D D D

Every name is one subplot; repeating a name makes it span several cells (the cells
of one name must form a rectangle); "." leaves a cell empty, and so does a row that
is shorter than the others (at its end). A subplot no variable is put into is not
drawn either (the space stays empty). Any subplot can be
split into its own grid with a line "name = <rows separated by />":

    A B
    C C
    C = c1 c2 / c3 c3

Row heights and column widths of the top grid are given separately (e.g. "2 1").
The layout is stored in the figure options (PlotOptions.layout) as a dict:
    {"grid": text, "heights": "2 1", "widths": "", "subplots": {name: {property: value}}}
Subplot properties: title, xlabel, ylabel, xmin, xmax, ymin, ymax, logx, logy, equal,
sharex, sharey (group names: subplots with the same group share that axis),
ylabel_right, ymin_right, ymax_right, logy_right (the second y axis).

A split name can be repeated for every group of files ("subsubplots"):
    spec["repeat"] = {"G": {"by": "freq", "arrange": "row" | "column" | "grid", "ncols": 0}}
with "G = psd fit / resid resid": the block psd/fit/resid is drawn once per value of
the variable freq, each copy with only that group's files.
"""

import re

NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
PROPERTIES = ("title", "xlabel", "ylabel", "xmin", "xmax", "ymin", "ymax", "logx", "logy", "equal",
              "sharex", "sharey", "ylabel_right", "ymin_right", "ymax_right", "logy_right",
              "xticks", "yticks", "xrot", "lines", "legend")


class LayoutError(ValueError):
    pass


def is_active(spec) -> bool:
    return bool(spec) and bool(str(spec.get("grid", "")).strip())


def _rows(text: str) -> list[list[str]]:
    rows = [line.split() for line in text.replace("/", "\n").splitlines() if line.strip()]
    if not rows:
        raise LayoutError("the grid is empty")
    width = max(len(row) for row in rows)
    rows = [row + ["."] * (width - len(row)) for row in rows]  # shorter rows: empty cells at the end
    for k, row in enumerate(rows):
        for token in row:
            if token != "." and not NAME.match(token):
                raise LayoutError(f"'{token}' is not a valid subplot name (letters, digits, _; '.' = empty)")
    return rows


def parse(text: str) -> tuple[list[list[str]], dict[str, list[list[str]]]]:
    """(top grid rows, {name: grid rows of its own})"""
    main_lines, defs = [], {}
    for line in str(text).splitlines():
        if "=" in line:
            name, _, rest = line.partition("=")
            name = name.strip()
            if not NAME.match(name):
                raise LayoutError(f"'{name}' is not a valid subplot name")
            if name in defs:
                raise LayoutError(f"'{name}' is split twice")
            defs[name] = _rows(rest)
        elif line.strip():
            main_lines.append(line)
    return _rows("\n".join(main_lines)), defs


def _boxes(rows: list[list[str]]) -> dict[str, tuple[int, int, int, int]]:
    """{name: (row0, row1, col0, col1)} - checking that every name is a rectangle."""
    cells: dict[str, list[tuple[int, int]]] = {}
    for r, row in enumerate(rows):
        for c, token in enumerate(row):
            if token != ".":
                cells.setdefault(token, []).append((r, c))
    boxes = {}
    for name, where in cells.items():
        r0, r1 = min(r for r, _ in where), max(r for r, _ in where) + 1
        c0, c1 = min(c for _, c in where), max(c for _, c in where) + 1
        if len(where) != (r1 - r0) * (c1 - c0):
            raise LayoutError(f"the cells of '{name}' do not form a rectangle")
        boxes[name] = (r0, r1, c0, c1)
    return boxes


def _ratios(text, n: int, what: str):
    if not str(text or "").strip():
        return None
    try:
        values = [float(v) for v in str(text).replace(",", " ").split()]
    except ValueError:
        raise LayoutError(f"{what}: numbers separated by spaces, e.g. '2 1'") from None
    if len(values) != n or any(v <= 0 for v in values):
        raise LayoutError(f"{what}: {n} positive numbers needed (one per {'row' if what.startswith('row') else 'column'})")
    return values


def names(spec) -> list[str]:
    """The subplots (leaves) in reading order."""
    rows, defs = parse(spec.get("grid", ""))
    out: list[str] = []

    def walk(grid, seen):
        for row in grid:
            for token in row:
                if token == "." or token in out:
                    continue
                if token in defs:
                    if token in seen:
                        raise LayoutError(f"'{token}' is split into itself")
                    walk(defs[token], seen | {token})
                else:
                    out.append(token)
    walk(rows, set())
    if not out:
        raise LayoutError("no subplot in the grid")
    return out


def slots(fig, spec) -> dict:
    """{subplot name: matplotlib SubplotSpec} for the figure (create axes from them)."""
    rows, defs = parse(spec.get("grid", ""))
    names(spec)  # checks the nesting
    out = {}

    def place(grid, gridspec):
        for name, (r0, r1, c0, c1) in _boxes(grid).items():
            slot = gridspec[r0:r1, c0:c1]
            if name in defs:
                inner = defs[name]
                place(inner, slot.subgridspec(len(inner), len(inner[0])))
            else:
                out[name] = slot

    top = fig.add_gridspec(len(rows), len(rows[0]),
                           height_ratios=_ratios(spec.get("heights"), len(rows), "row heights"),
                           width_ratios=_ratios(spec.get("widths"), len(rows[0]), "column widths"))
    place(rows, top)
    return out


ARRANGEMENTS = {"row": "side by side", "column": "below each other", "grid": "in a grid"}
ALL = "__all__"  # spec["repeat"][ALL]: the whole layout, once per group


def blocks(spec) -> list[str]:
    """The names that are split into their own grid ("C = c1 c2"), in reading order."""
    rows, defs = parse(spec.get("grid", ""))
    out: list[str] = []

    def walk(grid):
        for row in grid:
            for token in row:
                if token in defs and token not in out:
                    out.append(token)
                    walk(defs[token])
    walk(rows)
    return out


def repeats(spec) -> dict[str, dict]:
    """{block: {"by": variable, "arrange": "row"/"column"/"grid", "ncols": int}}: blocks
    drawn once per group of files with the same value of `by` (spec["repeat"])."""
    try:
        known = set(blocks(spec)) | {ALL}
    except LayoutError:
        return {}
    out = {}
    for name, r in (spec.get("repeat") or {}).items():
        if name in known and isinstance(r, dict) and str(r.get("by", "")).strip():
            arrange = r.get("arrange") if r.get("arrange") in ARRANGEMENTS else "row"
            try:
                ncols = max(0, int(r.get("ncols", 0) or 0))
            except (TypeError, ValueError):
                ncols = 0
            out[name] = {"by": str(r["by"]).strip(), "arrange": arrange, "ncols": ncols}
            if name == ALL and r.get("separate"):
                out[name]["separate"] = True  # (the window: one figure per group, drawn in parallel)
    return out


def arrangement(n: int, arrange: str, ncols: int = 0) -> tuple[int, int]:
    """(rows, columns) for n copies of a repeated block."""
    n = max(n, 1)
    if arrange == "row":
        return 1, n
    if arrange == "column":
        return n, 1
    nc = min(ncols, n) if ncols else int(-(-n ** 0.5 // 1))
    return -(-n // nc), nc


def figure_of(slot, default=None):
    """The (sub)figure a SubplotSpec's grid belongs to (blocks with a title are subfigures)."""
    try:
        return slot.get_gridspec().figure or default
    except AttributeError:
        return default


def instances(fig, spec, counts: dict, colorbar: bool = False, titled=()) -> dict:
    """Like slots(), with repeated blocks: {subplot name: [(SubplotSpec, (block, k) or None,
    is in the top row of its block copy)]}. counts: {block: (copies, arrange, ncols)}.
    colorbar: also a narrow column at the right, as out[None].
    titled: blocks (ALL for the whole layout) with a title of their own: every copy of them
    becomes a subfigure (its title gets room in the layout); out[("title", block)] =
    [(subfigure, (block, k) or None)]."""
    rows, defs = parse(spec.get("grid", ""))
    names(spec)
    out: dict = {}
    titled = set(titled or ())

    def grid_in(slot, block, inst, nr, nc, **ratios):
        """The grid for one copy of a block: in a subfigure if the block has a title."""
        if block in titled:
            sub = figure_of(slot, fig).add_subfigure(slot)
            out.setdefault(("title", block), []).append((sub, inst))
            return sub.add_gridspec(nr, nc, **ratios)
        return slot.subgridspec(nr, nc, **ratios)

    def place(grid, gridspec, inst, top):
        for name, (r0, r1, c0, c1) in _boxes(grid).items():
            slot = gridspec[r0:r1, c0:c1]
            at_top = top and r0 == 0
            if name in defs and name in counts:
                if inst is not None:
                    raise LayoutError(f"'{name}' is repeated inside the repeated "
                                      + ("whole layout" if inst[0] == ALL else f"'{inst[0]}'"))
                n, arrange, ncols = counts[name]
                nr, nc = arrangement(n, arrange, ncols)
                outer = slot.subgridspec(nr, nc)
                inner = defs[name]
                single = len(inner) == 1 and len(inner[0]) == 1 and inner[0][0] not in defs and inner[0][0] != "."
                for k in range(n):
                    cell = outer[k // nc, k % nc]
                    if single and name not in titled:
                        out.setdefault(inner[0][0], []).append((cell, (name, k), True))
                        continue
                    place(inner, grid_in(cell, name, (name, k), len(inner), len(inner[0])), (name, k), True)
            elif name in defs:
                inner = defs[name]
                place(inner, grid_in(slot, name, inst, len(inner), len(inner[0])), inst,
                      at_top and name not in titled)
            else:
                out.setdefault(name, []).append((slot, inst, at_top))

    widths = _ratios(spec.get("widths"), len(rows[0]), "column widths")
    heights = _ratios(spec.get("heights"), len(rows), "row heights")
    if colorbar:
        outer = fig.add_gridspec(1, 2, width_ratios=[40, 1], wspace=0.02)
        area = outer[0, 0]
        out[None] = outer[0, 1]
    else:
        area = None
    if ALL in counts:  # the whole layout once per group: the groups outside, the layout inside each
        n, arrange, ncols = counts[ALL]
        nr, nc = arrangement(n, arrange, ncols)
        copies = area.subgridspec(nr, nc) if area is not None else fig.add_gridspec(nr, nc)
        single = len(rows) == 1 and len(rows[0]) == 1 and rows[0][0] not in defs and rows[0][0] != "."
        for k in range(n):
            cell = copies[k // nc, k % nc]
            if single and ALL not in titled:  # one subplot per copy: the cell itself (fewer nested grids)
                out.setdefault(rows[0][0], []).append((cell, (ALL, k), True))
                continue
            top = grid_in(cell, ALL, (ALL, k), len(rows), len(rows[0]), height_ratios=heights, width_ratios=widths)
            place(rows, top, (ALL, k), True)
        return out
    if area is not None:
        top = area.subgridspec(len(rows), len(rows[0]), height_ratios=heights, width_ratios=widths)
    else:
        top = fig.add_gridspec(len(rows), len(rows[0]), height_ratios=heights, width_ratios=widths)
    place(rows, top, None, False)
    return out


def from_rows_cols(variables) -> str:
    """The text grid of the current Row/Col layout (subplots named A, B, ...)."""
    ys = [v for v in variables if v.role == "y"]
    rows = sorted({v.row for v in ys}) or [1]
    cols = sorted({v.col for v in ys}) or [1]
    grid = [["." for _ in cols] for _ in rows]
    letters = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    for c in cols:
        for r in rows:
            if any((v.row, v.col) == (r, c) for v in ys):
                grid[rows.index(r)][cols.index(c)] = next(letters, f"S{r}_{c}")
    return "\n".join(" ".join(row) for row in grid)


def cell_of(variables, row: int, col: int, spec) -> str:
    """The subplot name from_rows_cols gave to (row, col)."""
    text = from_rows_cols(variables)
    ys = [v for v in variables if v.role == "y"]
    rows = sorted({v.row for v in ys}) or [1]
    cols = sorted({v.col for v in ys}) or [1]
    grid = [line.split() for line in text.splitlines()]
    try:
        return grid[rows.index(row)][cols.index(col)]
    except (ValueError, IndexError):
        return ""


def number(value):
    """A limit from the text field ('' -> None)."""
    try:
        return float(value) if str(value).strip() else None
    except (TypeError, ValueError):
        return None
