"""Text that does not collide: find overlapping texts in a drawn figure, and fix the usual cases.

find_overlaps(fig, renderer) -> [Overlap]: every pair of texts (tick labels, axis
labels, titles, offset texts, legends, colour bar texts) that cover each other, tick
labels crowding each other on one axis, texts running over another subplot's plot
area, and texts cut off at the figure's edge.

fix(fig, draw): the "Avoid overlaps" option. After a first draw: crowded tick labels
get a shorter number format (10^n factor / offset) and fewer ticks (rotated if they are
still too wide); if texts of different subplots still collide, all text is made a
little smaller (at most twice). Returns what was done (for the status).
No Qt in here: used by the figure view and by tests.
"""

from dataclasses import dataclass

import numpy as np
from matplotlib.ticker import LogLocator, MaxNLocator, ScalarFormatter
from matplotlib.transforms import Bbox


@dataclass
class Item:
    ax: object          # the axes it belongs to (None: the figure)
    what: str           # "x tick labels", "title", ...
    boxes: list         # Bbox per text (several for tick labels)

    @property
    def union(self):
        from matplotlib.transforms import Bbox
        return Bbox.union(self.boxes)


@dataclass
class Overlap:
    text: str           # e.g. "title of B / x tick labels of A"
    boxes: list         # Bboxes (display pixels) to outline
    kind: str           # "crowded", "overlap", "plot area", "cut off"
    axes: tuple = ()    # the axes involved (for the fixes)
    axis: str = ""      # "x" / "y" for crowded tick labels

    def __post_init__(self):  # fixed copies (an axes' own bbox follows later size changes)
        self.boxes = [Bbox(b.get_points().copy()) for b in self.boxes]


def axes_name(ax) -> str:
    """A name for the user: the subplot's name in a free layout, Row/Col, or its title."""
    if ax is None:
        return "the figure"
    owner = getattr(ax, "_colorbar", None)
    if owner is not None:
        label = owner.ax.get_ylabel() or owner.ax.get_xlabel()
        return f"colour bar{f' ({label})' if label else ''}"
    name = getattr(ax, "_npyviewer_name", None)
    if name:
        title = ax.get_title()
        return f"{name}" + (f" ({title})" if title and title != name else "")
    cell = getattr(ax, "_npyviewer_cell", None)
    if cell:
        return f"row {cell[0]}, column {cell[1]}"
    title = ax.get_title()
    return f"'{title}'" if title else "a subplot"


def _visible_text_boxes(texts, renderer):
    out = []
    for t in texts:
        try:
            if t.get_visible() and t.get_text().strip():
                b = t.get_window_extent(renderer)
                if b.width > 0 and b.height > 0 and np.isfinite(b.bounds).all():
                    out.append(b)
        except Exception:  # noqa: BLE001 - e.g. texts without a figure position
            continue
    return out


def _tick_labels(axis, renderer):
    """Tick label texts that are actually drawn (inside the axis' view)."""
    lo, hi = sorted(axis.get_view_interval())
    labels = []
    for tick in axis.get_major_ticks():
        try:
            loc = tick.get_loc()
        except Exception:  # noqa: BLE001
            continue
        if loc is None or not (lo - 1e-9 * abs(hi - lo) <= loc <= hi + 1e-9 * abs(hi - lo)):
            continue
        for lab in (tick.label1, tick.label2):
            if lab.get_visible() and lab.get_text().strip():
                labels.append(lab)
    return labels


def all_axes(fig) -> list:
    """The figure's axes and their child axes (e.g. colour bars placed beside a heatmap)."""
    out = []
    for ax in fig.axes:
        out.append(ax)
        out += [c for c in getattr(ax, "child_axes", []) if c not in out]
    return out


def collect(fig, renderer) -> list[Item]:
    items = []
    for ax in all_axes(fig):
        if not ax.get_visible():
            continue
        for axis_name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
            boxes = _visible_text_boxes(_tick_labels(axis, renderer), renderer)
            if boxes:
                items.append(Item(ax, f"{axis_name} tick labels", boxes))
            for what, text in ((f"{axis_name} label", axis.label), (f"{axis_name} factor", axis.offsetText)):
                boxes = _visible_text_boxes([text], renderer)
                if boxes:
                    items.append(Item(ax, what, boxes))
        for what, text in (("title", ax.title), ("left title", ax._left_title), ("right title", ax._right_title)):
            boxes = _visible_text_boxes([text], renderer)
            if boxes:
                items.append(Item(ax, what, boxes))
        legend = ax.get_legend()
        if legend is not None and legend.get_visible():
            try:
                items.append(Item(ax, "legend", [legend.get_window_extent(renderer)]))
            except Exception:  # noqa: BLE001
                pass
    special = {id(getattr(fig, k, None)) for k in ("_suptitle", "_supxlabel", "_supylabel")}
    for sf in getattr(fig, "subfigs", []) or []:  # titles of blocks (subfigures)
        if getattr(sf, "_suptitle", None) is not None:
            boxes = _visible_text_boxes([sf._suptitle], renderer)
            if boxes:
                items.append(Item(None, "title of a block", boxes))
    for t in fig.texts:
        if id(t) in special:
            continue
        boxes = _visible_text_boxes([t], renderer)
        if boxes:
            items.append(Item(None, "figure text", boxes))
    if getattr(fig, "_suptitle", None) is not None:
        boxes = _visible_text_boxes([fig._suptitle], renderer)
        if boxes:
            items.append(Item(None, "title", boxes))
    return items


def _hit(a, b, pad: float = 0.5) -> bool:
    return (a.x0 + pad < b.x1 and b.x0 + pad < a.x1 and a.y0 + pad < b.y1 and b.y0 + pad < a.y1)


def _rotated(ax, axis: str) -> bool:
    kw = getattr(ax.xaxis if axis == "x" else ax.yaxis, "_major_tick_kw", None)
    if isinstance(kw, dict) and "labelrotation" in kw:  # (cheap: no tick update)
        try:
            return abs(float(kw["labelrotation"]) % 180) > 1
        except (TypeError, ValueError):
            pass
    labels = (ax.get_xticklabels() if axis == "x" else ax.get_yticklabels())
    return bool(labels) and abs(labels[0].get_rotation() % 180) > 1


def _crowded(boxes, axis: str) -> list:
    """Neighbouring tick labels that touch: pairs of boxes."""
    key = (lambda b: b.x0) if axis == "x" else (lambda b: b.y0)
    order = sorted(boxes, key=key)
    return [(a, b) for a, b in zip(order, order[1:]) if _hit(a, b, pad=-1.0)]


def _related(a, b) -> bool:
    """Axes that legitimately sit on top of each other (twin axes, projections, colour bars of their own)."""
    if a is None or b is None:
        return False
    if a is b:
        return True
    try:
        if b in a.get_shared_x_axes().get_siblings(a) and a.bbox.bounds == b.bbox.bounds:
            return True
    except Exception:  # noqa: BLE001
        pass
    return a.bbox.bounds == b.bbox.bounds  # twinx / twiny


def find_overlaps(fig, renderer) -> list[Overlap]:
    items = collect(fig, renderer)
    out: list[Overlap] = []
    fig_box = fig.bbox
    # 0. plot areas squeezed by their texts (matplotlib's layout gives up when texts need more room)
    for ax in fig.axes:
        if not ax.get_visible() or getattr(ax, "_colorbar", None) is not None:
            continue
        b = ax.bbox
        small = 0.35 * fig.dpi  # about 9 mm
        if b.width < small or b.height < small * 0.7:
            out.append(Overlap(f"the plot of {axes_name(ax)} is squeezed by its texts ({b.width / fig.dpi * 2.54:.1f} x "
                               f"{b.height / fig.dpi * 2.54:.1f} cm)", [b], "squeezed", (ax,)))
    # 0b. legends covering most of their plot
    for it in items:
        if it.what == "legend" and it.ax is not None and not getattr(it.ax, "_npyviewer_user_legend", False):
            area = max(it.ax.bbox.width * it.ax.bbox.height, 1.0)
            lb = it.boxes[0]
            if lb.width * lb.height > 0.45 * area:
                out.append(Overlap(f"the legend covers most of the plot of {axes_name(it.ax)}", [lb], "legend",
                                   (it.ax,)))
    # 1. tick labels crowding each other
    for it in items:
        if it.what.endswith("tick labels") and not _rotated(it.ax, it.what[0]):
            pairs = _crowded(it.boxes, it.what[0])
            if pairs:
                boxes = [b for p in pairs for b in p]
                out.append(Overlap(f"{it.what} of {axes_name(it.ax)} crowd each other", boxes, "crowded",
                                   (it.ax,), it.what[0]))
    # 2. texts of different subplots covering each other (candidates found with arrays:
    # with dozens of subplots there are thousands of pairs)
    unions = np.array([[min(x.x0 for x in it.boxes), min(x.y0 for x in it.boxes),
                        max(x.x1 for x in it.boxes), max(x.y1 for x in it.boxes)] for it in items]).reshape(-1, 4)
    related_cache: dict = {}

    def related(p, q):
        key = (id(p), id(q))
        if key not in related_cache:
            related_cache[key] = _related(p, q)
        return related_cache[key]

    def touching(A, B, pad):
        return ((A[:, None, 0] + pad < B[None, :, 2]) & (B[None, :, 0] + pad < A[:, None, 2])
                & (A[:, None, 1] + pad < B[None, :, 3]) & (B[None, :, 1] + pad < A[:, None, 3]))
    if len(items) > 1:
        cand = np.argwhere(np.triu(touching(unions, unions, 0.5), 1))
        for i, j in cand:
            a, b = items[i], items[j]
            if a.ax is not b.ax and related(a.ax, b.ax):
                continue
            hits = [(p, q) for p in a.boxes for q in b.boxes if _hit(p, q)]
            if hits:
                boxes = [x for h in hits for x in h]
                same = a.ax is b.ax
                text = (f"{a.what} / {b.what} of {axes_name(a.ax)}" if same else
                        f"{a.what} of {axes_name(a.ax)} / {b.what} of {axes_name(b.ax)}")
                out.append(Overlap(text, boxes, "same axes" if same else "overlap", (a.ax, b.ax),
                                   axis=(a.what + "|" + b.what)))
    # 3. texts running over another subplot's plot area
    plot_areas = [ax for ax in all_axes(fig) if ax.get_visible() and getattr(ax, "_colorbar", None) is None]
    if items and plot_areas:
        areas = np.array([ax.bbox.extents for ax in plot_areas])
        for i, k in np.argwhere(touching(unions, areas, 1.5)):
            it, ax = items[i], plot_areas[k]
            if it.ax is None or related(it.ax, ax):
                continue
            inner = ax.bbox
            hits = [b for b in it.boxes if _hit(b, inner, pad=1.5)]
            if hits:
                out.append(Overlap(f"{it.what} of {axes_name(it.ax)} runs into the plot of {axes_name(ax)}",
                                   hits + [inner], "plot area", (it.ax, ax)))
    # 4. cut off at the figure's edge
    for it in items:
        cut = [b for b in it.boxes if b.x0 < fig_box.x0 - 1 or b.y0 < fig_box.y0 - 1
               or b.x1 > fig_box.x1 + 1 or b.y1 > fig_box.y1 + 1]
        if cut:
            out.append(Overlap(f"{it.what} of {axes_name(it.ax)} is cut off at the edge", cut, "cut off", (it.ax,)))
    return out


# ------------------------------------------------------------------ fixes
def _shorter_format(axis) -> bool:
    """10^n factor for large / small numbers (instead of 145000, 145200, ...)."""
    fmt = axis.get_major_formatter()
    if not isinstance(fmt, ScalarFormatter):
        return False
    lo, hi = sorted(axis.get_view_interval())
    big = max(abs(lo), abs(hi))
    if not (big >= 1e4 or 0 < big < 1e-2):
        return False
    if getattr(fmt, "_npyviewer_short", False):
        return False
    fmt.set_scientific(True)
    fmt.set_powerlimits((-2, 3))
    fmt.set_useOffset(True)
    fmt._npyviewer_short = True
    return True


def _fewer_ticks(axis, boxes, ax) -> str:
    """Fewer ticks so the labels fit; rotate x labels if even 3 do not fit. Returns what was done."""
    if isinstance(axis.get_major_locator(), LogLocator):
        return ""
    is_x = axis is ax.xaxis
    length = ax.bbox.width if is_x else ax.bbox.height
    size = max((b.width if is_x else b.height) for b in boxes)
    room = size * (1.5 if is_x else 1.8)
    n = int(length // max(room, 1.0))
    if n >= 3:
        current = len(boxes)
        n = min(n, max(2, current - 1))
        axis.set_major_locator(MaxNLocator(nbins=max(n - 1, 2), steps=[1, 2, 2.5, 5, 10]))
        return f"fewer {'x' if is_x else 'y'} ticks"
    if is_x:
        axis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
        for lab in axis.get_ticklabels():
            lab.set_rotation(35)
            lab.set_ha("right")
        ax.tick_params(axis="x", labelrotation=35)
        return "rotated x tick labels"
    axis.set_major_locator(MaxNLocator(nbins=1 if n < 2 else 2))
    return "fewer y ticks"


def _scale_text(fig, factor: float) -> None:
    from matplotlib.text import Text
    for t in fig.findobj(Text):
        try:
            t.set_fontsize(max(5.0, t.get_fontsize() * factor))
        except Exception:  # noqa: BLE001
            pass
    for ax in all_axes(fig):
        for axis in (ax.xaxis, ax.yaxis):
            size = axis.get_ticklabels()[0].get_fontsize() if axis.get_ticklabels() else None
            if size:
                ax.tick_params(axis="x" if axis is ax.xaxis else "y", labelsize=max(5.0, size))


def _fix_ticks(fig, draw, renderer, overlaps, done):
    """Crowded tick labels: shorter numbers, fewer ticks."""
    for _ in range(3):  # tick labels: shorter numbers, fewer ticks
        crowded = [o for o in overlaps if o.kind == "crowded"]
        if not crowded:
            break
        changed = False
        for o in crowded:
            ax = o.axes[0]
            if ax is None or getattr(ax, f"_npyviewer_user_{o.axis}ticks", False):
                continue
            axis = ax.xaxis if o.axis == "x" else ax.yaxis
            if _shorter_format(axis):
                done.append(f"shorter numbers on {o.axis} of {axes_name(ax)}")
                changed = True
                continue
            boxes = _visible_text_boxes(_tick_labels(axis, renderer), renderer)
            what = _fewer_ticks(axis, boxes, ax) if boxes else ""
            if what:
                done.append(f"{what} of {axes_name(ax)}")
                changed = True
        if not changed:
            break
        renderer = draw(renderer)
        overlaps = find_overlaps(fig, renderer)
    return renderer, overlaps


ROOM_KINDS = ("overlap", "plot area", "squeezed", "same axes", "cut off", "crowded")


def fix(fig, draw, grow=None) -> tuple[list[str], list[Overlap], object]:
    """Fix overlaps of a figure. draw(previous renderer or None) draws it and returns the
    renderer. grow(): make the figure larger (False when it may not grow any more) - then
    a figure that is too small for its texts grows instead of getting smaller text.
    Returns (what was done, the overlaps that are left, the last renderer)."""
    done: list[str] = []
    renderer = draw(None)
    overlaps = find_overlaps(fig, renderer)
    renderer, overlaps = _fix_ticks(fig, draw, renderer, overlaps, done)
    # a 10^n factor colliding with the label or ticks of its own axes: into the label instead
    moved = False
    for o in overlaps:
        if o.kind != "same axes" or "factor" not in o.axis:
            continue
        ax = o.axes[0]
        for name, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
            if f"{name} factor" in o.axis and axis.offsetText.get_visible():
                factor = axis.offsetText.get_text().strip()
                if factor:
                    label = axis.label.get_text()
                    axis.label.set_text(f"{label} [\u00d7{factor}]" if factor[0] not in "+-" else f"{label} [{factor}]")
                    axis.offsetText.set_visible(False)
                    done.append(f"{name} factor of {axes_name(ax)} moved into its label")
                    moved = True
    if moved:
        renderer = draw(renderer)
        overlaps = find_overlaps(fig, renderer)
    for _ in range(2):  # legends covering their plot: smaller, then left out
        big = [o for o in overlaps if o.kind == "legend"]
        if not big:
            break
        for o in big:
            leg = o.axes[0].get_legend()
            if leg is None:
                continue
            size = leg.get_texts()[0].get_fontsize() if leg.get_texts() else 10
            if not getattr(leg, "_npyviewer_shrunk", False):
                for t in leg.get_texts():
                    t.set_fontsize(size * 0.75)
                leg._npyviewer_shrunk = True
                done.append(f"smaller legend in {axes_name(o.axes[0])}")
            else:
                leg.remove()
                done.append(f"legend of {axes_name(o.axes[0])} left out (too big for the plot)")
        renderer = draw(renderer)
        overlaps = find_overlaps(fig, renderer)
    if grow is not None:  # Size "Auto": more room instead of smaller text (until they fit)
        start = fig.get_size_inches().copy()
        for _ in range(60):
            if not any(o.kind in ROOM_KINDS for o in overlaps):
                break
            if not grow():
                break
            renderer = draw(renderer)
            overlaps = find_overlaps(fig, renderer)
        size = fig.get_size_inches()
        if size[0] > start[0] + 1e-6 or size[1] > start[1] + 1e-6:
            done.append(f"figure grown to {size[0] * 2.54:.0f} x {size[1] * 2.54:.0f} cm")
    for _ in range(2):  # texts of different subplots / squeezed plots: a little smaller
        if not any(o.kind in ("overlap", "plot area", "squeezed", "same axes") for o in overlaps):
            break
        _scale_text(fig, 0.85)
        done.append("text 15 % smaller")
        renderer = draw(renderer)
        overlaps = find_overlaps(fig, renderer)
    # (smaller plots now - e.g. the layout gave room to other texts: tick labels again)
    renderer, overlaps = _fix_ticks(fig, draw, renderer, overlaps, done)
    return summarize(done), overlaps, renderer


def summarize(done: list[str]) -> list[str]:
    """'fewer y ticks of A', 'fewer y ticks of B', ... -> 'fewer y ticks of A, B' (or 'of 16 subplots')."""
    groups: dict[str, list[str]] = {}
    plain: list[str] = []
    for d in dict.fromkeys(done):
        head, sep, tail = d.partition(" of ")
        if sep and " moved into its label" not in d and "left out" not in d:
            groups.setdefault(head, []).append(tail)
        else:
            plain.append(d)
    out = []
    for head, tails in groups.items():
        out.append(f"{head} of " + (", ".join(tails) if len(tails) <= 3 else f"{len(tails)} subplots"))
    return out + plain
