"""Building and drawing a figure - shared by the window's own drawing (widgets/figure_view.py)
and the figure process (figserver.py): render, avoid overlapping texts, keep the layout,
draw, and save with the images of heatmaps / very many lines at the file's resolution."""

import time

from . import textfit
from .drawing import layers_of
from .render import AUTO_PAGE, RenderCancelled, render


# ---------------------------------------------------------------- the layout, once
def freeze_layout(fig) -> None:
    """Keep the subplots where matplotlib's constrained layout put them; later redraws
    (zoom, pan, new images) then skip the layout - with many subplots it is often the
    slowest part of drawing. unfreeze_layout() before the figure's size changes."""
    from matplotlib.layout_engine import ConstrainedLayoutEngine
    engine = fig.get_layout_engine()
    if isinstance(engine, ConstrainedLayoutEngine):
        params = engine.get()
        fig._npyviewer_layout = {k: params[k] for k in ("w_pad", "h_pad", "wspace", "hspace") if k in params}
        fig._npyviewer_layout_inches = tuple(round(float(v), 4) for v in fig.get_size_inches())
        fig._npyviewer_layout_view = view_of(fig)
        fig.set_layout_engine("none")


def unfreeze_layout(fig) -> None:
    params = getattr(fig, "_npyviewer_layout", None)
    if params is not None:
        fig._npyviewer_layout = None
        fig.set_layout_engine("constrained", **params)


def layout_is_stale(fig) -> bool:
    """The figure's size (in inches) changed since the layout was kept."""
    if getattr(fig, "_npyviewer_layout", None) is None:
        return False
    return tuple(round(float(v), 4) for v in fig.get_size_inches()) != fig._npyviewer_layout_inches


def view_changed_since_layout(fig) -> bool:
    return getattr(fig, "_npyviewer_layout", None) is not None and view_of(fig) != fig._npyviewer_layout_view


def view_of(fig):
    return tuple((tuple(round(v, 12) for v in ax.get_xlim()), tuple(round(v, 12) for v in ax.get_ylim()))
                 for ax in fig.axes)


def hide_data(fig) -> list:
    """Make the data artists invisible (for drawing only to measure the texts); returns them."""
    hidden = []
    for ax in textfit.all_axes(fig):
        for a in (*ax.images, *ax.collections, *ax.lines):
            if a.get_visible():
                a.set_visible(False)
                hidden.append(a)
    return hidden


def build(fig, variables, results, opts, cancelled=None, layers: bool = True, timing: dict | None = None) -> dict:
    """Render the figure, fix overlapping texts, keep the layout and draw it with the data.
    Returns {"renderer", "overlaps", "fixes", "grown" (Size Auto: the new size in inches),
    "cancelled" / "error"}. timing["draw"]: seconds of the last full draw."""
    from matplotlib.backends.backend_agg import RendererAgg
    box: dict = {}
    timing = timing if timing is not None else {}
    unfreeze_layout(fig)
    auto = opts.page == AUTO_PAGE
    start_inches = tuple(fig.get_size_inches())
    screen_dpi = fig.dpi
    try:
        render(fig, variables, results, opts, cancelled=cancelled, layers=layers)
        if auto:  # Size "Auto": start from the size the subplots naturally want, then grow until the texts fit
            start_inches = natural_size(fig)
            fig.set_size_inches(*start_inches, forward=False)
            fig.set_dpi(72.0)  # (only measuring: small pictures however large the figure gets)

        def draw(_previous, light=True):
            """light: without the data (images, lines, meshes) - only the texts' places
            matter for finding overlaps, and drawing the data is the slow part."""
            hidden = hide_data(fig) if light else []
            try:
                r = RendererAgg(int(round(fig.bbox.width)), int(round(fig.bbox.height)), fig.dpi)
                t = time.perf_counter()
                fig.draw(r)
                if not light:
                    timing["draw"] = time.perf_counter() - t
            finally:
                for a in hidden:
                    a.set_visible(True)
            return r

        def grow():
            wi, hi = fig.get_size_inches()
            if max(wi, hi) > MAX_AUTO_INCHES:
                return False
            fig.set_size_inches(wi * 1.15, hi * 1.15, forward=False)
            return True
        if opts.avoid_overlaps and results:
            box["fixes"], box["overlaps"], renderer = textfit.fix(fig, draw, grow=grow if auto else None)
        else:
            renderer = draw(None)
            box["overlaps"], box["fixes"] = textfit.find_overlaps(fig, renderer), []
        if auto:  # the size it wants: the window shows it at that size (scrolling) and has it drawn
            box["grown"] = tuple(float(v) for v in fig.get_size_inches())
            fig.set_dpi(screen_dpi)
        # the layout is done: keep it (redraws after zooming / panning skip matplotlib's
        # layout, often the slowest part with many subplots) and draw with the data
        freeze_layout(fig)
        if "grown" not in box:
            renderer = draw(None, light=False)
            try:  # (where the texts really are now, for the overlap count and outlines)
                box["overlaps"] = textfit.find_overlaps(fig, renderer)
            except Exception:  # noqa: BLE001
                pass
        box["renderer"] = renderer
    except RenderCancelled:
        box["cancelled"] = True
    except Exception as e:  # noqa: BLE001 - shown instead of the figure
        box["error"] = e
    if fig.dpi != screen_dpi:
        fig.set_dpi(screen_dpi)
    return box


MAX_AUTO_INCHES = 400.0  # Size "Auto" grows at most to this (10 m: only a guard against endless growth)
CELL_INCHES = (3.4, 2.8)  # Size "Auto": the room a subplot naturally gets (plus what its texts need)


def natural_size(fig) -> tuple:
    """Size "Auto": inches for the figure's subplots at a comfortable size each - columns and
    rows counted from where the subplots are (before the layout), at least matplotlib's
    usual 6.4 x 4.8 for one plot."""
    xs, ys = set(), set()
    for ax in fig.axes:
        if getattr(ax, "_colorbar", None) is not None or ax.get_subplotspec() is None:
            continue
        if getattr(ax, "_npyviewer_proj", None) is None and any(
                getattr(other, "_npyviewer_proj", None) and ax in other._npyviewer_proj for other in fig.axes):
            continue  # (the projections of a heatmap belong to its plot)
        try:  # (in figure fractions of the whole figure - also for subplots in a block's subfigure)
            pos = ax.get_window_extent().transformed(fig.transFigure.inverted())
        except Exception:  # noqa: BLE001
            continue
        if pos.width < 0.02 and pos.height < 0.02:
            continue
        xs.add(round(pos.x0, 3))
        ys.add(round(pos.y0, 3))
    nc, nr = max(len(xs), 1), max(len(ys), 1)
    return (max(6.4, nc * CELL_INCHES[0]), max(4.8, nr * CELL_INCHES[1]))


def save_with_layers(fig, save, dpi=None):
    """Save (save() writes the file, e.g. lambda: canvas.print_figure(path, dpi=...)) with the
    images of heatmaps / very many lines drawn again by the helper processes at the file's
    resolution, not the screen's."""
    layers = layers_of(fig)
    if not layers:
        return save()
    import matplotlib as mpl
    dpi = dpi or mpl.rcParams["savefig.dpi"]
    if not isinstance(dpi, (int, float)):
        dpi = getattr(fig, "_original_dpi", fig.dpi)
    k = max(float(dpi) / fig.dpi, 0.1)
    kept = []
    try:
        for layer in layers:
            kept.append((layer, layer.image.get_array(), layer.image.get_extent(), layer.target))
            w, h, ldpi, xlim, ylim = layer.wanted()
            layer.start((max(1, int(round(w * k))), max(1, int(round(h * k))), ldpi * k, xlim, ylim))
        end = time.perf_counter() + 300
        while time.perf_counter() < end and any(
                layer.request is not None and not layer.request.done() for layer in layers):
            time.sleep(0.02)
        for layer in layers:
            layer.poll()
        return save()
    finally:
        for layer, data, extent, target in kept:
            if getattr(layer, "image", None) is None or layer.image.axes is None:
                continue  # (drawn directly instead)
            layer.cancel()
            if data is not None:
                layer.image.set_data(data)
                layer.image._extent = tuple(extent)
            layer.target = target
