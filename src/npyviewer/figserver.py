"""The figure process: the Figure tab's figures are built and drawn here, in a process of
their own, so that matplotlib never holds up the window - however long a figure takes.

The window (widgets/remote_canvas.py) sends what to draw (variables and results: the large
arrays travel as references to shared memory, procpool's pickler), its size, and the mouse
and keyboard events of the canvas; this process answers with the picture (raw RGBA pixels,
not pickled), the coordinates text, the zoom rectangle, the cursor and the overlap check.
matplotlib's own zoom / pan / home / back / forward work here as usual (NavigationToolbar2
without a GUI), the window only forwards the clicks.

One process can hold several figures (fid): the layout repeated per group can be drawn as
separate figures, spread over several of these processes.

Messages window -> here: (kind, fid, ...) pickled with procpool.dumps; here -> window:
plain pickled tuples, a frame is followed by its pixels as a second message.
"""

import pickle
import queue
import threading
import time
import traceback

# ------------------------------------------------------------ the process
_MOTION = ("motion",)


def serve(conn, helpers: int = 0) -> None:
    """Entry point of the process (multiprocessing, spawn). helpers: how many helper processes
    draw images of heatmaps / very many lines (Settings -> Figure processes); they start only
    when a figure needs them and end after a while without work."""
    from .procpool import watch_parent
    watch_parent()
    import os

    import matplotlib
    matplotlib.use("Agg")
    try:
        from . import rasterize
        rasterize.set_workers(helpers)
        server = Server(conn)
        server.run()
    finally:
        try:
            from . import rasterize
            rasterize.shutdown()  # (its helper processes)
        except Exception:  # noqa: BLE001
            pass
        os._exit(0)  # (now: the reader thread may still be waiting on the line)


class Server:
    def __init__(self, conn):
        self.conn = conn
        self.queue: queue.Queue = queue.Queue()
        self.figs: dict = {}
        self.latest_gen: dict = {}  # fid -> newest render generation (older ones: cancelled)
        self.send_lock = threading.Lock()
        threading.Thread(target=self._read, daemon=True, name="figserver-read").start()

    def _read(self) -> None:
        from .procpool import loads
        while True:
            try:
                data = self.conn.recv_bytes()
            except (EOFError, OSError):
                self.queue.put(("quit", None))
                return
            try:
                msg = loads(data, {})
                if len(msg) < 2:
                    msg = (msg[0], None)
                kind, fid = msg[0], msg[1]
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                continue
            if kind == "render":
                self.latest_gen[fid] = msg[2]  # (an older render still running: cancelled)
            elif kind == "cancel":
                self.latest_gen[fid] = -1
            self.queue.put(msg)

    def send(self, msg, raw=None) -> None:
        with self.send_lock:
            try:
                self.conn.send_bytes(pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL))
                if raw is not None:
                    self.conn.send_bytes(raw)
            except (EOFError, OSError):
                pass

    def fig(self, fid):
        st = self.figs.get(fid)
        if st is None:
            st = self.figs[fid] = FigState(self, fid)
        return st

    def run(self) -> None:
        while True:
            busy = any(st.wants_tick() for st in self.figs.values())
            try:
                msg = self.queue.get(timeout=0.03 if busy else 0.5)
            except queue.Empty:
                msg = None
            if msg is not None:
                if msg[0] == "quit":
                    return
                if msg[0] in ("mouse", "scroll") and msg[2] == "motion":
                    msg = self._latest_motion(msg)  # (only the newest position counts)
                try:
                    self.handle(msg)
                except Exception:  # noqa: BLE001 - a bug must not end the process
                    traceback.print_exc()
                    self.send(("error", msg[1], traceback.format_exc(limit=3)))
                if not self.queue.empty():
                    continue  # draw once everything waiting is handled
            for st in list(self.figs.values()):
                try:
                    st.tick()
                except Exception:  # noqa: BLE001
                    traceback.print_exc()

    def _latest_motion(self, msg):
        with self.queue.mutex:
            q = self.queue.queue
            while q and q[0][0] == msg[0] and q[0][1] == msg[1] and q[0][2] == "motion":
                msg = q.popleft()
        return msg

    def handle(self, msg) -> None:
        kind, fid = msg[0], msg[1]
        if kind == "close":
            st = self.figs.pop(fid, None)
            if st is not None:
                st.close()
            return
        if kind == "cancel":
            return  # (seen by the reader: the render in progress stops)
        if kind == "helpers":  # (the setting changed)
            from . import rasterize
            rasterize.set_workers(msg[2])
            return
        st = self.fig(fid)
        getattr(st, "on_" + kind)(*msg[2:])


class FigState:
    """One figure: matplotlib Figure + Agg canvas + toolbar (zoom, pan, history)."""

    def __init__(self, server: Server, fid):
        from matplotlib.backend_bases import key_press_handler
        from matplotlib.figure import Figure
        self.server, self.fid = server, fid
        self.fig = Figure(layout="constrained")
        self.canvas = _Canvas(self.fig, self)
        self.toolbar = _Toolbar(self.canvas, self)
        self.canvas.mpl_connect("key_press_event", lambda e: key_press_handler(e, self.canvas, self.toolbar))
        self.dirty = False
        self.interactive = False   # drawn after zoom / pan: check the texts once things are quiet
        self.gen = 0
        self.layer_check = None    # when to look for images of very many lines to draw
        self.layers_shown = False
        self.last_size = None

    def send(self, msg, raw=None):
        self.server.send(msg, raw)

    # ---- what the window sends
    def on_render(self, gen, variables, results, opts, size, layers=True):
        from .figurework import build
        from .render import PlotOptions
        self.gen = gen
        self._cancel_layers()
        self._set_size(size)
        self.dirty = False  # (a resize before this: drawn with the new figure, not the old one)
        opts = PlotOptions(**opts)
        timing = {}
        t0 = time.perf_counter()
        box = build(self.fig, variables, results, opts,
                    cancelled=lambda: self.server.latest_gen.get(self.fid) != gen, layers=layers, timing=timing)
        if self.server.latest_gen.get(self.fid, gen) > gen and "cancelled" in box:
            return  # a newer one is waiting: nothing to show
        if "error" in box or "cancelled" in box:
            self.fig.clear()
            text = ("Drawing cancelled - change an option or the plot setup to draw again."
                    if "cancelled" in box else f"Drawing failed: {box['error']}")
            self.fig.text(0.5, 0.5, text, ha="center", va="center", color="0.4", wrap=True)
            box["overlaps"], box["fixes"] = [], []
            self.dirty = True
        status = {"gen": gen, "fixes": box.get("fixes", []), "overlaps": _overlaps(box.get("overlaps", [])),
                  "dpi": self.fig.dpi, "seconds": time.perf_counter() - t0, "draw": timing.get("draw", 0.0),
                  "error": str(box.get("error", "")) or None, "cancelled": "cancelled" in box}
        if "grown" in box:  # Size "Auto": the window shows it at the new size (and asks again)
            status["grown"] = box["grown"]
            self.dirty = False  # (drawn when the window has made room for it)
            self.send(("status", self.fid, status))
            return
        self.send(("status", self.fid, status))
        if "renderer" in box:
            self._send_frame(box["renderer"])
            self._after_draw()
        self.toolbar.update()  # (a new figure: a new history for home / back / forward)

    def on_resize(self, size, force=False):
        if self._set_size(size) or force:
            self.dirty = True

    def on_mouse(self, kind, x, y, button, dblclick, modifiers, buttons=()):
        from matplotlib.backend_bases import MouseButton, MouseEvent
        name = {"press": "button_press_event", "release": "button_release_event",
                "motion": "motion_notify_event"}[kind]
        btn = MouseButton(button) if button else None
        extra = {"buttons": {MouseButton(b) for b in buttons}} if kind == "motion" else {}
        MouseEvent(name, self.canvas, x, y, btn, dblclick=dblclick, modifiers=modifiers, **extra)._process()
        if kind == "release":
            self.interactive = True

    def on_scroll(self, kind, x, y, step, modifiers):
        from matplotlib.backend_bases import MouseEvent
        MouseEvent("scroll_event", self.canvas, x, y, step=step, modifiers=modifiers)._process()
        self.interactive = True

    def on_key(self, kind, key, x, y):
        from matplotlib.backend_bases import KeyEvent
        KeyEvent("key_press_event" if kind == "press" else "key_release_event", self.canvas, key, x, y)._process()
        self.interactive = True

    def on_leave(self):
        from matplotlib.backend_bases import LocationEvent
        LocationEvent("figure_leave_event", self.canvas, 0, 0)._process()

    def on_tool(self, name, arg=None):
        """home / back / forward / pan / zoom (toggle), mode (set: "pan", "zoom" or "")."""
        tb = self.toolbar
        if name == "mode":
            current = tb.mode.name.lower() if tb.mode.name != "NONE" else ""
            current = "pan" if "pan" in current else "zoom" if "zoom" in current else ""
            if current != (arg or ""):
                if current:
                    getattr(tb, current)()  # off
                if arg:
                    getattr(tb, arg)()
        else:
            getattr(tb, name)()
        self.send(("mode", self.fid, _mode(tb)))
        self.interactive = True

    def on_save(self, path, dpi, token):
        from .figurework import save_with_layers
        try:
            save_with_layers(self.fig, lambda: self.canvas.print_figure(path, dpi=dpi), dpi)
            self.send(("saved", self.fid, token, path, None))
        except Exception as e:  # noqa: BLE001
            self.send(("saved", self.fid, token, path, f"{type(e).__name__}: {e}"))

    def on_image(self, dpi, token):
        """The figure as PNG bytes (e.g. to put several figures into one saved image)."""
        import io

        from .figurework import save_with_layers
        buf = io.BytesIO()
        try:
            save_with_layers(self.fig, lambda: self.canvas.print_figure(buf, dpi=dpi, format="png"), dpi)
            self.send(("image", self.fid, token, None), buf.getvalue())
        except Exception as e:  # noqa: BLE001
            self.send(("image", self.fid, token, f"{type(e).__name__}: {e}"), b"")

    def on_cancel_layers(self):
        self._cancel_layers()

    def close(self):
        self._cancel_layers()
        self.fig.clear()

    # ---- drawing
    def _set_size(self, size) -> bool:
        """size: (width in, height in, dpi). True if it changed."""
        wi, hi, dpi = size
        key = (round(wi, 4), round(hi, 4), round(dpi, 3))
        if key == self.last_size:
            return False
        self.last_size = key
        self.fig.set_dpi(dpi)
        self.fig.set_size_inches(wi, hi, forward=False)
        return True

    def draw(self) -> None:
        from .figurework import freeze_layout, layout_is_stale, unfreeze_layout
        self.dirty = False
        if layout_is_stale(self.fig):
            unfreeze_layout(self.fig)
        self.canvas.draw_now()
        freeze_layout(self.fig)
        self._send_frame(self.canvas.get_renderer())
        self._after_draw()

    def _send_frame(self, renderer) -> None:
        w, h = int(renderer.width), int(renderer.height)
        self.send(("frame", self.fid, self.gen, w, h, self.fig.dpi), memoryview(renderer.buffer_rgba()).cast("B"))

    def _after_draw(self) -> None:
        self.layer_check = time.perf_counter() + 0.12

    def wants_tick(self) -> bool:
        return self.dirty or self.layer_check is not None or self.layers_shown or self.interactive

    def tick(self) -> None:
        from .drawing import layers_of
        now = time.perf_counter()
        if self.dirty:
            self.draw()
            return
        layers = layers_of(self.fig)
        if self.layer_check is not None and now >= self.layer_check:
            self.layer_check = None
            for layer in layers:
                wanted = layer.wanted()
                if wanted not in (layer.target, layer.pending_target):
                    try:
                        layer.start(wanted)
                    except Exception:  # noqa: BLE001 - helper processes unavailable: draw directly
                        layer.failed = True
                        layer._draw_directly()
                        self.dirty = True
        changed = False
        pending = False
        for layer in layers:
            changed |= layer.poll()
            pending |= layer.request is not None
        if pending != self.layers_shown:
            self.layers_shown = pending
            kinds = sorted({getattr(layer, "what", "lines") for layer in layers if layer.request is not None})
            from . import rasterize
            self.send(("layers", self.fid, " and ".join(kinds) if pending else None, rasterize.workers()))
        if changed:
            self.dirty = True
            return
        if self.interactive and not self.dirty and self.layer_check is None:
            self.interactive = False
            self._check_texts()

    def _check_texts(self) -> None:
        """After zooming / panning: are the texts still clear? (If new ones collide: lay out once more.)"""
        from . import textfit
        from .figurework import unfreeze_layout, view_changed_since_layout, view_of
        try:
            overlaps = textfit.find_overlaps(self.fig, self.canvas.get_renderer())
        except Exception:  # noqa: BLE001
            return
        known = getattr(self, "_known", set())
        new = [o for o in overlaps if o.text not in known and o.kind != "squeezed"]
        view = view_of(self.fig)
        if new and view_changed_since_layout(self.fig) and view != getattr(self, "_relaid_view", None):
            self._relaid_view = view
            unfreeze_layout(self.fig)
            self.dirty = True
            self.interactive = True
            return
        self._known = {o.text for o in overlaps}
        self.send(("overlaps", self.fid, _overlaps(overlaps), self.fig.dpi))

    def _cancel_layers(self) -> None:
        from .drawing import layers_of
        for layer in layers_of(self.fig):
            layer.cancel()
        self.layer_check = None
        if self.layers_shown:
            self.layers_shown = False
            self.send(("layers", self.fid, None, 0))


def _overlaps(overlaps) -> list:
    return [(o.text, o.kind, [tuple(float(v) for v in b.bounds) for b in o.boxes]) for o in overlaps]


def _mode(toolbar) -> str:
    name = toolbar.mode.name.lower()
    return "pan" if "pan" in name else "zoom" if "zoom" in name else ""


def _canvas_class():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    return FigureCanvasAgg


class _Canvas(_canvas_class()):
    """Agg canvas: draw requests only mark the figure (drawn when the messages are handled)."""

    def __init__(self, figure, state):
        super().__init__(figure)
        self.state = state

    def draw_idle(self, *args, **kwargs):
        self.state.dirty = True

    def draw_now(self):
        super().draw()

    def draw(self):  # matplotlib's tools call draw() directly sometimes: later, once
        self.state.dirty = True

    def set_cursor(self, cursor):
        self.state.send(("cursor", self.state.fid, getattr(cursor, "name", str(cursor))))


def _toolbar_class():
    from matplotlib.backend_bases import NavigationToolbar2
    return NavigationToolbar2


class _Toolbar(_toolbar_class()):
    def __init__(self, canvas, state):
        self.state = state
        self._last_message = None
        super().__init__(canvas)

    def set_message(self, s):
        if s != self._last_message:
            self._last_message = s
            self.state.send(("message", self.state.fid, s))

    def draw_rubberband(self, event, x0, y0, x1, y1):
        self.state.send(("rubberband", self.state.fid, (float(x0), float(y0), float(x1), float(y1))))

    def remove_rubberband(self):
        self.state.send(("rubberband", self.state.fid, None))

    def set_history_buttons(self):
        pass

    def save_figure(self, *args):
        pass
