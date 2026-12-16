"""The window's side of the figure process (figserver.py): a canvas widget that shows the
picture the process sends and forwards mouse / keyboard events to it, and a toolbar
(home, back, forward, pan, zoom, save) that does the same with matplotlib's tools there.

FigureProcess: one process (started on first use), its reader thread turns messages into
Qt signals. RemoteCanvas: one figure (fid) in one process; MultiCanvas: several figures
(a layout repeated per group, drawn as separate figures) side by side, in several processes.
"""

import itertools
import pickle
import queue
import sys
import threading

from PySide6.QtCore import QObject, QPoint, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

_FIDS = itertools.count(1)


class FigureProcess(QObject):
    """A figure process and the line to it. Starting the process and sending to it (pickling
    the variables and results) happen in a thread of its own: the window never waits for
    either - messages sent meanwhile wait in order."""

    message = Signal(object)  # (kind, fid, ...) - frames carry a QImage instead of raw bytes

    def __init__(self):
        super().__init__()
        self.outbox: queue.Queue = queue.Queue()
        self.alive = True
        self.process = None
        self.conn = None
        self._started = threading.Event()
        self._sender = threading.Thread(target=self._start_and_send, daemon=True, name="npyviewer-figure-send")
        self._sender.start()

    def _start_and_send(self) -> None:
        import multiprocessing as mp

        from .. import figserver
        from ..procpool import dumps
        try:
            ctx = mp.get_context("spawn")
            self.conn, child = ctx.Pipe(duplex=True)
            # (not a daemon: it starts helper processes of its own for images of very many lines;
            # it ends when the window does - procpool.watch_parent - or is ended by close())
            self.process = ctx.Process(target=figserver.serve, args=(child, helper_processes()), daemon=False,
                                       name="npyviewer-figure")
            self.process.start()
            child.close()
        except Exception:  # noqa: BLE001
            self.alive = False
            self._started.set()
            self.message.emit(("died", None))
            return
        self._started.set()
        threading.Thread(target=self._read, daemon=True, name="npyviewer-figure-read").start()
        while True:
            msg = self.outbox.get()
            if msg is None:
                return
            try:
                data = msg if isinstance(msg, bytes) else dumps(msg)
            except Exception:  # noqa: BLE001 - e.g. something that cannot be pickled
                continue
            try:
                self.conn.send_bytes(data)
            except (EOFError, OSError):
                self.alive = False
                return

    def send(self, msg) -> bool:
        if not self.alive:
            return False
        self.outbox.put(msg)
        return True

    def _read(self) -> None:
        while True:
            try:
                msg = pickle.loads(self.conn.recv_bytes())
                if msg[0] in ("frame", "image"):
                    raw = self.conn.recv_bytes()
                    if msg[0] == "frame":
                        _, fid, gen, w, h, dpi = msg
                        img = QImage(raw, w, h, 4 * w, QImage.Format_RGBA8888).copy()
                        msg = ("frame", fid, gen, img, dpi)
                    else:
                        msg = msg + (raw,)
            except (EOFError, OSError):
                if self.alive:
                    self.alive = False
                    self.message.emit(("died", None))
                return
            except Exception:  # noqa: BLE001
                continue
            self.message.emit(msg)

    def close(self) -> None:
        from ..procpool import stop_workers
        self.alive = False
        self._started.wait(10)
        if self.process is None:
            self.outbox.put(None)
            return
        self.outbox.put(pickle.dumps(("quit", None)))
        self.outbox.put(None)
        self._sender.join(2.0)
        stop_workers([self.process], [self.conn], wait=1.0)


class ProcessPool:
    """The figure processes (one for a single figure, more for separate figures per group)."""

    def __init__(self):
        self.procs: list[FigureProcess] = []
        self.listeners: dict = {}  # fid -> callable(msg)

    def get(self, k: int = 0) -> FigureProcess:
        while len(self.procs) <= k:
            p = FigureProcess()
            p.message.connect(self._dispatch)
            self.procs.append(p)
        if not self.procs[k].alive:  # (ended - e.g. killed): a new one
            p = FigureProcess()
            p.message.connect(self._dispatch)
            self.procs[k] = p
        return self.procs[k]

    def _dispatch(self, msg) -> None:
        if msg[0] == "died":
            for fn in list(self.listeners.values()):
                fn(msg)
            return
        fn = self.listeners.get(msg[1])
        if fn is not None:
            fn(msg)

    def has(self, k: int) -> bool:
        return k < len(self.procs) and self.procs[k].alive

    def trim(self, n: int) -> None:
        """End the figure processes beyond the first n (each holds matplotlib: a few hundred MB;
        they start again when needed)."""
        while len(self.procs) > max(1, n):
            self.procs.pop().close()

    def set_helpers(self, n: int) -> None:
        for p in self.procs:
            p.send(("helpers", None, n))

    def close(self) -> None:
        for p in self.procs:
            p.close()
        self.procs.clear()


POOL = ProcessPool()


def max_processes() -> int:
    """How many figure processes draw separate figures (Settings -> Figure processes)."""
    try:
        from ..settings import Settings
        return Settings.load().figure_workers()
    except Exception:  # noqa: BLE001
        return 4


def helper_processes() -> int:
    """How many helper processes a figure process starts for images of heatmaps / very many
    lines (the same setting; only when a figure needs them)."""
    return max_processes()


# --------------------------------------------------------------- keys
def mpl_key(event):
    """matplotlib's name of a Qt key event (like FigureCanvasQT does)."""
    from matplotlib.backends.backend_qt import SPECIAL_KEYS, FigureCanvasQT
    event_key = event.key()
    mods = FigureCanvasQT._mpl_modifiers(exclude=event_key)
    try:
        key = SPECIAL_KEYS[event_key]
    except KeyError:
        if event_key > sys.maxunicode:
            return None
        key = chr(event_key)
        if "shift" in mods:
            mods.remove("shift")
        else:
            key = key.lower()
    return "+".join(mods + [key])


def mpl_modifiers():
    from matplotlib.backends.backend_qt import FigureCanvasQT
    return FigureCanvasQT._mpl_modifiers()


BUTTONS = {Qt.LeftButton: 1, Qt.MiddleButton: 2, Qt.RightButton: 3, Qt.BackButton: 8, Qt.ForwardButton: 9}
CURSORS = {"POINTER": Qt.ArrowCursor, "HAND": Qt.PointingHandCursor, "SELECT_REGION": Qt.CrossCursor,
           "MOVE": Qt.SizeAllCursor, "WAIT": Qt.WaitCursor, "RESIZE_HORIZONTAL": Qt.SizeHorCursor,
           "RESIZE_VERTICAL": Qt.SizeVerCursor}


# --------------------------------------------------------------- one figure
class RemoteCanvas(QWidget):
    """Shows one figure drawn by a figure process; mouse and keys go there.

    `figure` is a small local Figure that only carries the size (inches, dpi) the page
    holder chose (figure_view._PageHolder) - nothing is drawn into it here."""

    def __init__(self, figure, proc_index: int = 0, parent=None):
        super().__init__(parent)
        self.figure = figure
        self.proc_index = proc_index
        self.fid = next(_FIDS)
        self.busy = False  # (the page holder asks: never busy here, the process draws)
        self.image: QImage | None = None
        self.image_dpi = None
        self.gen_shown = 0
        self.rubberband = None
        self.outlines: list = []
        self.outlines_dpi = None
        self.listener = None  # (msg) -> None: the figure view
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        self._size_sent = None
        self._size_timer = QTimer(self, singleShot=True, interval=0, timeout=self.send_size)
        POOL.listeners[self.fid] = self._on_message

    @property
    def proc(self) -> FigureProcess:
        return POOL.get(self.proc_index)

    @property
    def device_pixel_ratio(self) -> float:
        return self.devicePixelRatioF() or 1.0

    def get_width_height(self, physical=False):
        r = self.device_pixel_ratio if physical else 1.0
        return int(round(self.width() * r)), int(round(self.height() * r))

    def size_now(self):
        wi, hi = self.figure.get_size_inches()
        return (float(wi), float(hi), float(self.figure.dpi))

    def send(self, *msg) -> bool:
        if msg[0] != "render" and not POOL.has(self.proc_index):
            return False  # (nothing drawn there yet: a resize, a mouse move must not start the process)
        return self.proc.send((msg[0], self.fid, *msg[1:]))

    def send_size(self, force: bool = False) -> None:
        size = self.size_now()
        if size != self._size_sent or force:
            self._size_sent = size
            self.send("resize", size, force)

    def setGeometry(self, *args):
        super().setGeometry(*args)
        self._size_timer.start()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._size_timer.start()

    def close_figure(self) -> None:
        POOL.listeners.pop(self.fid, None)
        if POOL.procs and self.proc_index < len(POOL.procs) and POOL.procs[self.proc_index].alive:
            self.send("close")

    # ---- messages from the process
    def _on_message(self, msg) -> None:
        kind = msg[0]
        if kind == "frame":
            _, _fid, gen, img, dpi = msg
            self.image, self.image_dpi, self.gen_shown = img, dpi, gen
            self.update()
        elif kind == "rubberband":
            self.rubberband = msg[2]
            self.update()
        elif kind == "cursor":
            self.setCursor(CURSORS.get(msg[2], Qt.ArrowCursor))
        if self.listener is not None:
            self.listener(self, msg)

    # ---- painting
    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), Qt.white)
        img = self.image
        if img is not None:
            w, h = self.get_width_height(physical=True)
            if (img.width(), img.height()) == (w, h):
                img.setDevicePixelRatio(self.device_pixel_ratio)
                p.drawImage(QPoint(0, 0), img)
            else:  # drawn for another size (zooming the view, resizing): stretched until the new one comes
                p.setRenderHint(QPainter.SmoothPixmapTransform)
                p.drawImage(QRectF(self.rect()), img, QRectF(0, 0, img.width(), img.height()))
        ratio = self.device_pixel_ratio
        height = self.height() * ratio
        if self.outlines and img is not None:
            k = (self.figure.dpi / self.outlines_dpi) if self.outlines_dpi else 1.0
            p.setPen(QPen(QColor(220, 30, 30), 1.6))
            p.setBrush(QColor(255, 60, 60, 40))
            for b in self.outlines:
                p.drawRect(int(k * b.x0 / ratio) - 1, int((height - k * b.y1) / ratio) - 1,
                           int(k * b.width / ratio) + 2, int(k * b.height / ratio) + 2)
        if self.rubberband is not None:
            x0, y0, x1, y1 = self.rubberband
            pen = QPen(Qt.black, 1, Qt.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawRect(QRectF(min(x0, x1) / ratio, (height - max(y0, y1)) / ratio,
                              abs(x1 - x0) / ratio, abs(y1 - y0) / ratio))
        p.end()

    # ---- events -> the process
    def _xy(self, event):
        pos = event.position()
        r = self.device_pixel_ratio
        return float(pos.x() * r), float((self.height() - pos.y()) * r)

    @staticmethod
    def _buttons(event) -> list:
        held = event.buttons()
        return [n for qb, n in BUTTONS.items() if held & qb]

    def mousePressEvent(self, event):
        b = BUTTONS.get(event.button())
        if b is not None:
            self.send("mouse", "press", *self._xy(event), b, False, mpl_modifiers(), self._buttons(event))

    def mouseDoubleClickEvent(self, event):
        b = BUTTONS.get(event.button())
        if b is not None:
            self.send("mouse", "press", *self._xy(event), b, True, mpl_modifiers(), self._buttons(event))

    def mouseReleaseEvent(self, event):
        b = BUTTONS.get(event.button())
        if b is not None:
            self.send("mouse", "release", *self._xy(event), b, False, mpl_modifiers(), self._buttons(event))

    def mouseMoveEvent(self, event):
        self.send("mouse", "motion", *self._xy(event), 0, False, mpl_modifiers(), self._buttons(event))

    def leaveEvent(self, event):
        self.send("leave")
        super().leaveEvent(event)

    def wheelEvent(self, event):
        if event.modifiers() & Qt.ControlModifier and getattr(self, "zoom_request", None) is not None:
            steps = event.angleDelta().y() / 120.0
            if steps:
                self.zoom_request(1.25 ** steps, self.mapTo(self._zoom_anchor_widget(), event.position().toPoint()))
            event.accept()
            return
        steps = event.angleDelta().y() / 120.0
        if steps:
            self.send("scroll", "wheel", *self._xy(event), steps, mpl_modifiers())
        event.ignore()  # (the scroll area scrolls too)

    def _zoom_anchor_widget(self):
        return getattr(self, "anchor_widget", None) or self

    def keyPressEvent(self, event):
        key = mpl_key(event)
        if key is not None:
            pos = self.mapFromGlobal(self.cursor().pos())
            r = self.device_pixel_ratio
            self.send("key", "press", key, float(pos.x() * r), float((self.height() - pos.y()) * r))

    def keyReleaseEvent(self, event):
        key = mpl_key(event)
        if key is not None:
            self.send("key", "release", key, 0.0, 0.0)


class _Size:
    """What a figure of MultiCanvas needs of a Figure here: its size and dpi (a real matplotlib
    Figure per copy would only cost time in the window)."""

    def __init__(self):
        self.dpi = 100.0
        self._inches = (6.4, 4.8)

    def set_dpi(self, dpi):
        self.dpi = float(dpi)

    def set_size_inches(self, w, h, forward=False):
        self._inches = (float(w), float(h))

    def get_size_inches(self):
        return self._inches


DEFAULT_INCHES = (6.4, 4.8)


# --------------------------------------------------------------- several figures
class MultiCanvas(QWidget):
    """Several figures (the layout repeated per group, as separate figures) in a grid; each
    one drawn by a figure process of its own (spread over several), each with its own
    zoom / pan. Looks like one canvas to the page holder: `figure` carries the whole size."""

    def __init__(self, figure, parent=None):
        super().__init__(parent)
        self.figure = figure
        self.busy = False
        self.canvases: list[RemoteCanvas] = []
        self.sizes: dict = {}  # fid -> (width, height) in inches each figure wants (Size "Auto")
        self.natural = False   # Size "Auto": each figure at its own size (else: the page split evenly)
        self.ncols = 1
        self.listener = None
        self.zoom_request = None
        self.outlines: list = []
        self.outlines_dpi = None

    @property
    def device_pixel_ratio(self) -> float:
        return self.devicePixelRatioF() or 1.0

    def get_width_height(self, physical=False):
        r = self.device_pixel_ratio if physical else 1.0
        return int(round(self.width() * r)), int(round(self.height() * r))

    def set_count(self, n: int, ncols: int) -> None:
        while len(self.canvases) > n:
            c = self.canvases.pop()
            c.close_figure()
            c.deleteLater()
        procs = max_processes()
        while len(self.canvases) < n:
            k = len(self.canvases)
            c = RemoteCanvas(_Size(), proc_index=k % procs, parent=self)
            c.listener = self._relay
            c.zoom_request = self._zoom
            c.anchor_widget = self
            c.show()
            self.canvases.append(c)
        self.ncols = max(1, ncols)
        self._place()

    def _relay(self, canvas, msg):
        if self.listener is not None:
            self.listener(canvas, msg)

    def _zoom(self, factor, pos):
        if self.zoom_request is not None:
            self.zoom_request(factor, pos)

    def setGeometry(self, *args):
        super().setGeometry(*args)
        self._place()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place()

    def _grid(self):
        """Column widths and row heights in inches (Size "Auto": the largest figure in each)."""
        n, nc = len(self.canvases), self.ncols
        nr = -(-n // nc)
        widths, heights = [0.0] * nc, [0.0] * nr
        known = [self.sizes[c.fid] for c in self.canvases if c.fid in self.sizes]
        default = known[0] if known else DEFAULT_INCHES  # (not known yet: like the others)
        for k, c in enumerate(self.canvases):
            wi, hi = self.sizes.get(c.fid, default)
            r, col = divmod(k, nc)
            widths[col] = max(widths[col], wi)
            heights[r] = max(heights[r], hi)
        return widths, heights

    def total_inches(self):
        widths, heights = self._grid()
        return (sum(widths), sum(heights))

    def place_now(self) -> None:
        self._place()

    def _place(self) -> None:
        n = len(self.canvases)
        if not n:
            return
        nc = self.ncols
        nr = -(-n // nc)
        if self.natural:
            widths, heights = self._grid()
            known = [self.sizes[c.fid] for c in self.canvases if c.fid in self.sizes]
            default = known[0] if known else DEFAULT_INCHES
            scale = self.width() / max(sum(widths), 1e-6)  # (logical pixels per inch)
            dpi = self.figure.dpi
            for k, c in enumerate(self.canvases):
                r, col = divmod(k, nc)
                wi, hi = self.sizes.get(c.fid, default)
                c.figure.set_dpi(dpi)
                c.figure.set_size_inches(wi, hi, forward=False)
                x0, y0 = sum(widths[:col]) * scale, sum(heights[:r]) * scale
                c.setGeometry(int(round(x0)), int(round(y0)), max(int(round(wi * scale)), 10),
                              max(int(round(hi * scale)), 10))
            return
        wi, hi = self.figure.get_size_inches()
        dpi = self.figure.dpi
        w, h = self.width() / nc, self.height() / nr
        for k, c in enumerate(self.canvases):
            c.figure.set_dpi(dpi)
            c.figure.set_size_inches(wi / nc, hi / nr, forward=False)
            r, col = divmod(k, nc)
            c.setGeometry(int(round(col * w)), int(round(r * h)), int(round((col + 1) * w)) - int(round(col * w)),
                          int(round((r + 1) * h)) - int(round(r * h)))

    def update(self):  # (outlines: on the figures themselves)
        super().update()
        for c in self.canvases:
            c.update()

    def close_figure(self) -> None:
        for c in self.canvases:
            c.close_figure()


# --------------------------------------------------------------- toolbar
class RemoteToolbar(QWidget):
    """matplotlib's navigation buttons for figures in the figure process: home, back,
    forward, pan, zoom, save - and the coordinates under the mouse."""

    tool = Signal(str, object)   # ("home" / "back" / "forward" / "mode", "pan" / "zoom" / "")
    saveRequested = Signal()

    def __init__(self, parent=None):
        from PySide6.QtWidgets import QHBoxLayout, QLabel, QToolButton
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(1)
        self.buttons = {}
        for name, tip, icon in (("home", "Reset original view (h)", "home"), ("back", "Back to previous view (c)", "back"),
                                ("forward", "Forward to next view (v)", "forward"),
                                ("pan", "Left button pans, right button zooms (p)", "move"),
                                ("zoom", "Zoom to rectangle (o)", "zoom_to_rect"),
                                ("save", "Save the figure", "filesave")):
            b = QToolButton()
            b.setAutoRaise(True)
            b.setToolTip(tip)
            b.setIcon(_icon(icon, self))
            if name in ("pan", "zoom"):
                b.setCheckable(True)
                b.clicked.connect(lambda checked, n=name: self._mode(n, checked))
            elif name == "save":
                b.clicked.connect(self.saveRequested.emit)
            else:
                b.clicked.connect(lambda _=False, n=name: self.tool.emit(n, None))
            lay.addWidget(b)
            self.buttons[name] = b
        self.message = QLabel("")
        self.message.setMinimumWidth(160)
        self.message.setStyleSheet("color: palette(mid);")
        lay.addWidget(self.message)

    def _mode(self, name, checked):
        other = "zoom" if name == "pan" else "pan"
        if checked:
            self.buttons[other].setChecked(False)
        self.tool.emit("mode", name if checked else "")

    def set_mode(self, mode: str) -> None:
        for n in ("pan", "zoom"):
            self.buttons[n].setChecked(mode == n)

    def set_message(self, text: str) -> None:
        self.message.setText(text.replace("\n", "  "))

    def current_mode(self) -> str:
        return "pan" if self.buttons["pan"].isChecked() else "zoom" if self.buttons["zoom"].isChecked() else ""


def _icon(name, widget):
    from matplotlib import cbook
    from PySide6.QtGui import QIcon, QPixmap
    from .theme import is_dark
    path = cbook._get_data_path("images", name + "_large.png")
    pm = QPixmap(str(path))
    if pm.isNull():
        pm = QPixmap(str(cbook._get_data_path("images", name + ".png")))
    if is_dark():  # (black icons on a dark window: lightened, as matplotlib's own toolbar does)
        img = pm.toImage()
        img.invertPixels()
        pm = QPixmap.fromImage(img)
    pm.setDevicePixelRatio(2.0)
    return QIcon(pm)


import atexit  # noqa: E402
import multiprocessing.util  # noqa: E402,F401 - its exit handler (waits for the processes) then runs after ours

atexit.register(POOL.close)  # (before multiprocessing waits for its non-daemon processes at exit)
