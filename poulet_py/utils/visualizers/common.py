"""Shared Dear PyGui window for the live oscilloscope and viewer.

The parent process only queues packets. A spawn process owns the window,
the panels, and the frame loop. ``PacketT`` is the object stored in that
queue after ``_prepare_packet``.
"""

try:
    from abc import abstractmethod
    from collections.abc import Iterator
    from math import ceil, sqrt
    from multiprocessing import Event, get_context
    from multiprocessing.context import SpawnProcess
    from multiprocessing.queues import Queue
    from multiprocessing.synchronize import Event as TypeEvent
    from queue import Empty, Full
    from time import monotonic, monotonic_ns, sleep
    from typing import Any, Literal, Protocol, cast

    from darkdetect import isDark
    from dearpygui.dearpygui import (
        add_subplots,
        add_text,
        add_theme_color,
        add_theme_style,
        add_window,
        bind_theme,
        configure_item,
        create_context,
        create_viewport,
        delete_item,
        destroy_context,
        is_dearpygui_running,
        is_item_hovered,
        is_key_down,
        is_mouse_button_double_clicked,
        mvAll,
        mvKey_R,
        mvKey_Spacebar,
        mvMouseButton_Left,
        mvPlot,
        mvPlotCol_AxisGrid,
        mvPlotCol_AxisText,
        mvPlotCol_FrameBg,
        mvPlotCol_InlayText,
        mvPlotCol_LegendBg,
        mvPlotCol_LegendBorder,
        mvPlotCol_LegendText,
        mvPlotCol_Line,
        mvPlotCol_PlotBg,
        mvPlotCol_PlotBorder,
        mvPlotCol_TitleText,
        mvPlotStyleVar_LineWeight,
        mvStyleVar_WindowPadding,
        mvThemeCat_Core,
        mvThemeCat_Plots,
        mvThemeCol_Text,
        mvThemeCol_WindowBg,
        render_dearpygui_frame,
        set_primary_window,
        set_viewport_title,
        setup_dearpygui,
        show_viewport,
        theme,
        theme_component,
    )
    from numpy import ndarray
    from pydantic import Field, PrivateAttr
    from screeninfo import ScreenInfoError, get_monitors
    from screeninfo.common import Monitor

    from poulet_py import LOGGER
    from poulet_py.config import BaseClass
except ImportError as e:
    raise ImportError("""
Missing 'vis' module. Install options:
- Dedicated:    pip install poulet_py[vis]
- Module:       pip install poulet_py[utils]
- Full:         pip install poulet_py[all]
""") from e


RGBA = tuple[int, int, int, int]

BG_DARK: RGBA = (20, 20, 20, 255)
BG_WHITE: RGBA = (240, 240, 240, 255)
CURSOR_COLOR: RGBA = (250, 183, 3, 255)
PALETTE_DARK: list[RGBA] = [
    (94, 213, 220, 255),
    (255, 103, 129, 255),
    (132, 224, 210, 255),
    (180, 160, 255, 255),
    (255, 179, 71, 255),
    (160, 220, 100, 255),
]
PALETTE_WHITE: list[RGBA] = [
    (20, 90, 160, 255),
    (190, 40, 80, 255),
    (20, 130, 110, 255),
    (110, 70, 190, 255),
    (200, 100, 20, 255),
    (80, 140, 20, 255),
]

_INVALID = -(1 << 62)
_MAX_CONSECUTIVE_FRAME_ERRORS = 5
_LOCK_FRAMES = 2
_THEMES: dict[tuple[RGBA, int, float], int] = {}
_STATS_PERIOD = 0.5
_CHANNELS = (1, 3, 4)
_FALLBACK_SIZE = (1280, 720)
_SCREEN_FRACTION = 0.9
_PROCESS_JOIN_SECONDS = 5.0
_READY_POLL_SECONDS = 0.05
_DROP_LOG_INTERVAL = 1.0
_DROP_ATTEMPTS = 50
_DROP_PAUSE_SECONDS = 0.001
_OPEN_TIMEOUT = 15.0


def _series_theme(color: RGBA, series_type: int, weight: float = 1.5) -> int:
    """Return a cached Dear PyGui theme id for one series colour."""
    key = (color, series_type, weight)
    cached = _THEMES.get(key)
    if cached is not None:
        return cached
    with theme() as handle:
        with theme_component(series_type):
            add_theme_color(mvPlotCol_Line, color, category=mvThemeCat_Plots)
            add_theme_style(
                mvPlotStyleVar_LineWeight,
                weight,
                category=mvThemeCat_Plots,
            )
    theme_id = cast("int", handle)
    _THEMES[key] = theme_id
    return theme_id


def _global_theme(*, dark: bool) -> int:
    """Window padding plus dark or light colours for the window and plots."""
    bg = BG_DARK if dark else BG_WHITE
    fg = (225, 225, 225, 255) if dark else (20, 20, 20, 255)
    plot_bg = (28, 28, 28, 255) if dark else (255, 255, 255, 255)
    grid = (255, 255, 255, 40) if dark else (0, 0, 0, 40)
    legend_bg = (20, 20, 20, 220) if dark else (255, 255, 255, 230)
    border = (110, 110, 110, 255)

    with theme() as handle:
        with theme_component(mvAll):
            add_theme_style(mvStyleVar_WindowPadding, 0, 0, category=mvThemeCat_Core)
            add_theme_color(mvThemeCol_WindowBg, bg, category=mvThemeCat_Core)
            add_theme_color(mvThemeCol_Text, fg, category=mvThemeCat_Core)
        with theme_component(mvPlot):
            for item, value in (
                (mvPlotCol_FrameBg, bg),
                (mvPlotCol_PlotBg, plot_bg),
                (mvPlotCol_PlotBorder, border),
                (mvPlotCol_LegendBg, legend_bg),
                (mvPlotCol_LegendBorder, border),
                (mvPlotCol_LegendText, fg),
                (mvPlotCol_TitleText, fg),
                (mvPlotCol_InlayText, fg),
                (mvPlotCol_AxisText, fg),
                (mvPlotCol_AxisGrid, grid),
            ):
                add_theme_color(item, value, category=mvThemeCat_Plots)
    return cast("int", handle)


def _auto_size() -> tuple[int, int]:
    """About 90% of the primary monitor, or 1280x720 when that cannot be read."""
    try:
        monitors: list[Monitor] = get_monitors()
        monitor = next(
            (item for item in monitors if getattr(item, "is_primary", False)),
            monitors[0],
        )
        width = int(monitor.width * _SCREEN_FRACTION)
        height = int(monitor.height * _SCREEN_FRACTION)
    except (ScreenInfoError, IndexError):
        return _FALLBACK_SIZE
    return (width, height)


class BasePanel(Protocol):
    """One plot inside the shared window.

    ``feed`` and ``catch_up`` stay on the concrete panels. The frame loop
    only needs the plot handle, the per-frame hooks, and ``reset_view``.
    """

    @property
    def plot(self) -> Any:
        """Dear PyGui plot item, used to detect a double-click."""
        ...

    def tick(self, now: float) -> None:
        """Housekeeping for this frame. ``now`` is seconds from ``monotonic``."""
        ...

    def update(self, now: float) -> None:
        """Draw the samples or the frame that is due."""
        ...

    def reset_view(self) -> None:
        """Restore the default zoom and pan."""
        ...


class BaseVisualizer[PacketT](BaseClass):
    """Live Dear PyGui window fed by ``add_data``.

    Configuration fields are the settings both windows share. Runtime
    handles (queue, process, events) are private and are created in
    ``open``. Subclasses keep the settings that only they use, and they
    implement how a packet becomes panels.
    """

    title: str = Field(default="Visualizer")
    max_panels: int = Field(default=64, gt=0, description="Safety cap on panel count")
    columns: int | None = Field(
        default=None,
        ge=1,
        description="Panels per row. None keeps a roughly square grid.",
    )
    link_axes: bool = Field(
        default=True,
        description=("Link x and y zoom and pan across panels. The default shares the time axis."),
    )
    show_axes: bool = Field(
        default=True,
        description=(
            "Draw x and y ticks. False hides both. The oscilloscope still "
            "keeps the time axis on the bottom panel when this is true."
        ),
    )
    show_stats: bool = Field(
        default=True,
        description=(
            "Viewer panels show size and display rate. Oscilloscope panels "
            "show the trace count and the latest x."
        ),
    )
    legend: bool = Field(default=True, description="Name the traces of each panel")
    interactive: bool = Field(
        default=True,
        description="Mouse zoom and pan, Space to pause, R or double-click to reset",
    )
    size: Literal["auto"] | tuple[int, int] = Field(default="auto")
    theme: Literal["auto", "dark", "white"] = Field(default="auto")
    queue_size: int = Field(
        default=1000,
        gt=0,
        description="Packets kept in the internal queue",
    )

    _size: tuple[int, int] = PrivateAttr(default=_FALLBACK_SIZE)
    _dark: bool = PrivateAttr(default=True)
    _window: Any = PrivateAttr(default=None)
    _placeholder: Any = PrivateAttr(default=None)
    _subplots: Any = PrivateAttr(default=None)
    _panels: dict[str, BasePanel] = PrivateAttr(default_factory=dict)
    _rejected: set[str] = PrivateAttr(default_factory=set)

    _queue: Queue[tuple[int, PacketT]] | None = PrivateAttr(default=None)
    _process: SpawnProcess | None = PrivateAttr(default=None)
    _ready: TypeEvent = PrivateAttr(default_factory=Event)
    _stop: TypeEvent = PrivateAttr(default_factory=Event)
    _reset_requested: TypeEvent = PrivateAttr(default_factory=Event)
    _error_queue: Queue[tuple[str, str]] | None = PrivateAttr(default=None)
    _started: bool = PrivateAttr(default=False)
    _active: bool = PrivateAttr(default=False)
    _paused: bool = PrivateAttr(default=False)
    _title_paused: bool = PrivateAttr(default=False)
    _keys: dict[str, bool] = PrivateAttr(default_factory=dict)
    _frame_errors: int = PrivateAttr(default=0)
    _dropped: int = PrivateAttr(default=0)
    _last_drop_log: float = PrivateAttr(default=float("-inf"))

    def model_post_init(self, context: Any, /) -> None:
        """Resolve the window size and the dark or light theme."""
        if self.size == "auto":
            self._size = _auto_size()
        else:
            self._size = self.size
        self._dark = self.theme == "dark" or (self.theme == "auto" and bool(isDark()))

    @property
    def is_open(self) -> bool:
        """True while the window is open and the render process has not died.

        A dead child clears ``_is_open``, so ``_ensure_open`` sees the same
        state as this property.
        """
        if not self._is_open:
            return False
        process = self._process
        if process is not None and (not process.is_alive() or self._stop.is_set()):
            self._is_open = False
        return self._is_open

    def _ensure_open(self) -> None:
        """Raise when the window is not open.

        The check goes through ``is_open``, which drops ``_is_open`` if the
        child has died.
        """
        if not self.is_open:
            raise RuntimeError(f"{type(self).__name__} is not open. Call open() first.")
        self._raise_pending_error()

    def open(self, timeout: float = _OPEN_TIMEOUT) -> None:
        """Start the window in a spawn process and wait until it is ready.

        Parameters
        ----------
        timeout : float, optional
            Seconds to wait for the child to report that the window is up.
            Default is 15.

        Raises
        ------
        RuntimeError
            The window did not become ready in time, or the child failed
            while starting.
        """
        if self.is_open:
            return
        self._prepare_session()
        try:
            self._start_process()
            self._wait_until_ready(timeout)
        except Exception:
            self.close()
            raise
        self._is_open = True

    def close(self) -> None:
        """Ask the render process to exit, and terminate it if it is still alive."""
        self._stop.set()
        self._active = False
        self._is_open = False
        process = self._process
        self._process = None
        if process is None:
            return
        process.join(_PROCESS_JOIN_SECONDS)
        if process.is_alive():
            LOGGER.warning(
                "%s render process still running after %s s; terminating",
                type(self).__name__,
                _PROCESS_JOIN_SECONDS,
            )
            process.terminate()
            process.join(_PROCESS_JOIN_SECONDS)

    def reset_view(self) -> None:
        """Ask the render process to restore every panel on its next frame."""
        self._reset_requested.set()

    def add_data(self, data: dict[str, ndarray[Any, Any]]) -> bool:
        """Queue one packet.

        Parameters
        ----------
        data : dict of ndarray
            Dataset name to array. Shape and dtype are checked here.

        Returns
        -------
        bool
            False when the window is not open. A full queue drops the
            oldest packet and still queues this one.

        Raises
        ------
        ValueError
            The packet shape, columns, or dtype is not valid.
        """
        packet = self._prepare_packet(data)
        if not self.is_open:
            return False
        if packet is None:
            return True
        self._enqueue(packet)
        return self.is_open

    def _prepare_session(self) -> None:
        self._started = True
        self._active = True
        self._error = None
        self._frame_errors = 0
        self._paused = False
        self._title_paused = False
        self._keys = {}
        self._rejected.clear()
        self._dropped = 0
        self._panels.clear()
        self._subplots = None
        self._window = None
        self._placeholder = None

    def _start_process(self) -> None:
        ctx = get_context("spawn")
        queue: Queue[tuple[int, PacketT]] = ctx.Queue(maxsize=self.queue_size)
        error_queue: Queue[tuple[str, str]] = ctx.Queue()
        self._queue = queue
        self._stop = ctx.Event()
        self._ready = ctx.Event()
        self._reset_requested = ctx.Event()
        self._error_queue = error_queue
        self._process = ctx.Process(
            target=_run_visualizer_process,
            args=(
                type(self),
                self.model_dump(),
                queue,
                self._stop,
                self._ready,
                self._reset_requested,
                error_queue,
            ),
            daemon=False,
        )
        self._process.start()

    def _wait_until_ready(self, timeout: float) -> None:
        if not self._wait_for_child(timeout):
            self.close()
            raise RuntimeError(f"{type(self).__name__} did not open within {timeout} s")
        failure = self._startup_failure()
        if failure is not None:
            self.close()
            raise RuntimeError(failure)

    def _wait_for_child(self, timeout: float) -> bool:
        deadline = monotonic() + timeout
        ready = self._ready
        process = self._process
        while True:
            remaining = deadline - monotonic()
            if remaining <= 0:
                return False
            if ready.wait(min(remaining, _READY_POLL_SECONDS)):
                return True
            if process is not None and not process.is_alive():
                return True

    def _startup_failure(self) -> str | None:
        error = self._pop_error()
        if error is not None:
            kind, message = error
            return f"{type(self).__name__} failed to start: {kind}: {message}"
        if self._stop.is_set():
            return f"{type(self).__name__} stopped during startup"
        process = self._process
        if process is not None and not process.is_alive():
            return f"{type(self).__name__} exited during startup"
        return None

    def _pop_error(self) -> tuple[str, str] | None:
        errors = self._error_queue
        if errors is None:
            return None
        try:
            return errors.get_nowait()
        except Empty:
            return None

    def _enqueue(self, packet: PacketT) -> None:
        """Keep the newest packet. A full queue drops the oldest one first.

        ``multiprocessing.Queue`` reports ``Full`` from its semaphore while
        the pipe can still be empty, so the drop is retried. This returns
        only after the packet is queued or the window has closed.
        """
        queue = self._queue
        if queue is None:
            return
        item = (monotonic_ns(), packet)
        while self.is_open:
            try:
                queue.put_nowait(item)
                return
            except Full:
                if not self._drop_oldest(queue):
                    sleep(_DROP_PAUSE_SECONDS)

    def _iter_ready_packets(self) -> Iterator[PacketT]:
        """Yield queued packets. ``Empty`` means this frame has no more data."""
        queue = self._queue
        if queue is None:
            raise RuntimeError("No queue has been assigned")
        while True:
            try:
                packet = queue.get_nowait()[1]
            except Empty:
                return
            yield packet

    def _drop_oldest(self, queue: Queue[tuple[int, PacketT]]) -> bool:
        for _attempt in range(_DROP_ATTEMPTS):
            try:
                queue.get_nowait()
            except Empty:
                sleep(_DROP_PAUSE_SECONDS)
                continue
            self._note_drop()
            return True
        return False

    def _note_drop(self) -> None:
        self._dropped += 1
        now = monotonic()
        if now - self._last_drop_log < _DROP_LOG_INTERVAL:
            return
        self._last_drop_log = now
        LOGGER.warning(
            "%s queue full; dropped %d packet(s)",
            type(self).__name__,
            self._dropped,
        )

    def _report_error(self, exc: BaseException) -> None:
        self._error = exc
        errors = self._error_queue
        if errors is None:
            return
        try:
            errors.put_nowait((type(exc).__name__, str(exc)))
        except Exception:
            LOGGER.exception("Could not report a %s error", type(self).__name__)

    @abstractmethod
    def _prepare_packet(self, data: dict[str, ndarray[Any, Any]]) -> PacketT | None:
        """Turn one ``add_data`` payload into a queue item.

        Return None when the payload has nothing to draw.
        """
        ...

    @abstractmethod
    def _drain_queue(self) -> Any:
        """Take every pending packet and merge it for this frame."""
        ...

    @abstractmethod
    def _ensure_panels(self, data: Any) -> None:
        """Create panels for keys that arrived in ``data``."""
        ...

    @abstractmethod
    def _ingest(self, data: Any) -> None:
        """Hand ``data`` to the panels that already exist."""
        ...

    @abstractmethod
    def _add_panel(self, name: str) -> bool:
        """Create the panel ``name``. Return False when the cap is reached."""
        ...

    def _on_resume(self) -> None:
        """Hook for leaving pause. The viewer drops its frame backlog here."""
        return None

    def _create_extras(self) -> None:
        """Hook for widgets created before the main window, such as textures."""
        return None

    def _grid_shape(self, count: int) -> tuple[int, int]:
        """Return ``(rows, columns)`` for ``count`` panels."""
        if self.columns is None:
            requested = ceil(sqrt(count))
        else:
            requested = self.columns
        columns = min(requested, count)
        return ceil(count / columns), columns

    def _reserve_panel(self, name: str) -> bool:
        """Return False, once, when ``name`` would exceed ``max_panels``."""
        if len(self._panels) < self.max_panels:
            return True
        if name not in self._rejected:
            self._rejected.add(name)
            LOGGER.warning(
                "Maximum number of panels (%d) reached; ignoring %r",
                self.max_panels,
                name,
            )
        return False

    def _ensure_subplots(self, count: int, *, link_x: bool, link_y: bool) -> Any:
        """Create or resize the subplot grid and return its Dear PyGui id."""
        rows, cols = self._grid_shape(count)
        if self._subplots is None:
            if self._placeholder is not None:
                delete_item(self._placeholder)
                self._placeholder = None
            self._subplots = add_subplots(
                rows,
                cols,
                parent=self._window,
                width=-1,
                height=-1,
                link_all_x=link_x,
                link_all_y=link_y,
            )
        else:
            configure_item(self._subplots, rows=rows, columns=cols)
        if not self._subplots:
            raise RuntimeError("No subplot grid is available")
        return self._subplots

    def _build_ui(self) -> None:
        """Create the themed window and the placeholder shown before any data."""
        bind_theme(_global_theme(dark=self._dark))
        self._create_extras()
        self._window = add_window(
            no_title_bar=True,
            no_scrollbar=True,
            no_move=True,
            no_resize=True,
            no_collapse=True,
        )
        self._placeholder = add_text(
            "Waiting for data...",
            parent=self._window,
            indent=12,
        )

    def _release_widgets(self) -> None:
        self._panels.clear()
        self._subplots = None
        self._window = None
        self._placeholder = None

    def _handle_input(self) -> None:
        """Apply Space, R, double-click, and ``reset_view`` for this frame."""
        reset = self._reset_requested.is_set() or self._shortcut_reset()
        if reset:
            self._reset_requested.clear()
            for panel in self._panels.values():
                panel.reset_view()
        self._sync_pause_title()

    def _shortcut_reset(self) -> bool:
        if not self.interactive:
            return False
        down = {
            "pause": bool(is_key_down(mvKey_Spacebar)),
            "reset": bool(is_key_down(mvKey_R)),
        }
        pressed = {name: held and not self._keys.get(name, False) for name, held in down.items()}
        self._keys = down
        if pressed["pause"]:
            self._paused = not self._paused
        hovered = False
        if is_mouse_button_double_clicked(mvMouseButton_Left):
            hovered = any(is_item_hovered(panel.plot) for panel in self._panels.values())
        return bool(pressed["reset"] or hovered)

    def _sync_pause_title(self) -> None:
        if self._paused == self._title_paused:
            return
        self._title_paused = self._paused
        if self._paused:
            set_viewport_title(f"{self.title} [paused]")
        else:
            set_viewport_title(self.title)
            self._on_resume()

    def _frame(self) -> None:
        """Handle input, ingest queued packets, then tick and draw every panel."""
        try:
            self._handle_input()
            data = self._drain_queue()
            if data:
                self._ensure_panels(data)
                self._ingest(data)
            now = monotonic()
            for panel in self._panels.values():
                panel.tick(now)
                if not self._paused:
                    panel.update(now)
            self._frame_errors = 0
        except Exception:
            LOGGER.exception("%s frame failed", type(self).__name__)
            self._frame_errors += 1
            if self._frame_errors >= _MAX_CONSECUTIVE_FRAME_ERRORS:
                LOGGER.error("Too many consecutive frame errors; stopping")
                self._stop.set()

    def _run(self) -> None:
        """Dear PyGui loop. Runs only inside the render process."""
        context_created = False
        try:
            create_context()
            context_created = True
            _THEMES.clear()
            self._build_ui()
            window = self._window
            if window is None:
                raise RuntimeError(f"{type(self).__name__} window was not created")
            create_viewport(
                title=self.title,
                width=self._size[0],
                height=self._size[1],
                clear_color=BG_DARK if self._dark else BG_WHITE,
            )
            setup_dearpygui()
            show_viewport()
            set_primary_window(window, value=True)
            self._ready.set()
            while is_dearpygui_running() and not self._stop.is_set():
                self._frame()
                render_dearpygui_frame()
        except Exception as exc:
            self._report_error(exc)
            LOGGER.exception("%s failed", type(self).__name__)
        finally:
            self._stop.set()
            self._active = False
            self._release_widgets()
            _THEMES.clear()
            if context_created:
                try:
                    destroy_context()
                except Exception:
                    LOGGER.exception("destroy_context() failed")
            self._ready.set()


def _run_visualizer_process(
    cls: type[BaseVisualizer[Any]],
    config: dict[str, Any],
    queue: Queue[tuple[int, Any]],
    stop_event: TypeEvent,
    ready_event: TypeEvent,
    reset_event: TypeEvent,
    error_queue: Queue[tuple[str, str]],
) -> None:
    """Process entry: rebuild the window from ``config`` and run it."""
    try:
        visualizer = cls(**config)
        visualizer._queue = queue
        visualizer._stop = stop_event
        visualizer._ready = ready_event
        visualizer._reset_requested = reset_event
        visualizer._error_queue = error_queue
        visualizer._run()
    except Exception as exc:
        LOGGER.exception("%s process failed", getattr(cls, "__name__", "visualizer"))
        try:
            error_queue.put_nowait((type(exc).__name__, str(exc)))
        except Exception:
            LOGGER.exception("Could not report a visualizer process error")
    finally:
        ready_event.set()
