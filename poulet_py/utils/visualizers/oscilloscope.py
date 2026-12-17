"""Live oscilloscope. Each ``add_data`` packet is one or more traces.

A plain array has shape ``(n, 1 + m)`` with x in column 0. A structured
array is 1-D and its first field is x. Values are binned to min/max
pairs over ``duration`` and drawn as a sweep.
"""

try:
    from typing import Any

    from dearpygui.dearpygui import (
        add_inf_line_series,
        add_line_series,
        add_plot,
        add_plot_axis,
        add_plot_legend,
        add_text,
        bind_item_theme,
        configure_item,
        get_axis_limits,
        get_item_rect_min,
        get_item_rect_size,
        get_text_size,
        is_item_hovered,
        is_mouse_button_down,
        move_item,
        mvInfLineSeries,
        mvLineSeries,
        mvMouseButton_Left,
        mvPlot_Location_NorthEast,
        mvXAxis,
        mvYAxis,
        set_axis_limits,
        set_axis_limits_auto,
        set_item_pos,
        set_value,
        tooltip,
    )
    from numpy import (
        argsort,
        asarray,
        column_stack,
        concatenate,
        diff,
        empty,
        flatnonzero,
        floor,
        fmax,
        fmin,
        full,
        insert,
        isfinite,
        nan,
        ndarray,
        searchsorted,
    )
    from pydantic import BaseModel, Field, PrivateAttr

    from poulet_py.utils.visualizers.common import (
        _INVALID,
        _LOCK_FRAMES,
        CURSOR_COLOR,
        PALETTE_DARK,
        PALETTE_WHITE,
        BaseVisualizer,
        _series_theme,
    )
except ImportError as e:
    raise ImportError("""
Missing 'vis' module. Install options:
- Dedicated:    pip install poulet_py[vis]
- Module:       pip install poulet_py[utils]
- Full:         pip install poulet_py[all]
""") from e


_MIN_COLUMNS = 2
_TABLE_NDIM = 2
_MIN_BINS = 8
_UNIT_PEAK = 1.0
_SMALL_PEAK = 10.0
_MIN_TICK_CHARS = 4
_SIGN_CHAR = 1
_DECIMAL_CHARS = 2
_AXIS_EPSILON = 1e-9
_AXIS_TOLERANCE = 1e-3
_GROW_PAD = 0.25
_STEADY_PAD = 0.1
_SHRINK_RATIO = 0.5
_BIN_LO = 0.25
_BIN_HI = 0.75
_TITLE_GAP = 12
_TITLE_DROP = 6


class Trace(BaseModel):
    """Min/max bins for one curve over a single sweep of ``duration``."""

    duration: float = Field(..., gt=0, description="Sweep length in x units")
    n_bins: int = Field(..., ge=_MIN_BINS)

    _gid: ndarray[Any, Any] = PrivateAttr()
    _mn: ndarray[Any, Any] = PrivateAttr()
    _mx: ndarray[Any, Any] = PrivateAttr()
    _bin_w: float = PrivateAttr(default=1.0)
    _g_latest: int = PrivateAttr(default=_INVALID)
    _x_latest: float = PrivateAttr(default=float("-inf"))
    _dirty: bool = PrivateAttr(default=False)
    _bounds: tuple[float, float] | None = PrivateAttr(default=None)
    _hi: float = PrivateAttr(default=float("-inf"))

    def model_post_init(self, context: Any, /) -> None:
        """Allocate one slot per bin."""
        n_bins = self.n_bins
        self._bin_w = self.duration / n_bins
        self._gid = full(n_bins, _INVALID, dtype="int64")
        self._mn = full(n_bins, nan, dtype="float32")
        self._mx = full(n_bins, nan, dtype="float32")

    @property
    def dirty(self) -> bool:
        """True after ``add`` until ``xy`` is called."""
        return self._dirty

    @property
    def x_latest(self) -> float:
        """Largest x passed to ``add``, or ``-inf`` when empty."""
        return self._x_latest

    @property
    def bounds(self) -> tuple[float, float] | None:
        """``(min, max)`` of the plotted values, or None when empty."""
        return self._bounds

    def add(self, x: ndarray[Any, Any], y: ndarray[Any, Any]) -> None:
        """Bin sorted samples into min/max pairs.

        Parameters
        ----------
        x : ndarray
            Sorted float64 sample positions.
        y : ndarray
            Float32 values. Non-finite samples are ignored inside a bin.
            Samples older than one sweep are dropped. A later sweep
            overwrites a slot; a later chunk in the same bin merges by
            min and max.
        """
        if x.size == 0:
            return
        n_bins = self.n_bins
        bin_ids = floor(x / self._bin_w).astype("int64")
        starts = flatnonzero(concatenate(([True], bin_ids[1:] != bin_ids[:-1])))
        unique_ids = bin_ids[starts]
        lows = fmin.reduceat(y, starts)
        highs = fmax.reduceat(y, starts)

        first = int(searchsorted(unique_ids, unique_ids[-1] - n_bins, side="right"))
        unique_ids = unique_ids[first:]
        lows = lows[first:]
        highs = highs[first:]
        slots = unique_ids % n_bins

        previous = self._gid[slots]
        newer = unique_ids > previous
        same = unique_ids == previous
        fresh = slots[newer]
        self._gid[fresh] = unique_ids[newer]
        self._mn[fresh] = lows[newer]
        self._mx[fresh] = highs[newer]
        continued = slots[same]
        self._mn[continued] = fmin(self._mn[continued], lows[same])
        self._mx[continued] = fmax(self._mx[continued], highs[same])

        self._g_latest = max(self._g_latest, int(unique_ids[-1]))
        self._x_latest = max(self.x_latest, float(x[-1]))
        self._dirty = True

    def xy(self) -> tuple[ndarray[Any, Any], ndarray[Any, Any]]:
        """Return the points to draw and clear ``dirty``.

        Each occupied bin becomes a (min, max) pair, in slot order. Bins
        to the left of the newest sample belong to this sweep and bins to
        the right belong to the previous one. A NaN between those groups
        keeps the line from connecting across the wrap.
        """
        self._dirty = False
        n_bins = self.n_bins
        valid = (
            (self._gid > self._g_latest - n_bins)
            & (self._gid > _INVALID)
            & isfinite(self._mn)
            & isfinite(self._mx)
        )
        idx = flatnonzero(valid)
        count = idx.size
        if count == 0:
            self._bounds = None
            return empty(0), empty(0)

        width = self._bin_w
        px = empty(2 * count, "float64")
        py = empty(2 * count, "float64")
        px[0::2] = (idx + _BIN_LO) * width
        px[1::2] = (idx + _BIN_HI) * width
        py[0::2] = self._mn[idx]
        py[1::2] = self._mx[idx]
        self._bounds = (float(py.min()), float(py.max()))

        split_at = int(searchsorted(idx, self._g_latest % n_bins, side="right"))
        if 0 < split_at < count:
            cut = 2 * split_at
            px = insert(px, cut, px[cut - 1])
            py = insert(py, cut, nan)
        return px, py


class SeriesPanel(BaseModel):
    """One sweep plot: its curves, cursor, and overlaid title."""

    name: str = Field(...)
    parent: int | str = Field(..., description="Dear PyGui subplots container")
    overlay: int | str = Field(..., description="Dear PyGui window")
    duration: float = Field(default=6.0)
    x_label: str | None = Field(default=None)
    legend: bool = Field(default=True)
    show_x_axis: bool = Field(default=True)
    show_y_axis: bool = Field(default=True)
    show_stats: bool = Field(
        default=False,
        description="Append the trace count and the latest x to the title.",
    )
    dark: bool = Field(default=True)
    static: bool = Field(default=False, description="True disables mouse interaction")
    y_lim: tuple[float, float] | None = Field(
        default=None,
        description="Fixed (ymin, ymax). None follows the data.",
    )
    max_points: int = Field(default=2000, ge=16, description="Display points per trace")
    title_max_chars: int = Field(
        default=24,
        ge=4,
        description="Longer panel names are truncated. Hover shows the full name.",
    )

    _plot: int | str | None = PrivateAttr(default=None)
    _x_axis: Any = PrivateAttr(default=None)
    _y_axis: Any = PrivateAttr(default=None)
    _cursor: Any = PrivateAttr(default=None)
    _buffers: dict[str, Trace] = PrivateAttr(default_factory=dict)
    _series: dict[str, int | str] = PrivateAttr(default_factory=dict)
    _x_release: int = PrivateAttr(default=0)
    _y_release: int = PrivateAttr(default=0)
    _follow_y: bool = PrivateAttr(default=True)
    _y_expected: tuple[float, float] | None = PrivateAttr(default=None)
    _bounds: tuple[float, float] | None = PrivateAttr(default=None)
    _title_pos: tuple[int, int] | None = PrivateAttr(default=None)
    _char_w: float = PrivateAttr(default=7.0)
    _title: Any = PrivateAttr(default=None)
    _short_name: str = PrivateAttr(default="")
    _shown_title: str = PrivateAttr(default="")

    @property
    def plot(self) -> Any:
        """Dear PyGui plot item."""
        return self._plot

    @property
    def traces(self) -> dict[str, Trace]:
        """Curves keyed by label."""
        return self._buffers

    @property
    def follows_y(self) -> bool:
        """True while Y is still tracking the data instead of the user."""
        return self._follow_y

    def model_post_init(self, context: Any, /) -> None:
        """Build the plot, axes, cursor, and title."""
        self._plot = add_plot(
            label=self.name,
            parent=self.parent,
            width=-1,
            height=-1,
            no_inputs=self.static,
            no_title=True,
        )
        self._x_axis = add_plot_axis(
            mvXAxis,
            label=self.x_label or "",
            parent=self.plot,
            no_tick_labels=not self.show_x_axis,
            no_tick_marks=not self.show_x_axis,
            no_label=not self.show_x_axis,
        )
        self._y_axis = add_plot_axis(
            mvYAxis,
            parent=self.plot,
            no_tick_labels=not self.show_y_axis,
            no_tick_marks=not self.show_y_axis,
        )
        if self.legend:
            add_plot_legend(
                parent=self._plot,
                location=mvPlot_Location_NorthEast,
                horizontal=True,
            )
        self._cursor = add_inf_line_series([0], label="##cursor", parent=self._y_axis)
        bind_item_theme(
            self._cursor,
            _series_theme(CURSOR_COLOR, mvInfLineSeries, weight=1.0),
        )
        self._make_title()
        self.reset_view()

    def feed(self, data: ndarray[Any, Any], labels: list[str]) -> None:
        """Append a structured array (``ts`` plus the trace fields).

        Parameters
        ----------
        data : ndarray
            Structured samples. The ``ts`` field is x.
        labels : list of str
            Trace fields to draw. A curve is created the first time a
            label is seen.
        """
        timestamps = asarray(data["ts"], dtype="float64")
        for label in labels:
            if label not in self._buffers:
                self._add_curve(label)
            self._buffers[label].add(timestamps, asarray(data[label], dtype="float32"))

    def update(self, now: float) -> None:
        """Redraw dirty curves, follow Y, and move the cursor.

        Parameters
        ----------
        now : float
            Shared frame clock, in seconds. The sweep does not use it.
            Nothing is drawn until the first ``feed``.
        """
        del now
        if not self._buffers:
            return
        for label, buf in self._buffers.items():
            if not buf.dirty:
                continue
            px, py = buf.xy()
            set_value(self._series[label], [px, py])

        bounds = [buf.bounds for buf in self._buffers.values() if buf.bounds is not None]
        if bounds:
            self._bounds = (min(item[0] for item in bounds), max(item[1] for item in bounds))
        else:
            self._bounds = None
        dragging = is_item_hovered(self.plot) and is_mouse_button_down(mvMouseButton_Left)
        if not dragging:
            self._follow_fit()

        x_latest = max(buf.x_latest for buf in self._buffers.values())
        if isfinite(x_latest):
            set_value(self._cursor, [[x_latest % self.duration]])

    def tick(self, now: float) -> None:
        """Keep the title in place, release locked axes, and notice a user Y change.

        Parameters
        ----------
        now : float
            Shared frame clock, in seconds. The sweep does not use it.
        """
        del now
        self._refresh_title()
        self._place_title()
        if self.static:
            return
        if self._x_release > 0:
            self._x_release -= 1
            if self._x_release == 0:
                set_axis_limits_auto(self._x_axis)
        if self._y_release > 0:
            self._y_release -= 1
            if self._y_release == 0:
                set_axis_limits_auto(self._y_axis)
        elif self._follow_y and self._y_expected is not None:
            low, high = get_axis_limits(self._y_axis)
            expected_low, expected_high = self._y_expected
            tolerance = _AXIS_TOLERANCE * max(expected_high - expected_low, _AXIS_EPSILON)
            moved = abs(low - expected_low) > tolerance or abs(high - expected_high) > tolerance
            if moved:
                self._follow_y = False

    def reset_view(self) -> None:
        """Put X back on the full sweep and Y back on the data, or on ``y_lim``."""
        self._lock_x()
        self._y_release = 0
        self._y_expected = None
        if self.y_lim is not None:
            self._follow_y = False
            self._lock_y(*self.y_lim)
            return
        self._follow_y = True
        if self._bounds is None:
            self._lock_y(-1.0, 1.0)
            return
        self._follow_fit(force=True)

    def set_show_x_axis(self, *, show: bool) -> None:
        """Show or hide the x ticks and label.

        Parameters
        ----------
        show : bool
            True draws the time ticks. Only the bottom panel keeps them.
        """
        configure_item(
            self._x_axis,
            no_tick_labels=not show,
            no_tick_marks=not show,
            no_label=not show,
        )

    def _lock_x(self) -> None:
        set_axis_limits(self._x_axis, 0, self.duration)
        self._x_release = 0 if self.static else _LOCK_FRAMES

    def _lock_y(self, low: float, high: float) -> None:
        set_axis_limits(self._y_axis, low, high)
        self._y_expected = (low, high)
        self._y_release = 0 if self.static else _LOCK_FRAMES

    def _follow_fit(self, *, force: bool = False) -> None:
        """Fit Y to the data, with extra padding when the signal outgrows the view.

        A lock blocks mouse input for a couple of frames, so a growing
        signal must not re-lock on every frame. Padding is larger when
        the data has just left the current limits.
        """
        if self.y_lim is not None or not self._follow_y or self._bounds is None:
            return
        if self._y_release > 0 and not force:
            return
        low, high = self._bounds
        span = high - low
        current = self._y_expected
        growing = current is not None and (low < current[0] or high > current[1])
        fraction = _GROW_PAD if growing else _STEADY_PAD
        if span > _AXIS_EPSILON:
            pad = fraction * span
        else:
            pad = max(fraction * abs(high), 1.0)
        low, high = low - pad, high + pad
        if current is None:
            self._lock_y(low, high)
            return
        wider = low < current[0] or high > current[1]
        shrunk = (high - low) < _SHRINK_RATIO * (current[1] - current[0])
        if force or wider or shrunk:
            self._lock_y(low, high)

    def _add_curve(self, label: str) -> None:
        palette = PALETTE_DARK if self.dark else PALETTE_WHITE
        color = palette[len(self._buffers) % len(palette)]
        self._buffers[label] = Trace(
            duration=self.duration,
            n_bins=max(_MIN_BINS, self.max_points // 2),
        )
        series = add_line_series([], [], label=label, parent=self._y_axis)
        bind_item_theme(series, _series_theme(color, mvLineSeries))
        self._series[label] = series
        move_item(self._cursor, parent=self._y_axis)

    def _make_title(self) -> None:
        """Short name over the plot. Hover shows the full name when it was cut."""
        limit = self.title_max_chars
        if len(self.name) <= limit:
            short = self.name
        else:
            short = self.name[: limit - 3] + "..."
        self._short_name = short
        self._shown_title = short
        text_size = get_text_size("0")
        self._char_w = float(text_size[0] if text_size else 7.0)
        self._title = add_text(short, parent=self.overlay, pos=(0, 0))
        if short != self.name:
            with tooltip(self._title):
                add_text(self.name)

    def _refresh_title(self) -> None:
        """Show the trace count and latest x when ``show_stats`` is set."""
        text = self._short_name
        if self.show_stats and self._buffers:
            count = len(self._buffers)
            latest = max(buf.x_latest for buf in self._buffers.values())
            if isfinite(latest):
                text = f"{self._short_name}  {count} tr  {latest:.3g}"
            else:
                text = f"{self._short_name}  {count} tr"
        if text == self._shown_title:
            return
        self._shown_title = text
        set_value(self._title, text)

    def _place_title(self) -> None:
        """Anchor the title to the top-left of the plot, clear of the y ticks.

        ImPlot does not expose the inner rectangle, so the tick width is
        estimated from the current limits.
        """
        size = get_item_rect_size(self.plot)
        if size[0] <= 1 or size[1] <= 1:
            return
        left, top = get_item_rect_min(self.plot)
        low, high = get_axis_limits(self._y_axis)
        peak = max(abs(low), abs(high))
        digits = len(str(int(peak))) if peak >= _UNIT_PEAK else 1
        extras = (_SIGN_CHAR if low < 0 else 0) + (_DECIMAL_CHARS if peak < _SMALL_PEAK else 0)
        chars = max(_MIN_TICK_CHARS, digits + extras)
        pos = (round(left + chars * self._char_w + _TITLE_GAP), round(top + _TITLE_DROP))
        if pos != self._title_pos:
            set_item_pos(self._title, list(pos))
            self._title_pos = pos


class Oscilloscope(BaseVisualizer[dict[str, ndarray[Any, Any]]]):
    """Sweeping line plots for live signals.

    ``add_data`` takes a mapping of dataset name to array. Shape, column
    count, and dtype are checked in the caller. With ``split_traces``,
    each column gets its own panel. Otherwise each dataset is one panel.
    X runs from 0 to ``duration`` and wraps.

    ``show_axes`` draws y ticks on every panel and the time axis on the
    bottom panel. False hides both axes. ``link_axes`` links x and y
    across panels and defaults to True, so the time axis is shared.
    ``show_stats`` adds the trace count and the latest x to each panel
    title.
    """

    title: str = Field(default="Oscilloscope")
    duration: float = Field(default=20.0, gt=0, description="Sweep length in x units (seconds)")
    max_points: int = Field(
        default=2000,
        ge=16,
        description="Display points per trace per duration",
    )
    split_traces: bool = Field(
        default=True,
        description="True: one panel per trace. False: one panel per dataset.",
    )
    y_lim: tuple[float, float] | None = Field(
        default=None,
        description="Fixed (ymin, ymax). None fits each panel to its data.",
    )
    x_label: str | None = Field(
        default="Time (s)",
        description="Shown under the bottom panel only",
    )
    title_max_chars: int = Field(
        default=24,
        ge=4,
        description="Longer panel names are truncated. Hover shows the full name.",
    )
    columns: int | None = Field(
        default=1,
        ge=1,
        description="Panels per row. The sweep layout uses one column.",
    )

    def _prepare_packet(
        self,
        data: dict[str, ndarray[Any, Any]],
    ) -> dict[str, ndarray[Any, Any]] | None:
        """Check and normalize arrays in the caller.

        A bad shape, column count, or dtype raises ``ValueError`` here.
        ``None`` means every array was empty.
        """
        packet: dict[str, ndarray[Any, Any]] = {}
        for name, values in data.items():
            normalized = _normalize(name, values)
            if normalized is not None:
                packet[name] = normalized
        if not packet:
            return None
        return packet

    def _add_panel(self, name: str) -> bool:
        """Add a sweep panel. The previous bottom panel loses its x axis."""
        if not self._reserve_panel(name):
            return False
        for previous in self._panels.values():
            if isinstance(previous, SeriesPanel):
                previous.set_show_x_axis(show=False)
        subplots = self._ensure_subplots(
            len(self._panels) + 1,
            link_x=self.link_axes,
            link_y=self.link_axes,
        )
        self._panels[name] = SeriesPanel(
            name=name,
            parent=subplots,
            overlay=self._window,
            duration=self.duration,
            x_label=self.x_label,
            legend=self.legend,
            show_x_axis=self.show_axes,
            show_y_axis=self.show_axes,
            show_stats=self.show_stats,
            dark=self._dark,
            static=not self.interactive,
            y_lim=self.y_lim,
            max_points=self.max_points,
            title_max_chars=self.title_max_chars,
        )
        return True

    def _panel_names(self, key: str, labels: tuple[str, ...]) -> list[tuple[str, list[str]]]:
        """Map a dataset to ``(panel name, trace labels)`` pairs."""
        if not self.split_traces or len(labels) == 1:
            return [(key, list(labels))]
        return [(f"{key}[{label}]", [label]) for label in labels]

    def _drain_queue(self) -> dict[str, ndarray[Any, Any]]:
        chunks: dict[str, list[ndarray[Any, Any]]] = {}
        for packet in self._iter_ready_packets():
            for key, arr in packet.items():
                normalized = _normalize(key, arr)
                if normalized is not None:
                    chunks.setdefault(key, []).append(normalized)
        return {key: _merge_chunks(items) for key, items in chunks.items()}

    def _ensure_panels(self, data: dict[str, ndarray[Any, Any]]) -> None:
        for key, arr in data.items():
            names = arr.dtype.names
            if not names:
                raise RuntimeError("Not a structured array in the data packet")
            for name, _labels in self._panel_names(key, names[1:]):
                if name not in self._panels and name not in self._rejected:
                    self._add_panel(name)

    def _ingest(self, data: dict[str, ndarray[Any, Any]]) -> None:
        for key, arr in data.items():
            names = arr.dtype.names
            if not names:
                raise RuntimeError("Not a structured array in the data packet")
            for name, labels in self._panel_names(key, names[1:]):
                panel = self._panels.get(name)
                if isinstance(panel, SeriesPanel):
                    panel.feed(arr, labels=labels)


def _normalize(name: str, arr: Any) -> ndarray[Any, Any] | None:
    """Return a 1-D array with a ``ts`` field and one float32 field per trace."""
    values = asarray(arr)
    if values.ndim == 0:
        values = values.reshape(1)
    if values.dtype.names:
        timestamps, samples, labels = _from_structured(name, values)
    else:
        timestamps, samples, labels = _from_plain(name, values)
    return _pack_samples(name, timestamps, samples, labels)


def _from_structured(
    name: str,
    values: ndarray[Any, Any],
) -> tuple[ndarray[Any, Any], ndarray[Any, Any], list[str]]:
    field_names = list(values.dtype.names or ())
    if values.ndim != 1 or len(field_names) < _MIN_COLUMNS:
        raise ValueError(f"{name!r}: structured array needs 1-D data and at least 2 fields")
    for field in field_names:
        field_dtype = values.dtype[field]
        if field_dtype.base.kind not in "biuf":
            raise ValueError(f"{name!r}: unsupported dtype {field_dtype}")
    labels = field_names[1:]
    timestamps = values[field_names[0]].astype("float64")
    samples = column_stack([values[label].astype("float32") for label in labels])
    return timestamps, samples, labels


def _from_plain(
    name: str,
    values: ndarray[Any, Any],
) -> tuple[ndarray[Any, Any], ndarray[Any, Any], list[str]]:
    if values.ndim != _TABLE_NDIM or values.shape[1] < _MIN_COLUMNS:
        raise ValueError(f"{name!r}: expected shape (n, 1 + m) with x in column 0")
    if values.dtype.kind not in "biuf":
        raise ValueError(f"{name!r}: unsupported dtype {values.dtype}")
    timestamps = values[:, 0].astype("float64")
    samples = values[:, 1:].astype("float32")
    labels = [str(index) for index in range(1, values.shape[1])]
    return timestamps, samples, labels


def _pack_samples(
    name: str,
    timestamps: ndarray[Any, Any],
    samples: ndarray[Any, Any],
    labels: list[str],
) -> ndarray[Any, Any] | None:
    if "ts" in labels:
        raise ValueError(f"{name!r}: 'ts' is reserved for the x field")
    if timestamps.size == 0:
        return None
    finite_x = isfinite(timestamps)
    if not finite_x.all():
        timestamps = timestamps[finite_x]
        samples = samples[finite_x]
        if timestamps.size == 0:
            return None
    samples = samples.copy()
    samples[~isfinite(samples)] = nan
    if timestamps.size > 1 and (diff(timestamps) < 0).any():
        order = argsort(timestamps, kind="stable")
        timestamps = timestamps[order]
        samples = samples[order]
    out = empty(timestamps.size, dtype=[("ts", "f8"), *[(label, "f4") for label in labels]])
    out["ts"] = timestamps
    for index, label in enumerate(labels):
        out[label] = samples[:, index]
    return out


def _merge_chunks(items: list[ndarray[Any, Any]]) -> ndarray[Any, Any]:
    dtype = items[0].dtype
    same = [item for item in items if item.dtype == dtype]
    merged = same[0] if len(same) == 1 else concatenate(same)
    if merged.size > 1 and (diff(merged["ts"]) < 0).any():
        merged = merged[argsort(merged["ts"], kind="stable")]
    return merged
