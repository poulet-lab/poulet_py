"""Live image viewer. Each ``add_data`` value is one camera or array.

Accepted shapes are ``(H, W)``, ``(H, W, C)``, ``(T, H, W)`` and
``(T, H, W, C)``, with ``C`` in 1, 3 or 4. ``fps is None`` shows the
newest frame. A set ``fps`` plays the buffered frames at that rate.
"""

try:
    from collections import deque
    from math import ceil, sqrt
    from time import monotonic
    from typing import Any, Literal, NamedTuple

    from dearpygui.dearpygui import (
        add_image_series,
        add_plot,
        add_plot_axis,
        add_raw_texture,
        add_texture_registry,
        configure_item,
        delete_item,
        get_item_rect_size,
        mvFormat_Float_rgba,
        mvXAxis,
        mvYAxis,
        set_axis_limits,
        set_axis_limits_auto,
        set_value,
    )
    from numpy import (
        array,
        asarray,
        clip,
        copyto,
        fmax,
        fmin,
        iinfo,
        isfinite,
        nan,
        nan_to_num,
        ndarray,
        ones,
    )
    from numpy import dtype as np_dtype
    from pydantic import Field, PrivateAttr, field_validator

    from poulet_py.utils.visualizers.common import (
        _CHANNELS,
        _LOCK_FRAMES,
        _STATS_PERIOD,
        BaseVisualizer,
    )
except ImportError as e:
    raise ImportError("""
Missing 'vis' module. Install options:
- Dedicated:    pip install poulet_py[vis]
- Module:       pip install poulet_py[utils]
- Full:         pip install poulet_py[all]
""") from e


_IMAGE_NDIM = 2
_STACK_NDIM = 3
_VIDEO_NDIM = 4
_RGBA_PLANES = 4
_FLOAT32_BYTES = 4
_RANGE_RELAX = 0.05
_AXIS_CHROME_X = 62.0
_BARE_CHROME_X = 14.0
_AXIS_CHROME_Y = 56.0
_BARE_CHROME_Y = 40.0
_FIT_MARGIN = 1.03
_MIN_PLOT_SPAN = 1.0


class _Clip(NamedTuple):
    """One queued entry.

    ``frames`` is ``(T, H, W, C)``. ``step`` is the pixel stride already
    applied, so axis coordinates stay in the original image.
    """

    frames: ndarray[Any, Any]
    step: int


def _dtype_range(value_dtype: np_dtype[Any]) -> tuple[float, float]:
    """Default display range: integers 0..max, floats and bool 0..1.

    Parameters
    ----------
    value_dtype : dtype
        NumPy dtype of one frame.
    """
    if value_dtype.kind in "iu":
        return 0.0, float(iinfo(value_dtype).max)
    return 0.0, 1.0


def _to_texture(
    frame: ndarray[Any, Any],
    rgb: ndarray[Any, Any],
    low: float,
    high: float,
) -> None:
    """Scale ``frame`` into ``rgb`` as float32 in ``[0, 1]``.

    Parameters
    ----------
    frame : ndarray
        ``(H, W, 1)`` or ``(H, W, 3)``. Non-finite float pixels become black.
    rgb : ndarray
        ``(H, W, 3)`` view. The write is in place.
    low : float
        Value mapped to black.
    high : float
        Value mapped to white.
    """
    copyto(rgb, frame, casting="unsafe")
    if low != 0.0:
        rgb -= low
    rgb *= 1.0 / (high - low) if high > low else 0.0
    if frame.dtype.kind == "f":
        nan_to_num(rgb, copy=False, nan=0.0)
    clip(rgb, 0.0, 1.0, out=rgb)


def _relax_range(
    current: tuple[float, float] | None,
    low: float,
    high: float,
) -> tuple[float, float]:
    """Widen at once when the frame exceeds the range, otherwise ease toward it."""
    if current is None:
        return (low, high)
    previous_low, previous_high = current
    if low >= previous_low:
        low = previous_low + _RANGE_RELAX * (low - previous_low)
    if high <= previous_high:
        high = previous_high + _RANGE_RELAX * (high - previous_high)
    return (low, high)


def _as_video(name: str, image: ndarray[Any, Any]) -> ndarray[Any, Any]:
    """Reshape ``(H, W)``, ``(H, W, C)``, ``(T, H, W)`` or ``(T, H, W, C)``."""
    if image.ndim == _IMAGE_NDIM:
        return image[None, :, :, None]
    if image.ndim == _STACK_NDIM:
        if image.shape[-1] in _CHANNELS:
            return image[None]
        return image[..., None]
    if image.ndim != _VIDEO_NDIM:
        raise ValueError(
            f"{name!r}: expected (H, W), (H, W, C), (T, H, W) or (T, H, W, C), "
            f"got shape {image.shape}"
        )
    return image


def _copy_strided(
    image: ndarray[Any, Any],
    height: int,
    width: int,
    max_pixels: int,
) -> _Clip:
    """Copy ``image``, striding it so the frame stays within ``max_pixels``."""
    step = max(1, ceil(sqrt((height * width) / max_pixels)))
    if image.dtype.kind == "f" and image.dtype.itemsize > _FLOAT32_BYTES:
        out_dtype = "float32"
    else:
        out_dtype = image.dtype
    copied = array(image[:, ::step, ::step, :], dtype=out_dtype, order="C")
    if copied.dtype.kind == "f":
        missing = ~isfinite(copied)
        if missing.any():
            copied[missing] = nan
    return _Clip(copied, step)


class _Panel:
    """One video panel: its texture, view, and title. Render process only."""

    def __init__(self, name: str, parent: Any, registry: Any, cfg: "Viewer") -> None:
        self.name = name
        self.cfg = cfg
        self._registry = registry
        self.static = not cfg.interactive
        limit = 1 if cfg.fps is None else cfg.backlog
        self._pending: deque[tuple[ndarray[Any, Any], int]] = deque(maxlen=limit)
        self._idle = True
        self._next_t = 0.0
        self._geom: tuple[int, int, int] | None = None
        self._buf: ndarray[Any, Any] | None = None
        self._rgb: ndarray[Any, Any] | None = None
        self._texture: Any = None
        self._series: Any = None
        self._range: tuple[float, float] | None = None
        self._need_fit = True
        self._release = 0
        self._last_size: tuple[float, float] = (0.0, 0.0)
        self._label = name
        self._count = 0
        self._fps = 0.0
        self._t0 = monotonic()

        self.plot = add_plot(
            label=name,
            parent=parent,
            width=-1,
            height=-1,
            no_inputs=self.static,
            equal_aspects=True,
        )
        decor = {
            "no_gridlines": True,
            "no_tick_labels": not cfg.show_axes,
            "no_tick_marks": not cfg.show_axes,
        }
        self._x_axis = add_plot_axis(mvXAxis, parent=self.plot, **decor)
        self._y_axis = add_plot_axis(mvYAxis, parent=self.plot, invert=True, **decor)

    def feed(self, clip: _Clip) -> None:
        """Queue frames from one packet. Live mode keeps only the newest.

        Parameters
        ----------
        clip : _Clip
            Frames already checked by ``add_data``, plus the stride used
            when the image was larger than ``max_pixels``.
        """
        frames = clip.frames[-1:] if self.cfg.fps is None else clip.frames
        for frame in frames:
            self._pending.append((frame, clip.step))

    def catch_up(self) -> None:
        """After a pause, drop the backlog and keep the newest frame."""
        while len(self._pending) > 1:
            self._pending.popleft()
        self._idle = True

    def update(self, now: float) -> None:
        """Upload the frame that is due.

        Parameters
        ----------
        now : float
            Shared frame clock, in seconds. Live mode shows the newest
            frame. Paced mode shows the last frame whose deadline has
            passed, and restarts the clock after a gap.
        """
        if not self._pending:
            self._idle = True
            return
        fps = self.cfg.fps
        if fps is None:
            item = self._pending.pop()
            self._pending.clear()
            self._show(*item)
            return
        if self._idle:
            self._next_t = now
            self._idle = False
        due: tuple[ndarray[Any, Any], int] | None = None
        while self._pending and self._next_t <= now:
            due = self._pending.popleft()
            self._next_t += 1.0 / fps
        if due is None:
            return
        self._show(*due)

    def tick(self, now: float) -> None:
        """Update the title, fit the view once it has a size, and release locked axes."""
        self._update_label(now)
        size = get_item_rect_size(self.plot)
        width, height = float(size[0]), float(size[1])
        if self.static and (width, height) != self._last_size:
            self._need_fit = True
        self._last_size = (width, height)
        if self._need_fit and self._geom is not None and width > 1 and height > 1:
            self._apply_fit((width, height))
        if self._release > 0:
            self._release -= 1
            if self._release == 0:
                set_axis_limits_auto(self._x_axis)
                set_axis_limits_auto(self._y_axis)

    def reset_view(self) -> None:
        """Show the whole frame again, applied on the next tick."""
        self._need_fit = True

    def _apply_fit(self, size: tuple[float, float]) -> None:
        """Lock both axes to the largest view that shows the whole frame.

        The inner plot area is estimated from the item rectangle. ImPlot's
        equal-aspect constraint absorbs the remaining error, and a small
        margin keeps the frame off the border of that estimate.
        """
        geom = self._geom
        if geom is None:
            return
        frame_h, frame_w, step = geom
        full_w = float(frame_w * step)
        full_h = float(frame_h * step)
        chrome_x = _AXIS_CHROME_X if self.cfg.show_axes else _BARE_CHROME_X
        chrome_y = _AXIS_CHROME_Y if self.cfg.show_axes else _BARE_CHROME_Y
        plot_w = max(size[0] - chrome_x, _MIN_PLOT_SPAN)
        plot_h = max(size[1] - chrome_y, _MIN_PLOT_SPAN)
        units_per_px = _FIT_MARGIN * max(full_w / plot_w, full_h / plot_h)
        span_x = plot_w * units_per_px
        span_y = plot_h * units_per_px
        set_axis_limits(self._x_axis, (full_w - span_x) / 2, (full_w + span_x) / 2)
        set_axis_limits(self._y_axis, (full_h - span_y) / 2, (full_h + span_y) / 2)
        self._release = 0 if self.static else _LOCK_FRAMES
        self._need_fit = False

    def _show(self, frame: ndarray[Any, Any], step: int) -> None:
        if frame.shape[2] == _RGBA_PLANES:
            frame = frame[..., :3]
        height, width, _channels = frame.shape
        if self._geom != (height, width, step):
            self._rebuild(height, width, step)
        low, high = self._value_range(frame)
        rgb = self._rgb
        texture = self._texture
        buf = self._buf
        if rgb is None or texture is None or buf is None:
            raise RuntimeError("Viewer panel has no texture")
        _to_texture(frame, rgb, low, high)
        set_value(texture, buf)
        self._count += 1

    def _rebuild(self, height: int, width: int, step: int) -> None:
        """Replace the texture and image series when the frame size changes."""
        old_series, old_texture = self._series, self._texture
        self._geom = (height, width, step)
        self._buf = ones(height * width * _RGBA_PLANES, dtype="float32")
        self._rgb = self._buf.reshape(height, width, _RGBA_PLANES)[..., :3]
        self._texture = add_raw_texture(
            width,
            height,
            self._buf,
            format=mvFormat_Float_rgba,
            parent=self._registry,
        )
        self._series = add_image_series(
            self._texture,
            (0.0, 0.0),
            (float(width * step), float(height * step)),
            parent=self._y_axis,
        )
        if old_series is not None:
            delete_item(old_series)
        if old_texture is not None:
            delete_item(old_texture)
        self.reset_view()

    def _value_range(self, frame: ndarray[Any, Any]) -> tuple[float, float]:
        chosen = self.cfg.value_range
        if chosen is None:
            return _dtype_range(frame.dtype)
        if isinstance(chosen, tuple):
            low, high = chosen
            return (float(low), float(high))
        low = float(fmin.reduce(frame, axis=None))
        high = float(fmax.reduce(frame, axis=None))
        if not (isfinite(low) and isfinite(high)):
            return self._range or (0.0, 1.0)
        self._range = _relax_range(self._range, low, high)
        return self._range

    def _update_label(self, now: float) -> None:
        """Title text is ``name  WxH  xx.x fps``, measured over about half a second."""
        if now - self._t0 >= _STATS_PERIOD:
            self._fps = self._count / (now - self._t0)
            self._count = 0
            self._t0 = now
        text = self.name
        if self.cfg.show_stats and self._geom is not None:
            height, width, step = self._geom
            text = f"{self.name}  {width * step}x{height * step}  {self._fps:.1f} fps"
        if text != self._label:
            self._label = text
            configure_item(self.plot, label=text)


class Viewer(BaseVisualizer[dict[str, _Clip]]):
    """Live frames, one panel per name in the ``add_data`` mapping.

    ``fps is None`` always shows the newest frame. Setting ``fps`` plays
    queued frames at that rate, dropping the oldest when ``backlog`` is
    full. ``link_axes`` defaults to True and links x and y across panels.
    ``legend`` is part of the shared window settings and is unused,
    because a panel is a single image.
    """

    title: str = Field(default="Viewer")

    fps: float | None = Field(
        default=None,
        gt=0,
        description="None shows the newest frame. A number plays frames at that rate.",
    )
    backlog: int = Field(
        default=300,
        ge=1,
        description="Frames buffered per panel in paced mode. The oldest is dropped.",
    )
    value_range: tuple[float, float] | Literal["auto"] | None = Field(
        default=None,
        description=(
            "Intensity mapped to black..white. None uses the dtype, "
            "(lo, hi) is fixed, and 'auto' stretches contrast."
        ),
    )
    max_pixels: int = Field(
        default=2_500_000,
        ge=64,
        description="Larger frames are strided down by an integer factor",
    )
    queue_size: int = Field(
        default=32,
        gt=0,
        description="Packets in the internal queue. The oldest is dropped when full.",
    )

    _registry: Any = PrivateAttr(default=None)

    @field_validator("value_range")
    @classmethod
    def _check_value_range(
        cls,
        value: tuple[float, float] | Literal["auto"] | None,
    ) -> tuple[float, float] | Literal["auto"] | None:
        """Reject a fixed range that does not run from low to high."""
        if isinstance(value, tuple) and not value[0] < value[1]:
            raise ValueError("value_range must be (lo, hi) with lo < hi")
        return value

    def _prepare_packet(self, data: dict[str, ndarray[Any, Any]]) -> dict[str, _Clip] | None:
        """Normalize arrays in the caller so a bad shape raises there."""
        packet: dict[str, _Clip] = {}
        for name, values in data.items():
            clip = self._normalize(name, values)
            if clip is not None:
                packet[name] = clip
        if not packet:
            return None
        return packet

    def _normalize(self, name: str, values: Any) -> _Clip | None:
        """Return frames as a C-contiguous ``(T, H, W, C)`` array. Always copies."""
        image = _as_video(name, asarray(values))
        count, height, width, channels = image.shape
        if channels not in _CHANNELS:
            raise ValueError(f"{name!r}: channel axis must have 1, 3 or 4 entries, got {channels}")
        if image.dtype.kind not in "biuf":
            raise ValueError(f"{name!r}: unsupported dtype {image.dtype}")
        if count == 0 or height == 0 or width == 0:
            return None
        return _copy_strided(image, height, width, self.max_pixels)

    def _create_extras(self) -> None:
        self._registry = add_texture_registry()

    def _release_widgets(self) -> None:
        super()._release_widgets()
        self._registry = None

    def _add_panel(self, name: str) -> bool:
        if not self._reserve_panel(name):
            return False
        subplots = self._ensure_subplots(
            len(self._panels) + 1,
            link_x=self.link_axes,
            link_y=self.link_axes,
        )
        self._panels[name] = _Panel(name, subplots, self._registry, self)
        return True

    def _drain_queue(self) -> dict[str, list[_Clip]]:
        grouped: dict[str, list[_Clip]] = {}
        for packet in self._iter_ready_packets():
            for key, entry in packet.items():
                grouped.setdefault(key, []).append(entry)
        return grouped

    def _ensure_panels(self, data: dict[str, list[_Clip]]) -> None:
        for key in data:
            if key not in self._panels and key not in self._rejected:
                self._add_panel(key)

    def _ingest(self, data: dict[str, list[_Clip]]) -> None:
        for key, clips in data.items():
            panel = self._panels.get(key)
            if isinstance(panel, _Panel):
                for entry in clips:
                    panel.feed(entry)

    def _on_resume(self) -> None:
        for panel in self._panels.values():
            if isinstance(panel, _Panel):
                panel.catch_up()
