try:
    from ctypes import (
        CFUNCTYPE,
        POINTER,
        byref,
        c_uint16,
        c_void_p,
        cast,
        create_string_buffer,
        sizeof,
    )
    from functools import cache
    from pathlib import Path
    from platform import architecture
    from sys import path as sys_path
    from threading import Event
    from time import monotonic_ns
    from typing import Any

    from numpy import array, fromiter, ndarray, newaxis
    from numpy.ctypeslib import as_array
    from pydantic import Field, PrivateAttr

    from poulet_py import SETTINGS
    from poulet_py.hardware import AcquisitionType, BaseHardware
    from poulet_py.hardware.camera.flir.uvctypes import (
        OEM_UNIT_ID,
        RAD_UNIT_ID,
        SYS_UNIT_ID,
        UVC_FRAME_FORMAT_Y16,
        VS_FMT_GUID_Y16,
        FFCMode,
        Gain,
        RadFluxLinearParams,
        UvcContext,
        UvcDeviceHandle,
        UvcFrame,
        UVCStreamCtrl,
        call_extension_unit,
        check_result,
        libuvc,
        perform_manual_ffc,
        set_extension_unit,
        uvc_get_frame_formats_by_guid,
        uvc_list_devices,
    )

    _IS_WINDOWS: bool = SETTINGS.system == "Windows"

    if _IS_WINDOWS:
        from ctypes import windll
except ImportError as e:
    raise ImportError(
        """
Missing 'camera' module. Install options:
- Dedicated:    pip install poulet_py[camera]
- Module:       pip install poulet_py[hardware]
- Full:         pip install poulet_py[all]
"""
    ) from e


FRAME_TIMEOUT_S = 3.0  # longer than the ~1 s video freeze during an FFC
EMISSIVITY_SCALE = 8192  # Lepton fixed point: 8192 == 1.0
RAD_FLUX_LINEAR_CTRL = (0xBC >> 2) + 1  # same control id for get (0xBC) and set (0xBD)


@cache
def _windows_sdk() -> tuple[Any, Any, Any]:
    """Load the LeptonUVC .NET assemblies (once) and return (CCI, IR16Capture, NewBytesFrameEvent)."""
    folder = "x64" if architecture()[0] == "64bit" else "x86"
    artifacts = Path(__file__).resolve().parents[4] / "artifacts" / "leptonUVC" / folder
    if not artifacts.exists():
        raise FileNotFoundError(f"LeptonUVC dlls not found in {artifacts}")

    if str(artifacts) not in sys_path:
        sys_path.append(str(artifacts))

    try:
        import clr  # noqa: PLC0415

        clr.AddReference("LeptonUVC")
        clr.AddReference("ManagedIR16Filters")
        from IR16Filters import IR16Capture, NewBytesFrameEvent  # noqa: PLC0415
        from Lepton import CCI  # noqa: PLC0415
    except ImportError as e:
        raise RuntimeError("Windows LeptonUVC dependencies are unavailable") from e

    return CCI, IR16Capture, NewBytesFrameEvent


def _com_init() -> bool:
    """Initialize COM on this thread. Returns True if a matching _com_uninit() is required."""
    return windll.ole32.CoInitializeEx(None, 0x2) >= 0  # COINIT_APARTMENTTHREADED


def _com_uninit() -> None:
    windll.ole32.CoUninitialize()


class Lepton(BaseHardware):
    device: int | str = Field(
        default=0,
        description=(
            "Windows: device index or name. "
            "Linux/macOS: index or USB serial number (see get_available_devices)"
        ),
    )
    emissivity: float = Field(
        default=0.95,
        ge=0.01,
        le=1.0,
        description="Scene emissivity used by the Lepton TLinear calculation",
    )
    gain: Gain = Field(default=Gain.HIGH, description="Lepton gain mode (high, low, or auto)")
    ffc_mode: FFCMode = Field(
        default=FFCMode.AUTO, description="Lepton FFC shutter mode (auto, manual, or external)"
    )

    # Windows (CCI + DirectShow)
    _lep: Any = PrivateAttr(default=None)
    _reader: Any = PrivateAttr(default=None)
    _com_initialized: bool = PrivateAttr(default=False)

    # Linux / macOS (libuvc)
    _ctx: Any = PrivateAttr(default=None)
    _dev: Any = PrivateAttr(default=None)
    _devh: Any = PrivateAttr(default=None)
    _stream_ctrl: Any = PrivateAttr(default=None)
    _frame_rate: float | None = PrivateAttr(default=None)

    # Shared
    _callback: Any = PrivateAttr(default=None)
    _width: int = PrivateAttr(default=0)
    _height: int = PrivateAttr(default=0)
    _streaming: bool = PrivateAttr(default=False)
    _direct: bool = PrivateAttr(default=False)  # callback writes straight into the ring buffer
    _frame: ndarray | None = PrivateAttr(default=None)
    _frame_ready: Event = PrivateAttr(default_factory=Event)

    @staticmethod
    def get_available_devices() -> list[dict[str, str | int]]:
        """Windows: [{index, name}]. Linux/macOS: [{index, name, serial}] of PureThermal boards."""
        if _IS_WINDOWS:
            cci = _windows_sdk()[0]
            initialized = _com_init()
            try:
                return [
                    {"index": idx, "name": dev.Name} for idx, dev in enumerate(cci.GetDevices())
                ]
            finally:
                if initialized:
                    _com_uninit()

        ctx = POINTER(UvcContext)()
        check_result(libuvc.uvc_init(byref(ctx), None), "uvc_init")
        try:
            devices = uvc_list_devices(ctx)
            for dev, _ in devices:
                libuvc.uvc_unref_device(dev)
            return [info for _, info in devices]
        finally:
            libuvc.uvc_exit(ctx)

    def info(self) -> dict[str, str | int | float]:
        self._ensure_open()
        res: dict[str, str | int | float] = {"width": self._width, "height": self._height}

        if not _IS_WINDOWS:
            part_number = create_string_buffer(32)
            check_result(call_extension_unit(self._devh, OEM_UNIT_ID, 8, part_number, 32), "part #")
            serial = create_string_buffer(8)
            check_result(call_extension_unit(self._devh, SYS_UNIT_ID, 3, serial, 8), "serial #")

            res["frame_rate"] = self._frame_rate or 0.0
            res["part_number"] = part_number.value.decode(errors="ignore")
            res["serial_number"] = int.from_bytes(serial.raw, "little")

        return res

    def perform_ffc(self) -> None:
        """Trigger a flat-field correction (needed periodically when ffc_mode is 'manual')."""
        self._ensure_open()
        if _IS_WINDOWS:
            self._lep.sys.RunFFCNormalization()
        else:
            perform_manual_ffc(self._devh)

    # ------------------------------------------------------------------ BaseHardware hooks

    def _get_sample_spec(self) -> list[tuple[str, str] | tuple[str, str, tuple[int, ...]]]:
        return [("data", "uint16", (self._height, self._width))]

    def _open(self) -> None:
        # No cleanup here: BaseHardware.open() calls close() -> _close() on any failure
        self._callback = self._make_callback()

        if _IS_WINDOWS:
            self._open_windows()
        else:
            self._open_libuvc()

        self._set_gain()
        self._set_ffc_mode()
        self._set_emissivity()

    def _close(self) -> None:
        self._stop_capture()
        self._callback = None

        if _IS_WINDOWS:
            self._reader = None
            self._lep = None
            if self._com_initialized:
                _com_uninit()
                self._com_initialized = False
            return

        if self._devh:
            libuvc.uvc_close(self._devh)
        if self._dev:
            libuvc.uvc_unref_device(self._dev)
        if self._ctx:
            libuvc.uvc_exit(self._ctx)
        self._devh = self._dev = self._ctx = None

    def _start_capture(self) -> None:
        if self._streaming:
            return

        self._frame_ready.clear()
        self._direct = self.acquisition_type == AcquisitionType.CONTINUOUS

        if _IS_WINDOWS:
            self._reader.RunGraph()
        else:
            result = libuvc.uvc_start_streaming(
                self._devh, byref(self._stream_ctrl), self._callback, None, 0
            )
            check_result(result, "uvc_start_streaming")

        self._streaming = True

    def _stop_capture(self) -> None:
        if not self._streaming:
            return

        self._streaming = False
        self._direct = False

        if _IS_WINDOWS:
            self._reader.StopGraph()
        else:
            libuvc.uvc_stop_streaming(self._devh)

    def _acquire_samples(self) -> tuple[ndarray, ndarray] | None:
        if self._direct:
            # Continuous: the capture callback pushes frames (with an accurate timestamp)
            # straight into the buffer, so this thread only has to idle until stopped.
            self._stop_acquisition_event.wait(0.5)
            return None

        # Finite: hand over the next frame delivered by the callback.
        start: int = monotonic_ns()
        if not self._frame_ready.wait(FRAME_TIMEOUT_S):
            return None
        end = monotonic_ns()

        self._frame_ready.clear()

        if self._frame is None:
            return

        return array([(start + end) // 2]), self._frame[newaxis, ...]

    def _on_raw_frame(self, raw: ndarray, timestamp: int) -> None:
        if self._direct:
            self._samples_to_buffer(raw, timestamp)
        else:
            self._frame = raw
            self._frame_ready.set()

    def _make_callback(self) -> Any:
        if _IS_WINDOWS:
            new_frame_event = _windows_sdk()[2]

            def _on_frame(array: Any, width: int, height: int) -> None:
                ts = monotonic_ns()
                raw = fromiter(array, dtype="uint16", count=width * height).reshape(height, width)
                self._on_raw_frame(raw, ts)

            return new_frame_event(_on_frame)

        def _on_frame(frame: Any, _userptr: Any) -> None:
            ts = monotonic_ns()
            if not frame:
                return

            contents = frame.contents
            width = int(contents.width)
            height = int(contents.height)
            if contents.data_bytes != width * height * 2:
                return

            data = cast(contents.data, POINTER(c_uint16))
            # libuvc reuses its buffer after the callback returns, so copy
            raw = as_array(data, shape=(height, width)).copy()
            self._on_raw_frame(raw, ts)

        return CFUNCTYPE(None, POINTER(UvcFrame), c_void_p)(_on_frame)

    def _open_windows(self) -> None:
        cci, capture_cls, _ = _windows_sdk()
        self._com_initialized = _com_init()

        devices = list(cci.GetDevices())
        if isinstance(self.device, int):
            if not 0 <= self.device < len(devices):
                raise RuntimeError(
                    f"Device index {self.device} out of range ({len(devices)} found)"
                )
            device = devices[self.device]
        else:
            device = next((d for d in devices if d.Name == self.device), None)
            if device is None:
                raise RuntimeError(f"Device '{self.device}' not found")

        self._lep = device.Open()
        self._reader = capture_cls()
        self._reader.SetupGraphWithBytesCallback(self._callback)

        # The frame size is only known once a frame arrives: run the graph briefly to learn it.
        self._frame_ready.clear()
        self._reader.RunGraph()
        try:
            if not self._frame_ready.wait(FRAME_TIMEOUT_S * 2):
                raise RuntimeError("No frame received from the camera")
        finally:
            self._reader.StopGraph()

        self._height, self._width = self._frame.shape

    def _open_libuvc(self) -> None:
        self._ctx = POINTER(UvcContext)()
        check_result(libuvc.uvc_init(byref(self._ctx), None), "uvc_init")

        # keep the selected device, release the references of all the others
        for dev, info in uvc_list_devices(self._ctx):
            wanted = info["index"] if isinstance(self.device, int) else info["serial"]
            if self._dev is None and wanted == self.device:
                self._dev = dev
            else:
                libuvc.uvc_unref_device(dev)

        if self._dev is None:
            raise RuntimeError(f"PureThermal device {self.device!r} not found")

        self._devh = POINTER(UvcDeviceHandle)()
        check_result(libuvc.uvc_open(self._dev, byref(self._devh)), "uvc_open")

        formats = uvc_get_frame_formats_by_guid(self._devh, VS_FMT_GUID_Y16)
        if not formats:
            raise RuntimeError("PureThermal device does not expose a Y16 format")

        fmt = formats[0]
        if fmt.dwDefaultFrameInterval <= 0:
            raise RuntimeError("PureThermal returned an invalid frame interval")

        self._width = int(fmt.wWidth)
        self._height = int(fmt.wHeight)
        self._frame_rate = 1e7 / float(fmt.dwDefaultFrameInterval)

        self._stream_ctrl = UVCStreamCtrl()
        result = libuvc.uvc_get_stream_ctrl_format_size(
            self._devh,
            byref(self._stream_ctrl),
            UVC_FRAME_FORMAT_Y16,
            self._width,
            self._height,
            round(self._frame_rate),
        )
        check_result(result, "Y16 stream negotiation")

    def _set_gain(self) -> None:
        if _IS_WINDOWS:
            cci = _windows_sdk()[0]
            self._lep.sys.SetGainMode(getattr(cci.Sys.GainMode, self.gain.name))
            self._lep.sys.RunFFCNormalization()
            return

        self.gain.set_gain(self._devh)  # also runs an FFC

    def _set_ffc_mode(self) -> None:
        if _IS_WINDOWS:
            cci = _windows_sdk()[0]
            shutter = self._lep.sys.GetFfcShutterModeObj()
            shutter.shutterMode = getattr(cci.Sys.FfcShutterMode, self.ffc_mode.name)
            self._lep.sys.SetFfcShutterModeObj(shutter)
            return

        self.ffc_mode.set_mode(self._devh)

    def _set_emissivity(self) -> None:
        value = round(self.emissivity * EMISSIVITY_SCALE)

        if _IS_WINDOWS:
            rad = self._lep.rad
            params = rad.GetFluxLinearParams()
            field = "sceneEmissivity" if hasattr(params, "sceneEmissivity") else "SceneEmissivity"
            setattr(params, field, value)
            rad.SetFluxLinearParams(params)
            return

        params = RadFluxLinearParams()
        result = call_extension_unit(
            self._devh, RAD_UNIT_ID, RAD_FLUX_LINEAR_CTRL, byref(params), sizeof(params)
        )
        check_result(result, "Reading radiometry parameters")

        params.sceneEmissivity = value
        result = set_extension_unit(
            self._devh, RAD_UNIT_ID, RAD_FLUX_LINEAR_CTRL, byref(params), sizeof(params)
        )
        check_result(result, f"Setting emissivity to {self.emissivity}")
