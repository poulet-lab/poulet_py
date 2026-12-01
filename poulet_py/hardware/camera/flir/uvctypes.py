from ctypes import (
    POINTER,
    Structure,
    byref,
    c_bool,
    c_char,
    c_char_p,
    c_int,
    c_long,
    c_size_t,
    c_ubyte,
    c_uint,
    c_uint8,
    c_uint16,
    c_uint32,
    c_ulong,
    c_void_p,
    cast,
    cdll,
    sizeof,
)
from enum import IntEnum
from platform import system
from typing import Any

# ---------------------------------------------------------------------------- libuvc loading


class _MissingLibuvc:
    """Stand-in used when libuvc cannot be loaded (e.g. Windows, which uses the LeptonUVC SDK).

    Importing this module always works; the error is raised on first use of libuvc.
    """

    def __init__(self, error: OSError) -> None:
        self._error = error

    def __getattr__(self, name: str) -> Any:
        raise OSError(f"libuvc is unavailable ({self._error})") from self._error


def _load_libuvc() -> Any:
    name = {"Darwin": "libuvc.dylib", "Linux": "libuvc.so"}.get(system(), "libuvc")
    try:
        lib = cdll.LoadLibrary(name)
    except OSError as e:
        return _MissingLibuvc(e)

    lib.uvc_get_format_descs.restype = POINTER(UvcFormatDesc)
    return lib


# ---------------------------------------------------------------------------- libuvc structs


class UvcContext(Structure):
    _fields_ = [
        ("usb_ctx", c_void_p),
        ("own_usb_ctx", c_uint8),
        ("open_devices", c_void_p),
        ("handler_thread", c_ulong),
        ("kill_handler_thread", c_int),
    ]


class UvcDevice(Structure):
    _fields_ = [
        ("ctx", POINTER(UvcContext)),
        ("ref", c_int),
        ("usb_dev", c_void_p),
    ]


class UVCStreamCtrl(Structure):
    _fields_ = [
        ("bmHint", c_uint16),
        ("bFormatIndex", c_uint8),
        ("bFrameIndex", c_uint8),
        ("dwFrameInterval", c_uint32),
        ("wKeyFrameRate", c_uint16),
        ("wPFrameRate", c_uint16),
        ("wCompQuality", c_uint16),
        ("wCompWindowSize", c_uint16),
        ("wDelay", c_uint16),
        ("dwMaxVideoFrameSize", c_uint32),
        ("dwMaxPayloadTransferSize", c_uint32),
        ("dwClockFrequency", c_uint32),
        ("bmFramingInfo", c_uint8),
        ("bPreferredVersion", c_uint8),
        ("bMinVersion", c_uint8),
        ("bMaxVersion", c_uint8),
        ("bInterfaceNumber", c_uint8),
    ]


class UvcFormatDesc(Structure):
    pass


class UvcFrameDesc(Structure):
    pass


UvcFrameDesc._fields_ = [
    ("parent", POINTER(UvcFormatDesc)),
    ("prev", POINTER(UvcFrameDesc)),
    ("next", POINTER(UvcFrameDesc)),
    ("bDescriptorSubtype", c_uint),
    ("bFrameIndex", c_uint8),
    ("bmCapabilities", c_uint8),
    ("wWidth", c_uint16),
    ("wHeight", c_uint16),
    ("dwMinBitRate", c_uint32),
    ("dwMaxBitRate", c_uint32),
    ("dwMaxVideoFrameBufferSize", c_uint32),
    ("dwDefaultFrameInterval", c_uint32),  # 100 ns units
    ("dwMinFrameInterval", c_uint32),
    ("dwMaxFrameInterval", c_uint32),
    ("dwFrameIntervalStep", c_uint32),
    ("bFrameIntervalType", c_uint8),
    ("dwBytesPerLine", c_uint32),
    ("intervals", POINTER(c_uint32)),
]

UvcFormatDesc._fields_ = [
    ("parent", c_void_p),
    ("prev", POINTER(UvcFormatDesc)),
    ("next", POINTER(UvcFormatDesc)),
    ("bDescriptorSubtype", c_uint),
    ("bFormatIndex", c_uint8),
    ("bNumFrameDescriptors", c_uint8),
    ("guidFormat", c_char * 16),
    ("bBitsPerPixel", c_uint8),
    ("bDefaultFrameIndex", c_uint8),
    ("bAspectRatioX", c_uint8),
    ("bAspectRatioY", c_uint8),
    ("bmInterlaceFlags", c_uint8),
    ("bCopyProtect", c_uint8),
    ("bVariableSize", c_uint8),
    ("frame_descs", POINTER(UvcFrameDesc)),
]


class TimeVal(Structure):
    _fields_ = [("tv_sec", c_long), ("tv_usec", c_long)]


class UvcFrame(Structure):
    _fields_ = [
        ("data", POINTER(c_uint8)),
        ("data_bytes", c_size_t),
        ("width", c_uint32),
        ("height", c_uint32),
        ("frame_format", c_uint),
        ("step", c_size_t),
        ("sequence", c_uint32),
        ("capture_time", TimeVal),
        ("source", POINTER(UvcDevice)),
        ("library_owns_data", c_uint8),
    ]


class UvcDeviceHandle(Structure):
    _fields_ = [
        ("dev", POINTER(UvcDevice)),
        ("prev", c_void_p),
        ("next", c_void_p),
        ("usb_devh", c_void_p),
        ("info", c_void_p),
        ("status_xfer", c_void_p),
        ("status_buf", c_ubyte * 32),
        ("status_cb", c_void_p),
        ("status_user_ptr", c_void_p),
        ("button_cb", c_void_p),
        ("button_user_ptr", c_void_p),
        ("streams", c_void_p),
        ("is_isight", c_ubyte),
    ]


class UvcDeviceDescriptor(Structure):
    _fields_ = [
        ("idVendor", c_uint16),
        ("idProduct", c_uint16),
        ("bcdUVC", c_uint16),
        ("serialNumber", c_char_p),
        ("manufacturer", c_char_p),
        ("product", c_char_p),
    ]


# ---------------------------------------------------------------------------- Lepton structs


class LepSysShutterMode(Structure):
    """LEP_SYS_FFC_SHUTTER_MODE_OBJ_T (32 bytes)."""

    _fields_ = [
        ("shutterMode", c_uint32),
        ("tempLockoutState", c_uint32),
        ("videoFreezeDuringFFC", c_uint32),
        ("ffcDesired", c_uint32),
        ("elapsedTimeSinceLastFfc", c_uint32),  # ms
        ("desiredFfcPeriod", c_uint32),  # ms
        ("explicitCmdToOpen", c_bool),
        ("desiredFfcTempDelta", c_uint16),  # Kelvin x100
        ("imminentDelay", c_uint16),  # frame counts
    ]


class RadFluxLinearParams(Structure):
    """Lepton RAD Flux Linear Parameters (eight 16-bit words)."""

    _fields_ = [
        ("sceneEmissivity", c_uint16),  # 8192 == 1.0
        ("TBkgK", c_uint16),
        ("tauWindow", c_uint16),
        ("TWindowK", c_uint16),
        ("tauAtm", c_uint16),
        ("TAtmK", c_uint16),
        ("reflWindow", c_uint16),
        ("TReflK", c_uint16),
    ]


# ---------------------------------------------------------------------------- constants

PT_USB_VID = 0x1E4E
PT_USB_PID = 0x0100

OEM_UNIT_ID = 4
RAD_UNIT_ID = 5
SYS_UNIT_ID = 6

UVC_FRAME_FORMAT_Y16 = 13

# Only the first four bytes (the FourCC) are compared, see uvc_get_frame_formats_by_guid
VS_FMT_GUID_Y16 = b"Y16 \x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"

# Lepton SDK command id -> UVC extension control id, formula from Kurt Kiefer
SYS_SHUTTER_MODE_SET_CTRL = (0x3D >> 2) + 1
SYS_GAIN_MODE_SET_CTRL = (0x49 >> 2) + 1
SYS_RUN_FFC_CTRL = (0x42 >> 2) + 1

libuvc = _load_libuvc()


# ---------------------------------------------------------------------------- helpers


def check_result(result: int, what: str) -> None:
    """Raise if a libuvc call returned a negative error code."""
    if result < 0:
        raise RuntimeError(f"{what} failed: {result}")


def call_extension_unit(devh: Any, unit: int, control: int, data: Any, size: int) -> int:
    """Read (GET_CUR) a control from a Lepton extension unit."""
    return libuvc.uvc_get_ctrl(devh, unit, control, data, size, 0x81)


def set_extension_unit(devh: Any, unit: int, control: int, data: Any, size: int) -> int:
    """Write (SET_CUR) a control to a Lepton extension unit."""
    return libuvc.uvc_set_ctrl(devh, unit, control, data, size, 0x81)


def uvc_list_devices(
    ctx: Any, vid: int = PT_USB_VID, pid: int = PT_USB_PID
) -> list[tuple[Any, dict[str, str | int]]]:
    """List the UVC devices matching vid/pid as (device pointer, info) pairs.

    Each returned device holds its own reference: the caller must pass every pointer it does
    not keep to libuvc.uvc_unref_device (and the one it keeps when it is done with it).
    """
    dev_list = POINTER(POINTER(UvcDevice))()
    check_result(libuvc.uvc_get_device_list(ctx, byref(dev_list)), "uvc_get_device_list")

    found: list[tuple[Any, dict[str, str | int]]] = []
    try:
        i = 0
        while dev_list[i]:
            dev = dev_list[i]
            i += 1

            desc = POINTER(UvcDeviceDescriptor)()
            if libuvc.uvc_get_device_descriptor(dev, byref(desc)) < 0:
                continue

            try:
                d = desc.contents
                if d.idVendor != vid or d.idProduct != pid:
                    continue

                info: dict[str, str | int] = {
                    "index": len(found),
                    "name": (d.product or b"").decode(errors="ignore"),
                    "serial": (d.serialNumber or b"").decode(errors="ignore"),
                }
            finally:
                libuvc.uvc_free_device_descriptor(desc)

            libuvc.uvc_ref_device(dev)
            # copy the pointer value: `dev` itself points into the list freed below
            found.append((cast(dev, POINTER(UvcDevice)), info))
    finally:
        libuvc.uvc_free_device_list(dev_list, 1)

    return found


def uvc_iter_formats(devh: Any) -> Any:
    p_format_desc = libuvc.uvc_get_format_descs(devh)
    while p_format_desc:
        yield p_format_desc.contents
        p_format_desc = p_format_desc.contents.next


def uvc_iter_frames_for_format(format_desc: UvcFormatDesc) -> Any:
    p_frame_desc = format_desc.frame_descs
    while p_frame_desc:
        yield p_frame_desc.contents
        p_frame_desc = p_frame_desc.contents.next


def uvc_get_frame_formats_by_guid(devh: Any, vs_fmt_guid: bytes) -> list[UvcFrameDesc]:
    for format_desc in uvc_iter_formats(devh):
        if vs_fmt_guid[0:4] == format_desc.guidFormat[0:4]:
            return list(uvc_iter_frames_for_format(format_desc))
    return []


def perform_manual_ffc(devh: Any) -> None:
    data = c_uint8(0)
    result = set_extension_unit(devh, SYS_UNIT_ID, SYS_RUN_FFC_CTRL, byref(data), sizeof(data))
    check_result(result, "Run FFC")


class Gain(IntEnum):
    HIGH = 0
    LOW = 1
    AUTO = 2

    def set_gain(self, devh: Any) -> None:
        """Set the gain mode, then run an FFC as recommended after a gain change."""
        mode = c_uint32(self.value)  # LEP_SYS_GAIN_MODE_E is 32 bit
        result = set_extension_unit(devh, SYS_UNIT_ID, SYS_GAIN_MODE_SET_CTRL, byref(mode), 4)
        check_result(result, f"Set gain {self.name}")
        perform_manual_ffc(devh)


class FFCMode(IntEnum):
    MANUAL = 0
    AUTO = 1
    EXTERNAL = 2

    def set_mode(self, devh: Any) -> None:
        shutter = LepSysShutterMode(
            shutterMode=self.value,
            tempLockoutState=0,
            videoFreezeDuringFFC=1,
            ffcDesired=0,
            elapsedTimeSinceLastFfc=0,
            desiredFfcPeriod=180000,
            explicitCmdToOpen=True,
            desiredFfcTempDelta=0,
            imminentDelay=150,
        )
        result = set_extension_unit(
            devh, SYS_UNIT_ID, SYS_SHUTTER_MODE_SET_CTRL, byref(shutter), sizeof(shutter)
        )
        check_result(result, f"Set FFC mode {self.name}")
