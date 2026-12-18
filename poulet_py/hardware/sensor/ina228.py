"""INA228 bus-voltage monitor."""

try:
    from enum import IntEnum
    from importlib import import_module
    from time import monotonic_ns
    from typing import Any

    import adafruit_ina228
    from numpy import array, dtype, ndarray
    from pydantic import Field, PrivateAttr

    from poulet_py import LOGGER, precise_sleep
    from poulet_py.hardware import SAMPLE_SPEC, AcquisitionType, BaseHardware
except ImportError as error:
    raise ImportError(
        """
Missing INA228 I2C library (adafruit-circuitpython-ina228). Install options:
- Dedicated:    pip install poulet_py[sources]
- Module:       pip install poulet_py[io]
- Full:         pip install poulet_py[all]
"""
    ) from error

_MAX_READ_ERRORS = 10

__all__ = ["INA228", "AveragingCount", "ConversionTime", "Mode"]


class Mode(IntEnum):
    """INA228 ADC mode.

    Members match ``adafruit_ina228.Mode``. ``CONT_BUS`` is the chip
    default used here. ``CONTINUOUS`` is the datasheet alias for
    temperature, bus, and shunt together, not the acquisition thread.
    """

    SHUTDOWN = adafruit_ina228.Mode.SHUTDOWN
    TRIG_BUS = adafruit_ina228.Mode.TRIG_BUS
    TRIG_SHUNT = adafruit_ina228.Mode.TRIG_SHUNT
    TRIG_BUS_SHUNT = adafruit_ina228.Mode.TRIG_BUS_SHUNT
    TRIG_TEMP = adafruit_ina228.Mode.TRIG_TEMP
    TRIG_TEMP_BUS = adafruit_ina228.Mode.TRIG_TEMP_BUS
    TRIG_TEMP_SHUNT = adafruit_ina228.Mode.TRIG_TEMP_SHUNT
    TRIG_TEMP_BUS_SHUNT = adafruit_ina228.Mode.TRIG_TEMP_BUS_SHUNT
    CONT_BUS = adafruit_ina228.Mode.CONT_BUS
    CONT_SHUNT = adafruit_ina228.Mode.CONT_SHUNT
    CONT_BUS_SHUNT = adafruit_ina228.Mode.CONT_BUS_SHUNT
    CONT_TEMP = adafruit_ina228.Mode.CONT_TEMP
    CONT_TEMP_BUS = adafruit_ina228.Mode.CONT_TEMP_BUS
    CONT_TEMP_SHUNT = adafruit_ina228.Mode.CONT_TEMP_SHUNT
    CONT_TEMP_BUS_SHUNT = adafruit_ina228.Mode.CONT_TEMP_BUS_SHUNT
    TRIGGERED = TRIG_TEMP_BUS_SHUNT
    CONTINUOUS = CONT_TEMP_BUS_SHUNT


class ConversionTime(IntEnum):
    """INA228 conversion time. Members match ``adafruit_ina228.ConversionTime``."""

    TIME_50_US = adafruit_ina228.ConversionTime.TIME_50_US
    TIME_84_US = adafruit_ina228.ConversionTime.TIME_84_US
    TIME_150_US = adafruit_ina228.ConversionTime.TIME_150_US
    TIME_280_US = adafruit_ina228.ConversionTime.TIME_280_US
    TIME_540_US = adafruit_ina228.ConversionTime.TIME_540_US
    TIME_1052_US = adafruit_ina228.ConversionTime.TIME_1052_US
    TIME_2074_US = adafruit_ina228.ConversionTime.TIME_2074_US
    TIME_4120_US = adafruit_ina228.ConversionTime.TIME_4120_US


class AveragingCount(IntEnum):
    """INA228 averaging count. Members match ``adafruit_ina228.AveragingCount``."""

    COUNT_1 = adafruit_ina228.AveragingCount.COUNT_1
    COUNT_4 = adafruit_ina228.AveragingCount.COUNT_4
    COUNT_16 = adafruit_ina228.AveragingCount.COUNT_16
    COUNT_64 = adafruit_ina228.AveragingCount.COUNT_64
    COUNT_128 = adafruit_ina228.AveragingCount.COUNT_128
    COUNT_256 = adafruit_ina228.AveragingCount.COUNT_256
    COUNT_512 = adafruit_ina228.AveragingCount.COUNT_512
    COUNT_1024 = adafruit_ina228.AveragingCount.COUNT_1024


def _open_i2c_bus(frequency: int) -> object:
    """Open the default board I2C controller at ``frequency`` Hz."""
    try:
        board = import_module("board")
        busio = import_module("busio")
    except ImportError as error:
        raise ImportError(
            """
Missing INA228 I2C library (adafruit-circuitpython-ina228). Install options:
- Dedicated:    pip install poulet_py[sources]
- Module:       pip install poulet_py[io]
- Full:         pip install poulet_py[all]
"""
        ) from error
    return busio.I2C(board.SCL, board.SDA, frequency=frequency)


class INA228(BaseHardware):
    """INA228 bus-voltage monitor on I2C.

    Call ``open`` before reading and ``close`` when finished. ``open``
    builds the Adafruit driver, applies the settings below, and, in
    continuous mode, starts sampling. Continuous is the default because
    the previous source started its thread inside ``open``. Finite mode
    waits for ``read_sample`` or ``read_many_sample``.

    The ring-buffer field is ``data`` (volts). ``INA228Source`` renames it
    to ``bus_voltage`` for session files. A bus passed to the constructor
    is shared: this device does not close it. Ten consecutive failed reads
    stop capture, leave the device open, and keep the last exception on
    ``read_error``. ``close`` then ``open`` starts a new capture.

    Parameters
    ----------
    name : str, optional
        Text used in log messages. Default is ``ina228``.
    address : int, optional
        7-bit I2C address. Default is ``0x40``.
    sample_rate : int, optional
        Target samples per second, from 1 to 10000. Default is 10.
        ``sample_rate_Hz`` raises ``ValueError``. Use ``sample_rate``.
    skip_reset : bool, optional
        Forwarded to the Adafruit driver. Default is False.
    bus_frequency : int, optional
        I2C clock in Hz when this device opens the bus. Default is
        400000. Has no effect on Linux, as before.
    ftdi_latency_ms : int or None, optional
        FTDI latency timer in milliseconds. ``None`` leaves the current
        timer. Default is 1.
    mode : Mode, optional
        Chip ADC mode. Default is ``Mode.CONT_BUS`` (bus voltage only).
    bus_voltage_conv_time : ConversionTime, optional
        Bus-voltage conversion time. Default is ``TIME_50_US``.
    shunt_voltage_conv_time : ConversionTime, optional
        Shunt-voltage conversion time. Default is ``TIME_50_US``.
    temp_conv_time : ConversionTime, optional
        Temperature conversion time. Default is ``TIME_50_US``.
    averaging_count : AveragingCount, optional
        ADC averaging. Default is ``COUNT_1``.
    acquisition_type : AcquisitionType, optional
        ``continuous`` starts the BaseHardware thread in ``open``.
        ``finite`` does not. Default is continuous.
    buffer_size : int, optional
        Ring buffer length. Default is 100.
    """

    name: str = Field(default="ina228", description="Name used in log messages.")
    address: int = Field(default=0x40, description="INA228 I2C address")
    sample_rate: int = Field(
        default=10,
        ge=1,
        le=10000,
        description="target sample rate in hz for voltage measurement",
    )
    skip_reset: bool = Field(
        default=False,
        description="Pass skip_reset to the Adafruit INA228 driver.",
    )
    bus_frequency: int = Field(
        default=400_000,
        ge=1,
        le=1_000_000,
        description="I2C clock speed in Hz, has no effect in Linux",
    )
    ftdi_latency_ms: int | None = Field(
        default=1,
        description="FTDI USB latency timer in ms. Use None to leave default.",
        ge=0,
        le=255,
    )
    mode: Mode = Field(
        default=Mode.CONT_BUS,
        description="INA228 ADC mode. Default is continuous bus-voltage-only.",
    )
    bus_voltage_conv_time: ConversionTime = Field(
        default=ConversionTime.TIME_50_US,
        description="INA228 bus voltage conversion time setting.",
    )
    shunt_voltage_conv_time: ConversionTime = Field(
        default=ConversionTime.TIME_50_US,
        description="INA228 shunt voltage conversion time setting.",
    )
    temp_conv_time: ConversionTime = Field(
        default=ConversionTime.TIME_50_US,
        description="INA228 temperature conversion time setting.",
    )
    averaging_count: AveragingCount = Field(
        default=AveragingCount.COUNT_1,
        description="INA228 averaging count.",
    )
    acquisition_type: AcquisitionType = Field(
        default=AcquisitionType.CONTINUOUS,
        description=("Continuous starts sampling in open. Finite waits for an explicit read."),
    )

    _i2c: object | None = PrivateAttr(default=None)
    _internal_i2c: bool = PrivateAttr(default=False)
    _driver: Any | None = PrivateAttr(default=None)
    _errors: int = PrivateAttr(default=0)
    _deadline_ns: int | None = PrivateAttr(default=None)
    _read_error: Exception | None = PrivateAttr(default=None)

    def __init__(self, i2c: object | None = None, **data: Any) -> None:
        """Create a closed monitor.

        Parameters
        ----------
        i2c : object, optional
            Shared I2C bus. When omitted, ``open`` creates one from the
            board defaults and ``close`` releases that bus. A bus passed
            in is not closed.
        **data
            Settings documented on this class, including ``address`` and
            ``acquisition_type``. ``sample_rate_Hz`` is rejected.

        Raises
        ------
        ValueError
            ``sample_rate_Hz`` was passed. The field is ``sample_rate``.
        """
        if "sample_rate_Hz" in data:
            raise ValueError("sample_rate_Hz is not a setting. Use sample_rate.")
        super().__init__(**data)
        self._i2c = i2c

    @property
    def read_error(self) -> Exception | None:
        """Bus read that stopped capture.

        Returns
        -------
        Exception or None
            The last failed read after ten consecutive errors, or None
            while capture has not stopped for that reason. ``close``
            clears it.
        """
        return self._read_error

    def _open(self) -> None:
        """Connect, configure the chip, and reset the sample clock."""
        self._driver = None
        self._errors = 0
        self._deadline_ns = None
        self._read_error = None
        try:
            bus = self._open_bus()
            self._set_ftdi_latency_timer(bus)
            self._driver = adafruit_ina228.INA228(
                bus,
                address=self.address,
                skip_reset=self.skip_reset,
            )
            self._configure()
        except Exception as error:
            raise RuntimeError(
                f"Failed to initialize INA228 at address 0x{self.address:02X}"
            ) from error

    def _close(self) -> None:
        """Drop the driver and close a bus this device opened."""
        self._driver = None
        self._errors = 0
        self._deadline_ns = None
        self._read_error = None
        # TODO: reset armed finite capture here until common.py does, after PR 223.
        self._is_capturing = False
        if not self._internal_i2c:
            return
        bus = self._i2c
        self._i2c = None
        self._internal_i2c = False
        deinit = getattr(bus, "deinit", None)
        if callable(deinit):
            deinit()

    def _get_sample_spec(self) -> SAMPLE_SPEC:
        """One float32 bus voltage, in volts, stored as ``data``."""
        return [("data", "float32")]

    def _ensure_capturing(self) -> None:
        """Report the terminal read error to callers waiting for samples."""
        if self._read_error is not None:
            raise RuntimeError(f"INA228 {self.name} capture stopped") from self._read_error
        super()._ensure_capturing()

    def _start_capture(self) -> None:
        """Sampling uses the bus already opened in ``_open``."""

    def _stop_capture(self) -> None:
        """The driver stays configured until ``close``."""

    def _acquire_samples(self) -> tuple[ndarray[Any, dtype[Any]], ndarray[Any, dtype[Any]]] | None:
        """Return one paced bus-voltage sample, or None after a failed read."""
        driver = self._driver
        if driver is None or self._errors >= _MAX_READ_ERRORS:
            return None
        self._pace()
        try:
            request_ns = monotonic_ns()
            voltage = float(driver.bus_voltage)
            answer_ns = monotonic_ns()
        except Exception as error:
            self._record_read_error(error)
            return None
        self._errors = 0
        self._schedule_next()
        timestamp = (request_ns + answer_ns) // 2
        return (
            array([timestamp], dtype="uint64"),
            array([voltage], dtype="float32"),
        )

    def _open_bus(self) -> object:
        """Return the shared bus, or open and remember an internal one."""
        bus = self._i2c
        if bus is not None:
            return bus
        bus = _open_i2c_bus(self.bus_frequency)
        self._i2c = bus
        self._internal_i2c = True
        return bus

    def _set_ftdi_latency_timer(self, bus: object) -> None:
        """Set the pyftdi latency timer when a value was requested."""
        if self.ftdi_latency_ms is None:
            return
        try:
            blinka: Any = bus
            ftdi = blinka._i2c._i2c.ftdi
            ftdi.set_latency_timer(self.ftdi_latency_ms)
        except AttributeError as error:
            raise RuntimeError("Could not access pyftdi controller through Blinka. ") from error
        LOGGER.info(
            "INA228 %s: set FTDI latency timer to %s ms",
            self.name,
            self.ftdi_latency_ms,
        )

    def _configure(self) -> None:
        """Write averaging, conversion time, and mode to the driver."""
        driver = self._driver
        if driver is None:
            raise RuntimeError("INA228 is not initialized.")
        driver.averaging_count = self.averaging_count
        driver.bus_voltage_conv_time = self.bus_voltage_conv_time
        driver.shunt_voltage_conv_time = self.shunt_voltage_conv_time
        driver.temp_conv_time = self.temp_conv_time
        driver.mode = self.mode
        LOGGER.info(
            "INA228 %s at 0x%02X configured: mode=%s, avg=%s, vbus_ct=%s, vshunt_ct=%s, temp_ct=%s",
            self.name,
            self.address,
            self.mode,
            self.averaging_count,
            self.bus_voltage_conv_time,
            self.shunt_voltage_conv_time,
            self.temp_conv_time,
        )

    def _pace(self) -> None:
        """Sleep until the deadline armed by the previous successful read."""
        deadline = self._deadline_ns
        if deadline is None:
            return
        remaining_ns = deadline - monotonic_ns()
        if remaining_ns > 0:
            precise_sleep(remaining_ns * 1e-9)

    def _schedule_next(self) -> None:
        """Arm the next sample at ``sample_rate``."""
        period_ns = round(1e9 / self.sample_rate)
        now_ns = monotonic_ns()
        deadline = self._deadline_ns
        if deadline is None:
            self._deadline_ns = now_ns + period_ns
            return
        self._deadline_ns = deadline + period_ns

    def _record_read_error(self, error: Exception) -> None:
        """Count a failed read and stop capture after ten consecutive errors."""
        self._errors += 1
        LOGGER.warning(
            "INA228 %s acquisition error %d/%d at 0x%02X: %s",
            self.name,
            self._errors,
            _MAX_READ_ERRORS,
            self.address,
            error,
        )
        if self._errors < _MAX_READ_ERRORS:
            return
        self._read_error = error
        with self._acquisition_condition:
            self._is_capturing = False
            self._acquisition_condition.notify_all()
        LOGGER.exception(
            "INA228 %s stopped after repeated errors at 0x%02X",
            self.name,
            self.address,
        )
        self._stop_acquisition_event.set()
