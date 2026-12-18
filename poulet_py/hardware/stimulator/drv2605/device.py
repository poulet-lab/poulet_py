_INSTALL_HELP = """
Missing 'drv2605' module. Install options:
- Dedicated:    pip install poulet_py[drv2605] adafruit-blinka
- Module:       pip install poulet_py[stimulator] adafruit-blinka
- Full:         pip install poulet_py[all] adafruit-blinka
"""

try:
    import importlib
    from collections.abc import Callable, Sequence
    from dataclasses import dataclass
    from math import isclose, sqrt
    from queue import Empty, Queue
    from threading import Lock
    from time import monotonic, monotonic_ns
    from typing import Any, Literal

    from adafruit_bus_device.i2c_device import I2CDevice
    from numpy import array, dtype, ndarray
    from pydantic import Field, PrivateAttr, model_validator
    from pyftdi.i2c import I2cIOError, I2cNackError

    from poulet_py import LOGGER, precise_sleep
    from poulet_py.hardware import SAMPLE_SPEC, AcquisitionType, BaseHardware, BaseStimulator
    from poulet_py.hardware.stimulator.drv2605.registers import (
        BEMF_GAIN,
        BIDIR_INPUT,
        CAL_RESULT_LEN,
        CURRENT_ERM_AUTO_CAL_BEMF,
        CURRENT_ERM_AUTO_CAL_COMP,
        CURRENT_ERM_BEMF_GAIN,
        CURRENT_ERM_CALIBRATED_MAXIMUM_VOLTAGE,
        CURRENT_ERM_CALIBRATED_RATED_VOLTAGE,
        CURRENT_ERM_MAXIMUM_VOLTAGE,
        CURRENT_ERM_RATED_VOLTAGE,
        DIAG_RESULT,
        DRIVE_TIME,
        DRIVE_TIME_MAX,
        DRV2605_ADDR,
        EDGE_FIELDS,
        ERM_DRIVE_TIME,
        ERM_OPEN_LOOP,
        ERM_RATED_VOLTAGE_LSB_V,
        LIBRARY_ERM_A,
        LIBRARY_LRA,
        LRA_BLANKING_S,
        LRA_DRIVE_TIME_NUMERATOR,
        LRA_DRIVE_TIME_OFFSET,
        LRA_DRIVE_TIME_STEP,
        LRA_OD_CLAMP_CLOSED_LSB_V,
        LRA_OD_CLAMP_OPEN_LSB_V,
        LRA_OD_TIME_S,
        LRA_OPEN_LOOP,
        LRA_PERIOD_LSB_US,
        LRA_RATED_VOLTAGE_LSB_V,
        LRA_SAMPLE_COUNT,
        LRA_SAMPLE_TIME_US,
        MODE_AUTO_CALIBRATION,
        MODE_CODE_RTP,
        MODE_CODE_WAVEFORM,
        MODE_INTERNAL_TRIGGER,
        MODE_RTP,
        MODE_STANDBY,
        N_ERM_LRA,
        OL_PERIOD_MAX,
        OL_PERIOD_MIN,
        REG_AUTO_CAL_COMP,
        REG_CONTROL1,
        REG_CONTROL2,
        REG_CONTROL3,
        REG_FEEDBACK_CONTROL,
        REG_GO,
        REG_LIBRARY,
        REG_LRA_PERIOD,
        REG_MODE,
        REG_OD_CLAMP,
        REG_OL_LRA_PERIOD,
        REG_RATED_VOLTAGE,
        REG_RTP_INPUT,
        REG_STATUS,
        REG_WAVESEQ1,
        REGISTER_CODE_MAX,
        REGISTER_FULL_SCALE_V,
        RTP_FULL_SCALE,
        RTP_MIDPOINT,
        RTP_OPEN_LOOP_SPAN,
        RTP_UNSIGNED,
        SAMPLE_TIME,
        SETUP_BEMF,
        SETUP_BLOCK_LEN,
        SETUP_COMP,
        SETUP_CONTROL1,
        SETUP_CONTROL2,
        SETUP_CONTROL3,
        SETUP_FEEDBACK,
        VOLTAGE_MATCH_ABS_TOL_V,
        WAVEFORM_SLOTS,
    )
    from poulet_py.stimulus import BaseStimulus, DRV2605Stimulus
except ImportError as e:
    raise ImportError(_INSTALL_HELP) from e

type _Array = ndarray[Any, dtype[Any]]
_EDGE_DTYPE = dtype(list(EDGE_FIELDS))
_I2C_ERRORS = (I2cIOError, I2cNackError, OSError, TimeoutError)
_Sample = tuple[int, tuple[Any, ...]]


@dataclass(frozen=True, slots=True)
class DRV2605CalibrationResult:
    """Registers read back after an auto-calibration attempt.

    Attributes
    ----------
    success : bool
        True when the diagnostic bit is clear.
    status : int
        STATUS register.
    auto_cal_comp : int
        Compensation result.
    auto_cal_bemf : int
        Back-EMF result.
    bemf_gain : int
        Back-EMF gain code, 0 to 3.
    elapsed_s : float
        Seconds from GO until the routine finished.
    """

    success: bool
    status: int
    auto_cal_comp: int
    auto_cal_bemf: int
    bemf_gain: int
    elapsed_s: float


@dataclass(frozen=True, slots=True)
class _PreparedStimulus:
    """One playback that has already passed the voltage and mode checks."""

    mode: Literal["rtp", "play_waveform"]
    duration_ms: int
    voltage: float
    waveform: int
    repeats: int
    drive: int


class DRV2605(BaseHardware, BaseStimulator):
    """DRV2605L haptic driver on a shared I2C bus.

    Call ``open`` before playback and ``close`` when finished. ``open`` does
    not start capture. Capture is finite unless ``acquisition_type`` is set,
    and each sample is one edge of a stimulus: the request and the reply for
    both the start and the stop. Pass ``i2c`` to share a bus; that bus is not
    closed here. Omit it and this driver opens a bus of its own.

    A ``DRV2605Stimulus`` is configured before its clock starts, driven for
    the active phase, then returned to internal trigger (RTP) or GO cleared
    (ROM). The driver is left out of standby until ``close`` or ``stop``.
    """

    name: str = Field(default="DRV2605", description="Name used in log lines")
    address: int = Field(
        default=DRV2605_ADDR,
        description="7-bit I2C address. One DRV2605L per bus.",
    )
    bus_frequency: int = Field(
        default=400_000,
        gt=1,
        le=1_000_000,
        description="I2C clock in Hz when this driver creates the bus. Ignored on Linux.",
    )
    ftdi_latency_ms: int | None = Field(
        default=1,
        ge=1,
        le=255,
        description="FTDI USB latency timer in ms. None leaves the timer unchanged.",
    )
    motor_type: Literal["erm", "lra"] = Field(
        default="erm",
        description="erm is an eccentric rotating mass. lra is a linear resonant actuator.",
    )
    loop_mode: Literal["closed_loop", "open_loop"] = Field(default="closed_loop")
    rated_voltage: float = Field(
        default=CURRENT_ERM_RATED_VOLTAGE,
        gt=0.0,
        le=REGISTER_FULL_SCALE_V,
    )
    maximum_voltage: float = Field(
        default=CURRENT_ERM_MAXIMUM_VOLTAGE,
        gt=0.0,
        le=REGISTER_FULL_SCALE_V,
    )
    calibration_rated_voltage: float | None = Field(
        default=CURRENT_ERM_CALIBRATED_RATED_VOLTAGE,
        gt=0.0,
        le=REGISTER_FULL_SCALE_V,
        repr=False,
    )
    calibration_maximum_voltage: float | None = Field(
        default=CURRENT_ERM_CALIBRATED_MAXIMUM_VOLTAGE,
        gt=0.0,
        le=REGISTER_FULL_SCALE_V,
        repr=False,
    )
    auto_cal_comp: int | None = Field(
        default=CURRENT_ERM_AUTO_CAL_COMP,
        ge=0,
        le=REGISTER_CODE_MAX,
        repr=False,
    )
    auto_cal_bemf: int | None = Field(
        default=CURRENT_ERM_AUTO_CAL_BEMF,
        ge=0,
        le=REGISTER_CODE_MAX,
        repr=False,
    )
    bemf_gain: int | None = Field(
        default=CURRENT_ERM_BEMF_GAIN,
        ge=0,
        le=BEMF_GAIN,
        repr=False,
    )
    lra_frequency_hz: float = Field(
        default=175.0,
        ge=80.0,
        le=500.0,
        description="LRA resonance frequency in Hz.",
    )
    calibrate: bool = Field(default=False)
    auto_calibration_timeout_s: float = Field(default=2.0, gt=0.0, le=10.0)
    auto_calibration_poll_s: float = Field(default=0.01, gt=0.0, le=0.1)
    i2c_retry_attempts: int = Field(default=5, ge=0)
    i2c_retry_backoff_s: float = Field(default=0.001, ge=0.0)
    continue_on_i2c_error: bool = Field(default=True)

    _i2c: Any = PrivateAttr(default=None)
    _internal_i2c: bool = PrivateAttr(default=False)
    _device: I2CDevice | None = PrivateAttr(default=None)
    _samples: Queue[_Sample] = PrivateAttr(default_factory=Queue)
    _prepared: _PreparedStimulus | None = PrivateAttr(default=None)
    _mode: int = PrivateAttr(default=MODE_STANDBY)
    _waveform: tuple[int, int] | None = PrivateAttr(default=None)
    _library: int | None = PrivateAttr(default=None)
    _controls: tuple[int, int] = PrivateAttr(default=(0, 0))
    _waveform_controls: tuple[int, int] = PrivateAttr(default=(0, 0))
    _rtp_controls: tuple[int, int] = PrivateAttr(default=(0, 0))
    _rtp_drive: int | None = PrivateAttr(default=None)
    _od_clamp: int = PrivateAttr(default=0)
    _rtp_zero: int = PrivateAttr(default=0)
    _motor_code: int = PrivateAttr(default=0)
    _loop_code: int = PrivateAttr(default=0)
    _resonance_hz: float | None = PrivateAttr(default=None)
    _calibration: DRV2605CalibrationResult | None = PrivateAttr(default=None)
    _submission_lock: Lock = PrivateAttr(default_factory=Lock)

    def __init__(self, i2c: Any | None = None, **data: Any) -> None:
        """Create a closed driver.

        Parameters
        ----------
        i2c : object or None, optional
            Open I2C bus. None creates a bus on ``open`` and closes it on
            ``close``. A bus passed in is not closed.
        **data
            Settings such as ``address``, ``name``, and ``acquisition_type``.
        """
        super().__init__(**data)
        self._i2c = i2c

    @model_validator(mode="after")
    def _validate_configuration(self) -> "DRV2605":
        """Reject closed-loop settings that do not match a saved calibration."""
        if self.loop_mode == "closed_loop" and self.maximum_voltage < self.rated_voltage:
            raise ValueError("maximum_voltage must be >= rated_voltage in closed loop.")
        if self.calibrate and self.loop_mode != "closed_loop":
            raise ValueError("Auto-calibration requires loop_mode='closed_loop'.")
        if self.loop_mode == "closed_loop" and not self.calibrate:
            self._require_saved_calibration()
        return self

    @property
    def calibration(self) -> DRV2605CalibrationResult | None:
        """Auto-calibration result from the last open that calibrated.

        Returns
        -------
        DRV2605CalibrationResult or None
            None when this open did not run auto-calibration.
        """
        return self._calibration

    @property
    def y(self) -> DRV2605CalibrationResult | None:
        """Previous name of ``calibration``.

        Returns
        -------
        DRV2605CalibrationResult or None
            The same object as ``calibration``.
        """
        return self._calibration

    @property
    def resonance_frequency_hz(self) -> float | None:
        """LRA resonance read after a calibrated RTP pulse.

        Returns
        -------
        float or None
            None until a calibrated LRA RTP pulse has been read back.
        """
        return self._resonance_hz

    def _require_saved_calibration(self) -> None:
        rated = self.calibration_rated_voltage
        maximum = self.calibration_maximum_voltage
        compensation = self.auto_cal_comp
        bemf = self.auto_cal_bemf
        gain = self.bemf_gain
        if rated is None or maximum is None or compensation is None or bemf is None or gain is None:
            raise ValueError(
                "Closed-loop operation requires saved calibration values. "
                "Run calibrate_current_erm.py and install its constants block."
            )
        if not isclose(
            self.rated_voltage,
            rated,
            rel_tol=0.0,
            abs_tol=VOLTAGE_MATCH_ABS_TOL_V,
        ) or not isclose(
            self.maximum_voltage,
            maximum,
            rel_tol=0.0,
            abs_tol=VOLTAGE_MATCH_ABS_TOL_V,
        ):
            raise ValueError(
                "rated_voltage or maximum_voltage differs from the saved "
                "calibration. Recalibrate at the new voltage settings."
            )

    def _open(self) -> None:
        self._open_bus()
        BaseStimulator._open(self)

    def _close(self) -> None:
        if self.acquisition_type == AcquisitionType.FINITE and self.is_capturing:
            self.stop_capture()
        BaseStimulator._close(self)
        self.stop()
        self._device = None
        self._prepared = None
        self._close_internal_bus()
        self._clear_samples()

    def _get_sample_spec(self) -> SAMPLE_SPEC:
        return [("data", _EDGE_DTYPE)]

    def _start_capture(self) -> None:
        """Edges are queued by the stimulus thread."""

    def _stop_capture(self) -> None:
        """The queue is drained by the reader and cleared on close."""

    def _acquire_samples(self) -> tuple[_Array, _Array] | None:
        if not self._is_capturing:
            return None
        try:
            timestamp, payload = self._samples.get_nowait()
        except Empty:
            return None
        return (
            array([timestamp], dtype="uint64"),
            array([payload], dtype=_EDGE_DTYPE),
        )

    def start_stimuli(self, stimuli: Sequence[BaseStimulus], *, wait: bool = False) -> None:
        """Start at most one matching effect on this actuator.

        Parameters
        ----------
        stimuli : Sequence[BaseStimulus]
            Trial effects. Other stimulus types are ignored.
        wait : bool, optional
            Wait for the motor effect to finish and surface worker errors.
        """
        self._ensure_open()
        matching = [stimulus for stimulus in stimuli if isinstance(stimulus, DRV2605Stimulus)]
        if not matching:
            return
        if len(matching) > 1:
            raise ValueError("DRV2605 supports one motor effect per trial.")
        with self._submission_lock:
            if self.stimulus_running:
                raise RuntimeError("DRV2605 motor effect is already running.")
            super().start_stimuli(matching)
        if wait:
            self.wait_stimulus()

    def _validate_stimulus(self, stimulus: BaseStimulus) -> DRV2605Stimulus | None:
        if isinstance(stimulus, DRV2605Stimulus):
            return stimulus
        return None

    def _prepare_stimulus(self, stimulus: BaseStimulus) -> None:
        """Load the effect before the stimulus clock starts."""
        if not isinstance(stimulus, DRV2605Stimulus):
            return
        self._clear_samples()
        prepared = self._build_prepared(stimulus)
        self._prepared = None
        if self._retry("configuration", self._configure_playback, prepared):
            self._prepared = prepared
            return
        self._emergency_stop()
        if not self.continue_on_i2c_error:
            raise RuntimeError(f"DRV2605L {self.name} configuration failed")

    def _cleanup_stimulus(self, stimulus: BaseStimulus) -> None:
        self._prepared = None

    def _run_stimulus(self, stimulus: BaseStimulus) -> None:
        """Drive the active phase and leave the output off."""
        if not isinstance(stimulus, DRV2605Stimulus) or stimulus.interrupted:
            return
        prepared = self._prepared
        if prepared is None:
            return
        try:
            if not self._start_and_record(prepared):
                return
            interrupted = stimulus.wait_state_end()
            if not interrupted:
                self._read_resonance_if_needed(prepared)
            self._stop_and_record(prepared)
        except Exception:
            if self._mode != MODE_STANDBY:
                self._emergency_stop()
            raise

    def stop(self) -> None:
        """Put the driver in standby.

        A driver that is not open is left unchanged.
        """
        if self._device is None:
            return
        try:
            self._write_mode(MODE_STANDBY)
        except _I2C_ERRORS as error:
            LOGGER.warning("DRV2605L %s stop failed: %s", self.name, error)

    def _open_bus(self) -> None:
        if self._i2c is None:
            self._i2c = self._create_bus()
            self._internal_i2c = True
        self._set_ftdi_latency_timer()
        self._device = I2CDevice(self._i2c, self.address)
        try:
            self._initialize_device()
        except Exception:
            self._device = None
            self._close_internal_bus()
            raise

    def _create_bus(self) -> Any:
        try:
            board = importlib.import_module("board")
            busio = importlib.import_module("busio")
        except ImportError as exc:
            raise ImportError(_INSTALL_HELP) from exc
        try:
            return busio.I2C(board.SCL, board.SDA, frequency=self.bus_frequency)
        except NotImplementedError as exc:
            raise RuntimeError(
                f"{type(self).__name__} could not open an I2C bus on this machine. "
                "Pass i2c with an open bus."
            ) from exc

    def _close_internal_bus(self) -> None:
        bus = self._i2c
        if not self._internal_i2c or bus is None:
            return
        bus.deinit()
        self._i2c = None
        self._internal_i2c = False

    def _initialize_device(self) -> None:
        self._write_mode(MODE_STANDBY)
        block = self._read_block(REG_RATED_VOLTAGE, SETUP_BLOCK_LEN)
        feedback = self._feedback_byte(block[SETUP_FEEDBACK])
        control2 = block[SETUP_CONTROL2]
        loop_control = self._loop_control_byte(block[SETUP_CONTROL3])
        self._remember_control_pairs(control2, loop_control)
        self._od_clamp = self._overdrive_register()
        self._write_voltage_and_feedback(block, feedback, control2)
        self._write_drive_time(block[SETUP_CONTROL1])
        if loop_control != block[SETUP_CONTROL3]:
            self._write_register(REG_CONTROL3, loop_control)
        self._write_lra_open_loop_period()
        self._calibrate_if_requested()
        self._mark_ready()

    def _feedback_byte(self, feedback: int) -> int:
        if self.motor_type == "lra":
            motor_feedback = feedback | N_ERM_LRA
        else:
            motor_feedback = feedback & ~N_ERM_LRA
        if self.loop_mode != "closed_loop" or self.calibrate:
            return motor_feedback
        gain = self.bemf_gain
        if gain is None:
            raise ValueError("Closed-loop operation requires saved calibration values.")
        return (motor_feedback & ~BEMF_GAIN) | gain

    def _loop_control_byte(self, control3: int) -> int:
        loop_control = control3 & ~(ERM_OPEN_LOOP | LRA_OPEN_LOOP)
        if self.loop_mode != "open_loop":
            return loop_control
        if self.motor_type == "erm":
            return loop_control | ERM_OPEN_LOOP
        return loop_control | LRA_OPEN_LOOP

    def _remember_control_pairs(self, control2: int, loop_control: int) -> None:
        """ROM data is bidirectional. Closed-loop RTP is unsigned and unidirectional."""
        self._waveform_controls = (control2 | BIDIR_INPUT, loop_control)
        if self.loop_mode == "closed_loop":
            rtp_control2 = control2 & ~BIDIR_INPUT
            self._rtp_zero = 0
        else:
            rtp_control2 = control2
            self._rtp_zero = RTP_MIDPOINT
        self._rtp_controls = (rtp_control2, loop_control | RTP_UNSIGNED)
        self._controls = (control2, loop_control)

    def _write_voltage_and_feedback(self, block: bytearray, feedback: int, control2: int) -> None:
        if self.loop_mode == "closed_loop":
            if self.calibrate:
                compensation = block[SETUP_COMP]
                bemf = block[SETUP_BEMF]
            else:
                saved_comp = self.auto_cal_comp
                saved_bemf = self.auto_cal_bemf
                if saved_comp is None or saved_bemf is None:
                    raise ValueError("Closed-loop operation requires saved calibration values.")
                compensation = saved_comp
                bemf = saved_bemf
            self._write_block(
                REG_RATED_VOLTAGE,
                (
                    self._rated_voltage_register(control2),
                    self._od_clamp,
                    compensation,
                    bemf,
                    feedback,
                ),
            )
            return
        self._write_register(REG_OD_CLAMP, self._od_clamp)
        if feedback != block[SETUP_FEEDBACK]:
            self._write_register(REG_FEEDBACK_CONTROL, feedback)

    def _write_drive_time(self, control1: int) -> None:
        if not self.calibrate:
            return
        updated = control1 & ~DRIVE_TIME | self._drive_time()
        if updated != control1:
            self._write_register(REG_CONTROL1, updated)

    def _write_lra_open_loop_period(self) -> None:
        if self.motor_type != "lra" or self.loop_mode != "open_loop":
            return
        self._write_register(
            REG_OL_LRA_PERIOD,
            self._frequency_to_period(self.lra_frequency_hz),
        )

    def _calibrate_if_requested(self) -> None:
        if not self.calibrate:
            return
        result = self._run_auto_calibration()
        self._calibration = result
        if not result.success:
            raise RuntimeError(f"DRV2605L auto calibration failed: status=0x{result.status:02X}")
        self.calibration_rated_voltage = self.rated_voltage
        self.calibration_maximum_voltage = self.maximum_voltage
        self.auto_cal_comp = result.auto_cal_comp
        self.auto_cal_bemf = result.auto_cal_bemf
        self.bemf_gain = result.bemf_gain

    def _mark_ready(self) -> None:
        self._write_mode(MODE_INTERNAL_TRIGGER)
        self._waveform = None
        self._library = None
        self._rtp_drive = None
        self._motor_code = int(self.motor_type == "lra")
        self._loop_code = int(self.loop_mode == "open_loop")
        lra_note = f", {self.lra_frequency_hz:.2f} Hz" if self.motor_type == "lra" else ""
        direction = "unidirectional" if self.loop_mode == "closed_loop" else "midpoint"
        LOGGER.info(
            "DRV2605L %s: %s, %s, RTP %s, rated %.3f V, max %.3f V%s",
            self.name,
            self.motor_type.upper(),
            self.loop_mode,
            direction,
            self.rated_voltage,
            self.maximum_voltage,
            lra_note,
        )
        if self.loop_mode != "closed_loop":
            return
        origin = "measured" if self.calibrate else "loaded"
        LOGGER.info(
            "DRV2605L %s: %s calibration values %s",
            self.name,
            self.motor_type.upper(),
            origin,
        )

    def _run_auto_calibration(self) -> DRV2605CalibrationResult:
        self._write_mode(MODE_AUTO_CALIBRATION)
        start = monotonic()
        self._write_register(REG_GO, 1)
        while self._read_register(REG_GO) & 1:
            if monotonic() - start >= self.auto_calibration_timeout_s:
                self._write_mode(MODE_STANDBY)
                raise TimeoutError("DRV2605L auto calibration timed out.")
            precise_sleep(self.auto_calibration_poll_s)
        status = self._read_register(REG_STATUS)
        result_regs = self._read_block(REG_AUTO_CAL_COMP, CAL_RESULT_LEN)
        result = DRV2605CalibrationResult(
            success=not bool(status & DIAG_RESULT),
            status=status,
            auto_cal_comp=result_regs[0],
            auto_cal_bemf=result_regs[1],
            bemf_gain=result_regs[2] & BEMF_GAIN,
            elapsed_s=monotonic() - start,
        )
        self._write_mode(MODE_STANDBY)
        return result

    def _read_resonance(self) -> None:
        period = self._read_register(REG_LRA_PERIOD)
        if period:
            self._resonance_hz = self._period_to_frequency(period)

    def _build_prepared(self, stimulus: DRV2605Stimulus) -> _PreparedStimulus:
        mode = stimulus.mode
        voltage = stimulus.drive_voltage
        if mode == "play_waveform" and self.motor_type == "erm" and self.loop_mode != "open_loop":
            raise ValueError("ERM ROM-library playback requires loop_mode='open_loop'.")
        if mode == "rtp":
            limit = self.rated_voltage if self.loop_mode == "closed_loop" else self.maximum_voltage
            if voltage > limit:
                raise ValueError(f"RTP drive_voltage must be <= {limit:.3f} V for this source.")
        drive = self._rtp_register(voltage) if mode == "rtp" else self._rtp_zero
        return _PreparedStimulus(
            mode=mode,
            duration_ms=stimulus.duration,
            voltage=voltage,
            waveform=stimulus.waveform,
            repeats=stimulus.repeat_count,
            drive=drive,
        )

    def _configure_playback(self, prepared: _PreparedStimulus) -> None:
        """Load the effect while GO is clear and the mode is internal trigger."""
        self._set_idle()
        if prepared.mode == "rtp":
            self._set_controls(self._rtp_controls)
            if prepared.drive != self._rtp_drive:
                self._write_register(REG_RTP_INPUT, prepared.drive)
                self._rtp_drive = prepared.drive
            return
        self._set_controls(self._waveform_controls)
        library = LIBRARY_LRA if self.motor_type == "lra" else LIBRARY_ERM_A
        if library != self._library:
            self._write_register(REG_LIBRARY, library)
            self._library = library
        waveform = (prepared.waveform, prepared.repeats)
        if waveform == self._waveform:
            return
        repeats = prepared.repeats
        sequence = [prepared.waveform] * repeats + [0] * (WAVEFORM_SLOTS - repeats)
        self._write_block(REG_WAVESEQ1, sequence)
        self._waveform = waveform

    def _start_and_record(self, prepared: _PreparedStimulus) -> bool:
        request = monotonic_ns()
        started = self._retry("start", self._start_playback, prepared.mode)
        answer = monotonic_ns()
        if started:
            self._record_edge(prepared, request, answer, start=True)
            return True
        self._emergency_stop()
        if not self.continue_on_i2c_error:
            raise RuntimeError(f"DRV2605L {self.name} start failed")
        return False

    def _stop_and_record(self, prepared: _PreparedStimulus) -> None:
        request = monotonic_ns()
        stopped = self._retry("stop", self._stop_playback, prepared.mode)
        answer = monotonic_ns()
        if stopped:
            self._record_edge(prepared, request, answer, start=False)
            return
        self._emergency_stop()
        if not self.continue_on_i2c_error:
            raise RuntimeError(f"DRV2605L {self.name} stop failed")

    def _start_playback(self, mode: str) -> None:
        if mode == "rtp":
            self._write_mode(MODE_RTP)
            return
        self._write_register(REG_GO, 1)

    def _stop_playback(self, mode: str) -> None:
        if mode == "rtp":
            self._write_mode(MODE_INTERNAL_TRIGGER)
            return
        self._write_register(REG_GO, 0)

    def _set_idle(self) -> None:
        if self._mode != MODE_INTERNAL_TRIGGER:
            self._write_mode(MODE_INTERNAL_TRIGGER)

    def _set_controls(self, controls: tuple[int, int]) -> None:
        if controls == self._controls:
            return
        self._write_block(REG_CONTROL2, controls)
        self._controls = controls

    def _read_resonance_if_needed(self, prepared: _PreparedStimulus) -> None:
        if not self.calibrate or self.motor_type != "lra" or prepared.mode != "rtp":
            return
        try:
            self._read_resonance()
        except _I2C_ERRORS as error:
            LOGGER.warning("DRV2605L %s resonance read failed: %s", self.name, error)

    def _record_edge(
        self,
        prepared: _PreparedStimulus,
        request: int,
        answer: int,
        *,
        start: bool,
    ) -> None:
        if prepared.mode == "rtp":
            mode = MODE_CODE_RTP
            waveform = 0
            repeats = 0
        else:
            mode = MODE_CODE_WAVEFORM
            waveform = prepared.waveform
            repeats = prepared.repeats
        if start:
            before_voltage, before_drive = 0.0, self._rtp_zero
            after_voltage, after_drive = prepared.voltage, prepared.drive
        else:
            before_voltage, before_drive = prepared.voltage, prepared.drive
            after_voltage, after_drive = 0.0, self._rtp_zero
        self._queue_sample(
            request,
            self._payload(0, mode, waveform, repeats, before_voltage, before_drive),
        )
        self._queue_sample(
            answer,
            self._payload(
                answer - request,
                mode,
                waveform,
                repeats,
                after_voltage,
                after_drive,
            ),
        )

    def _payload(
        self,
        roundtrip: int,
        mode: int,
        waveform: int,
        repeats: int,
        voltage: float,
        drive: int,
    ) -> tuple[Any, ...]:
        if self._resonance_hz is None:
            resonance = float("nan")
        else:
            resonance = self._resonance_hz
        return (
            roundtrip,
            mode,
            waveform,
            repeats,
            voltage,
            drive,
            self.maximum_voltage,
            self._od_clamp,
            self._motor_code,
            self._loop_code,
            resonance,
        )

    def _queue_sample(self, timestamp: int, payload: tuple[Any, ...]) -> None:
        self._samples.put_nowait((timestamp, payload))

    def _clear_samples(self) -> None:
        while True:
            try:
                self._samples.get_nowait()
            except Empty:
                return

    def _write_mode(self, mode: int) -> None:
        self._write_register(REG_MODE, mode)
        self._mode = mode

    def _write_register(self, register: int, value: int) -> None:
        device = self._require_device()
        with device as bus:
            bus.write(bytes((register & REGISTER_CODE_MAX, value & REGISTER_CODE_MAX)))

    def _write_block(self, register: int, values: Sequence[int]) -> None:
        device = self._require_device()
        with device as bus:
            bus.write(bytes((register, *values)))

    def _read_register(self, register: int) -> int:
        return self._read_block(register, 1)[0]

    def _read_block(self, register: int, size: int) -> bytearray:
        device = self._require_device()
        data = bytearray(size)
        with device as bus:
            bus.write_then_readinto(bytes((register,)), data)
        return data

    def _require_device(self) -> I2CDevice:
        device = self._device
        if device is None:
            raise RuntimeError("DRV2605L is not open.")
        return device

    def _retry(self, action: str, operation: Callable[..., None], *args: Any) -> bool:
        attempts = self.i2c_retry_attempts + 1
        for attempt in range(attempts):
            try:
                operation(*args)
            except _I2C_ERRORS as error:
                if attempt == attempts - 1:
                    suffix = "" if attempts == 1 else "s"
                    LOGGER.error(
                        "DRV2605L %s %s failed after %d attempt%s: %s",
                        self.name,
                        action,
                        attempts,
                        suffix,
                        error,
                    )
                    return False
                if attempt == 0:
                    LOGGER.warning(
                        "DRV2605L %s %s failed; retrying: %s",
                        self.name,
                        action,
                        error,
                    )
                self._recover_i2c()
                if self.i2c_retry_backoff_s:
                    precise_sleep(self.i2c_retry_backoff_s)
            else:
                return True
        return False

    def _recover_i2c(self) -> None:
        bus: Any = self._i2c
        try:
            bus._i2c._i2c.flush()
        except Exception as error:
            LOGGER.debug("DRV2605L %s I2C flush failed: %s", self.name, error)

    def _set_ftdi_latency_timer(self) -> None:
        if self.ftdi_latency_ms is None:
            return
        bus: Any = self._i2c
        try:
            bus._i2c._i2c.ftdi.set_latency_timer(self.ftdi_latency_ms)
        except AttributeError as error:
            raise RuntimeError("Could not access PyFtdi through Blinka.") from error

    def _emergency_stop(self) -> None:
        try:
            self._write_mode(MODE_STANDBY)
        except _I2C_ERRORS as error:
            LOGGER.error("DRV2605L %s emergency standby failed: %s", self.name, error)

    def _rtp_register(self, voltage: float) -> int:
        if self.loop_mode == "closed_loop":
            code = round(voltage / self.rated_voltage * RTP_FULL_SCALE)
            return min(RTP_FULL_SCALE, code)
        code = RTP_MIDPOINT + round(voltage / self.maximum_voltage * RTP_OPEN_LOOP_SPAN)
        return min(REGISTER_CODE_MAX, code)

    def _drive_time(self) -> int:
        if self.motor_type != "lra":
            return ERM_DRIVE_TIME
        value = round(
            (LRA_DRIVE_TIME_NUMERATOR / self.lra_frequency_hz - LRA_DRIVE_TIME_OFFSET)
            / LRA_DRIVE_TIME_STEP
        )
        return max(0, min(DRIVE_TIME_MAX, value))

    def _rated_voltage_register(self, control2: int) -> int:
        if self.motor_type == "erm":
            value = self.rated_voltage / ERM_RATED_VOLTAGE_LSB_V
        else:
            sample_s = LRA_SAMPLE_TIME_US[(control2 & SAMPLE_TIME) >> 4] * 1e-6
            factor = 1.0 - LRA_SAMPLE_COUNT * (sample_s + LRA_BLANKING_S) * self.lra_frequency_hz
            if factor <= 0:
                raise ValueError(
                    "Invalid LRA frequency/sample-time combination for rated-voltage calculation."
                )
            value = self.rated_voltage * sqrt(factor) / LRA_RATED_VOLTAGE_LSB_V
        return max(0, min(REGISTER_CODE_MAX, round(value)))

    def _overdrive_register(self) -> int:
        if self.motor_type == "erm":
            code = round(self.maximum_voltage / REGISTER_FULL_SCALE_V * RTP_FULL_SCALE)
            return max(0, min(REGISTER_CODE_MAX, code))
        factor = sqrt(max(1e-12, 1.0 - self.lra_frequency_hz * LRA_OD_TIME_S))
        if self.loop_mode == "open_loop":
            value = self.maximum_voltage / (LRA_OD_CLAMP_OPEN_LSB_V * factor)
        else:
            value = self.maximum_voltage / LRA_OD_CLAMP_CLOSED_LSB_V
        return max(0, min(REGISTER_CODE_MAX, round(value)))

    @staticmethod
    def _frequency_to_period(frequency_hz: float) -> int:
        value = round(1_000_000.0 / (frequency_hz * LRA_PERIOD_LSB_US))
        if not OL_PERIOD_MIN <= value <= OL_PERIOD_MAX:
            raise ValueError("LRA frequency is outside the OL_LRA_PERIOD range.")
        return value

    @staticmethod
    def _period_to_frequency(period: int) -> float:
        return 1_000_000.0 / (period * LRA_PERIOD_LSB_US)
