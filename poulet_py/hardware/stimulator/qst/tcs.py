try:
    from collections.abc import Callable
    from queue import Empty, SimpleQueue
    from re import Match, Pattern
    from re import compile as regex_compile
    from threading import Event, Lock, RLock
    from time import monotonic_ns
    from typing import Any, Literal

    from numpy import array, ndarray, newaxis
    from pydantic import BaseModel, Field, PrivateAttr
    from serial import Serial
    from serial.threaded import Packetizer, ReaderThread

    from poulet_py import LOGGER, precise_sleep
    from poulet_py.hardware import SAMPLE_SPEC, BaseHardware, BaseStimulator, TCSCommand
    from poulet_py.stimulus import BaseStimulus, TCSStimulus
except ImportError as e:
    raise ImportError("""
Missing 'qst' module. Install options:
- Dedicated:    pip install poulet_py[qst]
- Module:       pip install poulet_py[hardware]
- Full:         pip install poulet_py[all]
""") from e


class _PendingRequest(BaseModel):
    pattern: Pattern[bytes] = Field()
    _done: Event = PrivateAttr(default_factory=Event)
    timestamp: int = Field(default=0)
    _match: Match[bytes] | None = PrivateAttr(default=None)


class _TCSProtocol(Packetizer):
    TERMINATOR = b"\n"

    def __init__(
        self,
        on_line: Callable[[bytes, int], None],
        on_lost: Callable[[BaseException | None], None],
    ) -> None:
        super().__init__()
        self._on_line = on_line
        self._on_lost = on_lost

    def handle_packet(self, packet: bytes) -> None:
        self._on_line(packet, monotonic_ns())

    def connection_lost(self, exc: BaseException | None) -> None:
        self.transport: Any = None
        self._on_lost(exc)


class TCS(BaseHardware, BaseStimulator):
    _N_VALUES: int = 5
    _RESET_SETTLE_S: float = 2.0
    _FLOAT_RE: Pattern[bytes] = regex_compile(rb"[+\-\s,]+?(\d+\.\d+)")
    _INFO_RE: Pattern[bytes] = regex_compile(rb"(Firmware:\s+.*)")
    _BATTERY_RE: Pattern[bytes] = regex_compile(rb"(?P<voltage>\d+\.\d+)v\s+(?P<percent>\d+)%")
    _CALIBRATION_RE: Pattern[bytes] = regex_compile(rb"N(\d{3})")

    port: str = Field(
        ...,
        description="Serial port to which the TCS device is connected",
        pattern=r"^(COM\d+|(/dev/)tty(USB\d+|\.usb[a-zA-Z0-9]+))$",
    )
    maximum_temperature: float = Field(
        default=40.0, description="Maximum allowed temperature in °C"
    )
    beep: bool = Field(
        default=False,
        description="Whether to enable audible beeps during stimulus presentation",
    )
    trigger_out_channel: int = Field(
        default=255,
        ge=1,
        le=255,
        description="Output channel for trigger signals (0-255)",
    )
    timeout: float = Field(default=2.0, description="Timeout for read operations in seconds")
    init: Literal["reset", "calibration", "all"] | None = Field(default=None)

    _serial: Serial = PrivateAttr(default_factory=Serial)
    _reader: ReaderThread[_TCSProtocol] = PrivateAttr()

    _cmd_lock: RLock = PrivateAttr(default_factory=RLock)
    _pending_lock: Lock = PrivateAttr(default_factory=Lock)
    _pending: list[_PendingRequest] = PrivateAttr(default_factory=list)

    _capturing: Event = PrivateAttr(default_factory=Event)
    _capture_queue: SimpleQueue[tuple[int, ndarray]] = PrivateAttr(default_factory=SimpleQueue)

    def info(self) -> str:
        result = self.execute_command(TCSCommand.READ_INFO, expected_pattern=self._INFO_RE)
        if result is None:
            raise RuntimeError(f"{type(self).__name__} Device info request timed out")

        return result[1].group(1).decode(errors="replace").replace("\r", "\n").strip()

    def battery_info(self) -> dict[str, int | float]:
        result = self.execute_command(TCSCommand.READ_BATTERY, expected_pattern=self._BATTERY_RE)
        if result is None:
            raise RuntimeError(f"{type(self).__name__} No response from device")

        match = result[1]
        return {
            "voltage": float(match.group("voltage")),
            "percentage": int(match.group("percent")),
        }

    def execute_command(
        self,
        command: TCSCommand,
        *args: int,
        expected_pattern: Pattern[bytes] | None = None,
        timeout: float | None = None,
    ) -> tuple[int, Match[bytes]] | None:
        self._ensure_open()
        payload = command.format(*args)
        if expected_pattern is None:
            with self._cmd_lock:
                self._write(payload)
            return None

        request = _PendingRequest(pattern=expected_pattern)
        with self._cmd_lock:
            with self._pending_lock:
                self._pending.append(request)
            try:
                self._write(payload)
                return self._await_response(request, timeout)
            finally:
                with self._pending_lock:
                    if request in self._pending:
                        self._pending.remove(request)

    def calibration(self, timeout: float = 30.0) -> float:
        if self.stimulus_running:
            raise RuntimeError(
                f"{type(self).__name__} Cannot calibrate while a stimulus is running"
            )

        result = self.execute_command(
            TCSCommand.AUTOMATIC_CALIBRATION,
            expected_pattern=self._CALIBRATION_RE,
            timeout=timeout,
        )
        if result is None:
            raise RuntimeError(
                f"{type(self).__name__} Calibration failed or timed out without response"
            )

        return int(result[1].group(1)) / 10.0

    def reset(self) -> None:
        self._ensure_open()
        if self.stimulus_running:
            raise RuntimeError(f"{type(self).__name__} Cannot reset while a stimulus is running")

        self.execute_command(TCSCommand.RESET)
        precise_sleep(self._RESET_SETTLE_S)
        self._apply_settings()
        LOGGER.info(f"{type(self).__name__} Reset successfully")

    def _open(self) -> None:
        self._open_serial()
        self._apply_settings()

        if self.init in ("reset", "all"):
            self.reset()
        if self.init in ("calibration", "all"):
            self.calibration()

        BaseStimulator._open(self)

    def _close(self) -> None:
        BaseStimulator._close(self)
        self._close_serial()

    def _get_sample_spec(self) -> SAMPLE_SPEC:
        return [("data", "float64", (self._N_VALUES,))]

    def _start_capture(self) -> None:
        self._capture_queue = SimpleQueue()
        self._capturing.set()

    def _stop_capture(self) -> None:
        self._capturing.clear()

    def _acquire_samples(self) -> tuple[ndarray, ndarray] | None:
        try:
            ts, sample = self._capture_queue.get(timeout=self.timeout)
            return array([ts]), sample[newaxis, ...]
        except Empty:
            return None

    def _validate_stimulus(self, stimulus: BaseStimulus) -> TCSStimulus | None:
        if not isinstance(stimulus, TCSStimulus):
            return None

        if stimulus.target > self.maximum_temperature:
            raise ValueError(
                f"{type(self).__name__} Target temperature {stimulus.target} exceeds "
                f"maximum temperature {self.maximum_temperature}"
            )

        if stimulus.baseline > self.maximum_temperature:
            raise ValueError(
                f"{type(self).__name__} Baseline temperature {stimulus.baseline} exceeds "
                f"maximum temperature {self.maximum_temperature}"
            )

        return stimulus

    def _prepare_stimulus(self, stimulus: BaseStimulus) -> None:
        with self._cmd_lock:
            for command in stimulus.build():
                self._write(command)

    def _run_stimulus(self, stimulus: BaseStimulus) -> None:
        if stimulus.interrupted:
            return

        completed = False
        try:
            self.execute_command(TCSCommand.TRIGGER_STIMULATION)

            if self.beep:
                self.execute_command(TCSCommand.BUZZER, min(999, stimulus.duration // 10), 44)

            self.execute_command(
                TCSCommand.TRIGGER_CHANNEL_DURATION,
                self.trigger_out_channel,
                max(1, min(999, stimulus.duration // 10)),
            )

            completed = not stimulus.wait_phase_end()
        finally:
            if not completed:
                self._halt_stimulus()

    def _open_serial(self) -> None:
        try:
            self._serial = Serial(
                port=self.port,
                baudrate=115200,
                bytesize=8,
                parity="N",
                stopbits=1,
                timeout=self.timeout,
            )
        except Exception as e:
            raise RuntimeError(f"{type(self).__name__} Serial initialization failed") from e

        reader = ReaderThread(
            self._serial,
            lambda: _TCSProtocol(self._handle_line, self._handle_connection_lost),
        )
        reader.name = "TCS Reader Thread"
        reader.start()
        reader.connect()
        self._reader = reader

    def _close_serial(self) -> None:
        reader = getattr(self, "_reader", None)
        if reader is not None:
            self._reader.stop()
            del self._reader

        if self._serial.is_open:
            self._serial.reset_input_buffer()
            self._serial.reset_output_buffer()
            self._serial.close()

    def _write(self, command: bytes) -> None:
        written = self._reader.write(command)

        if written != len(command):
            LOGGER.warning(f"{type(self).__name__} Partial write: {written}/{len(command)} bytes")

    def _apply_settings(self) -> None:
        self.execute_command(TCSCommand.SET_MAX_TEMPERATURE, round(self.maximum_temperature * 10))
        self.execute_command(TCSCommand.DISPLAY_TEMPERATURES_DURING_STIMULATION)

    def _handle_line(self, line: bytes, timestamp: int) -> None:
        if self._pending:
            self._dispatch_response(line, timestamp)

        if not self._capturing.is_set():
            return

        values = self._FLOAT_RE.findall(line)
        if not values or len(values) < self._N_VALUES:
            return

        self._capture_queue.put_nowait(
            (timestamp, array([float(values[i]) for i in range(self._N_VALUES)]))
        )

    def _dispatch_response(self, line: bytes, timestamp: int) -> None:
        with self._pending_lock:
            for request in self._pending:
                if match := request.pattern.search(line):
                    request._match = match
                    request.timestamp = timestamp
                    self._pending.remove(request)
                    request._done.set()

    def _handle_connection_lost(self, exc: BaseException | None) -> None:
        if exc is not None and self._is_open:
            LOGGER.exception(f"{type(self).__name__} TCS serial connection lost: {exc}")
            self._error = exc

        with self._pending_lock:
            for request in self._pending:
                request._done.set()
            self._pending.clear()

    def _await_response(
        self, request: _PendingRequest, timeout: float | None
    ) -> tuple[int, Match[bytes]] | None:
        request._done.wait(self.timeout if timeout is None else timeout)

        if request._match is not None:
            return request.timestamp, request._match

        LOGGER.warning(f"{type(self).__name__} Device response timed out")
        return None

    def _halt_stimulus(self) -> None:
        with self._cmd_lock:
            self._write(TCSCommand.HALT_STIMULATION.format())
