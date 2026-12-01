try:
    from collections.abc import Callable
    from queue import Empty, Full, SimpleQueue
    from re import Match, Pattern
    from re import compile as regex_compile
    from threading import Event, Lock, RLock, Thread
    from time import monotonic_ns

    from numpy import array, ndarray
    from pydantic import BaseModel, Field, PrivateAttr
    from serial import Serial
    from serial.threaded import Packetizer, ReaderThread

    from poulet_py import LOGGER, precise_sleep
    from poulet_py.hardware import BaseHardware, TCSCommand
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
    done: Event = Field(default_factory=Event)
    timestamp: int = Field(default=0)
    match: Match[bytes] | None = Field(default=None)


class _TCSProtocol(Packetizer):
    TERMINATOR = b"\n"

    def __init__(
        self, on_line: Callable[[bytes, int], None], on_lost: Callable[[BaseException | None], None]
    ) -> None:
        super().__init__()
        self._on_line = on_line
        self._on_lost = on_lost

    def handle_packet(self, packet: bytes) -> None:
        self._on_line(bytes(packet), monotonic_ns())

    def connection_lost(self, exc: BaseException | None) -> None:
        self.transport = None
        self._on_lost(exc)


def _new_set_event() -> Event:
    event = Event()
    event.set()
    return event


class TCS(BaseHardware):
    _N_VALUES = 5
    _RESET_SETTLE_S = 2.0
    _FLOAT_RE = regex_compile(rb"[+-]?\d+\.\d+")
    _INFO_RE = regex_compile(rb"(Firmware:\s+.*)")
    _BATTERY_RE = regex_compile(rb"(?P<voltage>\d+\.\d+)v\s+(?P<percent>\d+)%")
    _CALIBRATION_RE = regex_compile(rb"N(\d{3})")

    port: str = Field(
        ...,
        description="Serial port to which the TCS device is connected",
        pattern=r"^(COM\d+|(/dev/)tty(USB\d+|\.usb[a-zA-Z0-9]+))$",
    )
    maximum_temperature: float = Field(
        default=40.0, description="Maximum allowed temperature in °C"
    )
    beep: bool = Field(
        default=False, description="Whether to enable audible beeps during stimulus presentation"
    )
    trigger_out_channel: int = Field(
        default=255, ge=1, le=255, description="Output channel for trigger signals (0-255)"
    )
    timeout: float = Field(default=2.0, description="Timeout for read operations in seconds")

    _serial: Serial = PrivateAttr(default_factory=Serial)
    _reader: ReaderThread[_TCSProtocol] = PrivateAttr()

    _cmd_lock: RLock = PrivateAttr(default_factory=RLock)
    _pending_lock: Lock = PrivateAttr(default_factory=Lock)
    _pending: list[_PendingRequest] = PrivateAttr(default_factory=list)

    _capturing: Event = PrivateAttr(default_factory=Event)
    _capture_queue: SimpleQueue[tuple[int, ndarray]] = PrivateAttr(default_factory=SimpleQueue)

    _stimulus: TCSStimulus = PrivateAttr()
    _stimulate_lock: Lock = PrivateAttr(default_factory=Lock)
    _stimulate_done: Event = PrivateAttr(default_factory=_new_set_event)
    _stimulate_start: Event = PrivateAttr(default_factory=Event)
    _stimulate_stop: Event = PrivateAttr(default_factory=Event)
    _stimulate_thread: Thread = PrivateAttr()

    @property
    def stimulus_running(self) -> bool:
        return not self._stimulate_done.is_set()

    def info(self) -> str:
        """Return firmware version, probe ID and probe type."""
        result = self.execute_command(TCSCommand.READ_INFO, expected_pattern=self._INFO_RE)
        if result is None:
            raise RuntimeError(f"{type(self).__name__} Device info request timed out")

        return result[1].group(1).decode(errors="replace").replace("\r", "\n").strip()

    def battery_info(self) -> dict[str, int | float]:
        """Return ``{'voltage': float (V), 'percentage': int}``."""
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
        """
        Execute a TCS command and optionally wait for a response.

        Parameters
        ----------
        command : TCSCommand
            Command to execute.
        *args : int
            Arguments to format into the command.
        expected_pattern : Pattern[bytes] | None
            If given, block until a (non-sample) line matching it arrives.
        timeout : float | None
            Seconds to wait for the response. None uses ``response_timeout``.

        Returns
        -------
        tuple[int, Match[bytes]] | None
            ``(arrival_timestamp_ns, match)``, or None if no pattern was expected or the
            response timed out.

        Raises
        ------
        RuntimeError
            If the connection is not open or is lost while waiting.
        """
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

    def stimulate(self, stimulus: BaseStimulus, *, wait: bool = False) -> None:
        """
        Start a thermal stimulation protocol in the background.

        Raises
        ------
        RuntimeError
            If not open or a stimulus is already running.
        TypeError, ValueError
            If the stimulus is invalid or exceeds ``maximum_temperature``.
        """
        self._ensure_open()
        stim = self._validate_stimulus(stimulus)
        if not stim:
            return

        with self._stimulate_lock:
            if self.stimulus_running:
                raise RuntimeError(f"{type(self).__name__} Trigger already running")

            self._stimulus = stim
            self._stimulate_done.clear()
            self._stimulate_start.set()

        if wait:
            self.stimulate_wait()

    def stimulate_wait(self, timeout: float | None = None) -> bool:
        """
        Block until the running stimulus finishes.

        Returns True when done, False on timeout. Raises RuntimeError if the stimulus failed.
        """
        if not self._stimulate_done.wait(timeout):
            return False

        return True

    def calibration(self, timeout: float = 30.0) -> float:
        """Run automatic calibration and return the neutral temperature in °C."""
        if self.stimulus_running:
            raise RuntimeError(
                f"{type(self).__name__} Cannot calibrate while a stimulus is running"
            )

        result = self.execute_command(
            TCSCommand.AUTOMATIC_CALIBRATION, expected_pattern=self._CALIBRATION_RE, timeout=timeout
        )
        if result is None:
            raise RuntimeError(
                f"{type(self).__name__} Calibration failed or timed out without response"
            )

        return int(result[1].group(1)) / 10.0

    def reset(self) -> None:
        """Reset the device and re-apply the settings the reset wipes."""
        self._ensure_open()
        if self.stimulus_running:
            raise RuntimeError(f"{type(self).__name__} Cannot reset while a stimulus is running")

        self.execute_command(TCSCommand.RESET)
        precise_sleep(self._RESET_SETTLE_S)
        self._apply_settings()
        LOGGER.info(f"{type(self).__name__} Reset successfully")

    def _open(self) -> None:
        self._stimulate_stop.clear()
        self._stimulate_done.set()

        self._open_serial()
        self._start_stimulate_thread()
        self._apply_settings()

    def _close(self) -> None:
        self._stop_stimulate_thread()
        self._close_serial()

    def _get_sample_spec(self) -> list[tuple[str, str] | tuple[str, str, tuple[int, ...]]]:
        return [("data", "float64", (self._N_VALUES,))]

    def _start_capture(self) -> None:
        self._capture_queue = SimpleQueue()
        self._capturing.set()

    def _stop_capture(self) -> None:
        self._capturing.clear()

    def _acquire_sample(self) -> tuple[int, ndarray] | None:
        try:
            return self._capture_queue.get(timeout=self.timeout)
        except Empty:
            return None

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
            self._serial, lambda: _TCSProtocol(self._handle_line, self._handle_connection_lost)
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
            LOGGER.warning(
                f"{type(self).__name__} Partial write: %s/%s bytes", written, len(command)
            )

    def _apply_settings(self) -> None:
        self.execute_command(TCSCommand.SET_MAX_TEMPERATURE, round(self.maximum_temperature * 10))
        self.execute_command(TCSCommand.DISPLAY_TEMPERATURES_DURING_STIMULATION)

    def _handle_line(self, line: bytes, timestamp: int) -> None:
        if self._pending and self._dispatch_response(line, timestamp):
            return

        values = self._FLOAT_RE.findall(line)
        if len(values) != self._N_VALUES:
            LOGGER.debug(f"{type(self).__name__} Ignoring unrecognised line:{line}")
            return

        if not self._capturing.is_set():
            return

        try:
            self._capture_queue.put_nowait((timestamp, array([float(v) for v in values])))
        except Full:
            if not self._capture_overflow:  # warn once per capture, not at 100 Hz
                self._capture_overflow = True
                LOGGER.warning(f"{type(self).__name__} TCS capture queue full, dropping samples")

    def _dispatch_response(self, line: bytes, timestamp: int) -> bool:
        with self._pending_lock:
            for request in self._pending:
                if match := request.pattern.search(line):
                    request.match = match
                    request.timestamp = timestamp
                    self._pending.remove(request)
                    request.done.set()
                    return True
        return False

    def _handle_connection_lost(self, exc: BaseException | None) -> None:
        if exc is not None and self._is_open:
            LOGGER.error(f"{type(self).__name__} TCS serial connection lost: {exc}")
            self._connection_error = exc

        # Wake everyone waiting for a response; they will see the error.
        with self._pending_lock:
            for request in self._pending:
                request.done.set()
            self._pending.clear()

    def _await_response(
        self, request: _PendingRequest, timeout: float | None
    ) -> tuple[int, Match[bytes]] | None:
        request.done.wait(self.timeout if timeout is None else timeout)

        if request.match is not None:
            return request.timestamp, request.match

        if self._connection_error is not None:
            raise RuntimeError(
                f"{type(self).__name__} TCS connection lost while waiting for a response"
            ) from (self._connection_error)

        LOGGER.warning(f"{type(self).__name__} Device response timed out")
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

    def _sleep(self, seconds: float) -> bool:
        if seconds <= 0:
            return not self._stimulate_stop.is_set()

        deadline = monotonic_ns() + int(seconds * 1e9)
        coarse = seconds - 0.002
        if coarse > 0 and self._stimulate_stop.wait(coarse):
            return False

        precise_sleep(max(0.0, (deadline - monotonic_ns()) / 1e9))
        return not self._stimulate_stop.is_set()

    def _run_stimulus(self, stimulus: TCSStimulus) -> None:
        with self._cmd_lock:
            for command in stimulus.build():
                self._write(command)

        if not self._sleep(stimulus.pre_delay / 1000.0):
            return

        self.execute_command(TCSCommand.TRIGGER_STIMULATION)
        started = monotonic_ns()

        if self.beep:
            self.execute_command(TCSCommand.BUZZER, min(999, stimulus.duration // 10), 44)

        self.execute_command(
            TCSCommand.TRIGGER_CHANNEL_DURATION,
            self.trigger_out_channel,
            max(1, min(999, stimulus.duration // 10)),
        )

        elapsed_ms = (monotonic_ns() - started) / 1_000_000
        self._sleep((stimulus.duration + stimulus.post_delay - elapsed_ms) / 1000.0)

    def _start_stimulate_thread(self) -> None:
        self._stimulate_start.clear()
        self._stimulate_thread = Thread(
            target=self._stimulate_thread_func, daemon=True, name="TCS Trigger Thread"
        )
        self._stimulate_thread.start()

    def _stop_stimulate_thread(self) -> None:
        thread = getattr(self, "_stimulate_thread", None)
        if thread is None:
            return

        self._stimulate_stop.set()
        self._stimulate_start.set()

        if self.stimulus_running:
            self._write(TCSCommand.HALT_STIMULATION.format())

        self._stimulate_thread.join()
        if self._stimulate_thread.is_alive():
            LOGGER.warning(f"{type(self).__name__} Trigger thread did not stop gracefully")
            del self._stimulate_thread

        self._stimulate_stop.clear()
        self._stimulate_done.set()

    def _stimulate_thread_func(self) -> None:
        while True:
            self._stimulate_start.wait()
            self._stimulate_start.clear()

            if self._stimulate_stop.is_set():
                break
            try:
                self._run_stimulus(self._stimulus)
            except Exception as e:
                if not self._stimulate_stop.is_set():
                    LOGGER.exception(f"{type(self).__name__} Stimulus execution failed")
                    LOGGER.exception(e)
                    self._write(TCSCommand.HALT_STIMULATION.format())
            finally:
                self._stimulate_done.set()
