try:
    from re import Match, Pattern
    from re import compile as regex_compile
    from threading import Event, Thread
    from time import monotonic_ns
    from typing import Any

    from numpy import array, ndarray
    from pydantic import Field, PrivateAttr
    from serial import Serial

    from poulet_py import LOGGER, TCSCommand, TCSStimulus, precise_sleep
    from poulet_py.hardware import BaseHardware
except ImportError as e:
    raise ImportError("""
Missing 'qst' module. Install options:
- Dedicated:    pip install poulet_py[qst]
- Module:       pip install poulet_py[hardware]
- Full:         pip install poulet_py[all]
""") from e


class TCS(BaseHardware):
    _TEMP_RE: Pattern[bytes] = PrivateAttr(default=regex_compile(rb"[+-]?\d+\.\d+"))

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
    _stimulus: TCSStimulus = PrivateAttr()
    _trigger_done: Event = PrivateAttr(default_factory=Event)
    _trigger_start: Event = PrivateAttr(default_factory=Event)
    _trigger_stop: Event = PrivateAttr(default_factory=Event)
    _trigger_thread: Thread = PrivateAttr()

    @property
    def stimulus_running(self) -> bool:
        return not self._trigger_done.is_set()

    def _open(self) -> None:
        self._open_serial()

        self._trigger_done.set()
        self._trigger_start_thread()

        self.execute_command(TCSCommand.SET_MAX_TEMPERATURE, int(self.maximum_temperature * 10))
        self.execute_command(TCSCommand.DISPLAY_TEMPERATURES_DURING_STIMULATION)

    def _close(self) -> None:
        """Close the serial connection and clean up resources."""
        self._stop_trigger_thread()
        self._close_serial()

    def info(self) -> str:
        """
        Retrieve device information.

        Returns
        -------
        str
            Device information string containing firmware version, probe ID,
            and probe type.

        Raises
        ------
        RuntimeError
            If info request times out or response format is invalid.
        """
        result = self.execute_command(
            TCSCommand.READ_INFO, expected_pattern=regex_compile(rb"(Firmware:\s+.*)\n")
        )

        if result:
            _, match = result
            if not match:
                raise RuntimeError("Info response did not match expected format")

            return match.group(1).decode().replace("\r", "\n")

        raise RuntimeError("Device info request timed out")

    def battery_info(self) -> dict[str, int | float]:
        """
        Retrieve battery status information.

        Returns
        -------
        dict
            Dictionary with keys:
            - 'voltage' (float): Battery voltage in volts
            - 'percentage' (int): Battery charge percentage

        Raises
        ------
        RuntimeError
            If no response from device or response format is invalid.
        """
        result = self.execute_command(
            TCSCommand.READ_BATTERY,
            expected_pattern=regex_compile(rb"(?P<voltage>\d+\.\d+)v\s+(?P<percent>\d+)%"),
        )
        if not result:
            raise RuntimeError("No response from device")

        _, match = result

        if not match:
            raise RuntimeError("Battery response did not match expected format")

        return {
            "voltage": float(match.group("voltage")),
            "percentage": int(match.group("percent")),
        }

    def execute_command(
        self,
        command: TCSCommand,
        *args: int,
        expected_pattern: Pattern[Any] | None = None,
        timeout: float | None = None,
    ) -> tuple[int, Match[bytes] | None] | None:
        """
        Execute a TCS command and optionally wait for a response.

        Parameters
        ----------
        command : TCSCommand
            Command to execute.
        *args : tuple
            Arguments to format into the command.
        expected_pattern : Pattern | None, default=None
            Regex pattern expected in the response. If provided, blocks until
            pattern is found or timeout occurs.
        timeout : float | None, default=None
            Timeout in seconds for waiting for expected pattern. If None,
            uses timeout attribute.

        Returns
        -------
        tuple[int, Match[bytes] | None] | None
            Tuple containing (timestamp, match) if pattern was found and matched,
            None if timeout occurred or no pattern was expected.

        Raises
        ------
        RuntimeError
            If serial connection is not open.
        """
        self._ensure_open()

        self._write(command.format(*args))
        return self._read(expected_pattern=expected_pattern, timeout=timeout)

    def trigger(self, stimulus: TCSStimulus, *, wait: bool = False) -> None:
        """
        Trigger a thermal stimulation protocol.

        Parameters
        ----------
        stimulus : TCSStimulus
            Stimulus configuration defining temperature profile and duration.

        Raises
        ------
        RuntimeError
            If serial connection is not open.
        ValueError
            If stimulus is invalid or temperatures exceed maximum_temperature.

        Notes
        -----
        This method starts a timer thread for stimulus duration and optionally
        activates buzzer and trigger output.
        """
        if self.stimulus_running:
            raise RuntimeError("Trigger already running")

        self._ensure_open()
        self._validate_stimulus(stimulus)

        self._stimulus = stimulus

        self._trigger_done.clear()
        self._trigger_start.set()

        if wait:
            self.trigger_wait()

    def trigger_wait(self) -> bool:
        self._trigger_done.wait()
        return True

    def calibration(self, timeout: float = 30.0) -> float:
        """
        Perform automatic calibration of the TCS device.

        Parameters
        ----------
        timeout : float, default=30.0
            Maximum time in seconds to wait for calibration to complete.

        Returns
        -------
        float
            Calibration offset value in °C.

        Raises
        ------
        RuntimeError
            If serial connection is not open, calibration fails, or
            response format is invalid.
        """
        self._ensure_open()

        match = self.execute_command(
            command=TCSCommand.AUTOMATIC_CALIBRATION,
            expected_pattern=regex_compile(rb"N(\d{3})"),
            timeout=timeout,
        )

        if match is None:
            raise RuntimeError("Calibration failed or timed out without response")

        _, match = match
        if not match:
            raise RuntimeError("Calibration response did not match expected format")

        neutral_raw = int(match.group(1))
        return neutral_raw / 10.0

    def reset(self) -> None:
        """Reset the TCS device to its initial state."""
        self._ensure_open()

        self.execute_command(TCSCommand.RESET)
        LOGGER.info("Reset successfully")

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
            raise RuntimeError("Serial initialization failed") from e

    def _close_serial(self) -> None:
        if self._serial.is_open:
            self._serial.reset_input_buffer()
            self._serial.reset_output_buffer()
            self._serial.close()

    def _get_sample_spec(self) -> list[tuple[str, str] | tuple[str, str, tuple[int, ...]]]:
        return [(f"s{i}", "float64") for i in range(5)]

    def _write(self, command: bytes) -> int | None:
        """
        Write raw bytes to the serial port.

        Parameters
        ----------
        command : bytes
            Bytes to write to the serial port.

        Returns
        -------
        int | None
            Number of bytes written, or None if write fails.

        Raises
        ------
        RuntimeError
            If serial connection is not open.

        Notes
        -----
        This method flushes the serial buffer before writing.
        """
        self._serial.reset_input_buffer()
        self._serial.flush()
        LOGGER.debug(f"Sending command: {command}")

        bytes_written = self._serial.write(command)
        if bytes_written != len(command):
            LOGGER.warning(f"Partial write: {bytes_written}/{len(command)} bytes")

        return bytes_written

    def _read(
        self, expected_pattern: Pattern[Any] | None = None, timeout: float | None = None
    ) -> tuple[int, Match[bytes] | None] | None:
        if expected_pattern is None:
            return

        if timeout is None:
            timeout = self.timeout

        deadline = monotonic_ns() + int(timeout * 1e9)
        while monotonic_ns() < deadline:
            line = self._serial.read_until(b"\n")
            timestamp = monotonic_ns()

            if match := expected_pattern.search(line):
                return (timestamp, match)

        LOGGER.warning("Device response timed out")
        return

    def _validate_stimulus(self, stimulus: TCSStimulus) -> None:
        if not isinstance(stimulus, TCSStimulus):
            raise TypeError(f"Stimulus must be a TCSStimulus instance, got {type(stimulus)}")

        if stimulus.target > self.maximum_temperature:
            raise ValueError(
                f"Target temperature {stimulus.target} exceeds "
                f"maximum temperature {self.maximum_temperature}"
            )

        if stimulus.baseline > self.maximum_temperature:
            raise ValueError(
                f"Baseline temperature {stimulus.baseline} exceeds "
                f"maximum temperature {self.maximum_temperature}"
            )

    def _trigger(self) -> None:
        for command in self._stimulus.build():
            self._write(command)

        precise_sleep(self._stimulus.pre_delay / 1000.0)
        self.execute_command(TCSCommand.TRIGGER_STIMULATION)
        now = monotonic_ns()

        if self.beep:
            self.execute_command(TCSCommand.BUZZER, min(999, self._stimulus.duration // 10), 44)

        self.execute_command(
            TCSCommand.TRIGGER_CHANNEL_DURATION,
            self.trigger_out_channel,
            max(1, min(999, self._stimulus.duration // 10)),
        )

        precise_sleep(
            (
                self._stimulus.duration
                + self._stimulus.post_delay
                - ((monotonic_ns() - now) / 1_000_000)
            )
            / 1000.0
        )

        self._trigger_done.set()

    def _trigger_start_thread(self) -> None:
        self._trigger_thread = Thread(
            target=self._trigger_thread_func, daemon=True, name="TCS Trigger Thread"
        )
        self._trigger_thread.start()

    def _stop_trigger_thread(self) -> None:
        self._trigger_stop.set()
        self._trigger_start.set()

        if hasattr(self, "_trigger_thread") and self._trigger_thread.is_alive():
            self._trigger_thread.join()
            del self._trigger_thread

        self._trigger_stop.clear()

    def _trigger_thread_func(self) -> None:
        while not self._trigger_stop.is_set():
            self._trigger_start.wait()
            self._trigger_start.clear()

            if self._trigger_stop.is_set():
                break

            try:
                self._trigger()
            except Exception as e:
                LOGGER.exception(e)
            finally:
                self._trigger_done.set()

    def _acquire_sample(self) -> ndarray | None:
        line = self._serial.read_until(b"\n")
        values = self._TEMP_RE.findall(line)

        if len(values) != 5:
            return None

        return array([float(v) for v in values])
