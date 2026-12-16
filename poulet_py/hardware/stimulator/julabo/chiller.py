try:
    import csv
    import os
    from collections.abc import Callable
    from queue import Empty, Queue
    from threading import Lock, RLock
    from time import monotonic_ns, sleep, time
    from typing import Any

    import serial
    from dotenv import find_dotenv, load_dotenv
    from numpy import array, dtype, ndarray
    from pydantic import Field, PrivateAttr
    from serial.threaded import ReaderThread

    from poulet_py import LOGGER
    from poulet_py.hardware import (
        SAMPLE_SPEC,
        AcquisitionType,
        BaseHardware,
        BaseStimulator,
    )
    from poulet_py.hardware.stimulator.julabo.commands import JulaboCommand
    from poulet_py.stimulus import BaseStimulus, JulaboStimulus
except ImportError as e:
    raise ImportError("""
Missing 'julabo' module. Install options:
- Dedicated:    pip install poulet_py[julabo]
- Module:       pip install poulet_py[hardware]
- Full:         pip install poulet_py[all]
""") from e

_COMMAND_GUARD_S = 0.1
type _Array = ndarray[Any, dtype[Any]]


def _port_from_environment() -> str:
    """Return ``CHILLER_PORT`` after loading a dotenv file, if one is found."""
    dotenv_path = find_dotenv(usecwd=True)
    if dotenv_path:
        load_dotenv(dotenv_path)
    port = os.getenv("CHILLER_PORT")
    if port is None:
        raise ValueError("No serial port specified in .env file or argument.")
    return port


class _JulaboProtocol:
    """LF-terminated line protocol for the Julabo reader thread."""

    def __init__(
        self,
        on_line: Callable[[bytes, int], None],
        on_lost: Callable[[BaseException | None], None],
    ) -> None:
        self._on_line = on_line
        self._on_lost = on_lost
        self._buffer = bytearray()
        self._lock = Lock()
        self.transport: Any = None

    def connection_made(self, transport: Any) -> None:
        self.transport = transport

    def data_received(self, data: bytes) -> None:
        with self._lock:
            self._buffer.extend(data)
            while True:
                split = self._buffer.find(b"\n")
                if split < 0:
                    return
                packet = bytes(self._buffer[:split])
                del self._buffer[: split + 1]
                self._on_line(packet, monotonic_ns())

    def clear(self) -> None:
        """Drop a partial line so it cannot finish after a resync."""
        with self._lock:
            self._buffer.clear()

    def connection_lost(self, exc: BaseException | None) -> None:
        self.transport = None
        self._on_lost(exc)


class JulaboChiller(BaseHardware, BaseStimulator):
    """Julabo bath circulator controlled over serial.

    Call ``open`` before sending commands, and ``close`` or ``close_port``
    when finished. The port is 9600 8N1. A reader thread queues each reply.
    ``get_temperature`` returns the raw bath-temperature string. While capture
    is running, the same reading is also stored in the hardware buffer.
    ``start`` and ``stop`` turn the circulator on and off. A
    ``JulaboStimulus`` writes a working-temperature setpoint and does not
    change the circulator state.
    """

    port: str = Field(
        default_factory=_port_from_environment,
        description="Serial port, for example COM12 or /dev/ttyACM0",
    )
    baudrate: int = Field(default=9600, gt=0, description="Serial baud rate")
    timeout: float = Field(
        default=1.0,
        gt=0,
        description="Seconds to wait for one serial reply",
    )

    _serial: serial.Serial | None = PrivateAttr(default=None)
    _reader: ReaderThread | None = PrivateAttr(default=None)
    _protocol: _JulaboProtocol | None = PrivateAttr(default=None)
    _line_queue: Queue[tuple[int, bytes]] = PrivateAttr()
    _cmd_lock: RLock = PrivateAttr(default_factory=RLock)
    _link_synced: bool = PrivateAttr(default=True)

    _start_time: float | None = PrivateAttr(default=None)
    _latest_timestamp: float | None = PrivateAttr(default=None)
    _latest_temperature: str | None = PrivateAttr(default=None)
    _output_file: str | None = PrivateAttr(default=None)
    _error_log_file: str | None = PrivateAttr(default=None)

    def __init__(
        self,
        port: str | None = None,
        baudrate: int = 9600,
        timeout: float = 1.0,
        **kwargs: Any,
    ) -> None:
        """Create a closed circulator handle.

        Parameters
        ----------
        port : str, optional
            Serial port. A positional string is accepted. ``None``, or
            leaving it out, reads ``CHILLER_PORT`` from the environment.
        baudrate : int, optional
            Serial baud rate. Default is 9600.
        timeout : float, optional
            Seconds to wait for one serial reply. Default is 1.
        **kwargs
            Other hardware fields, such as ``acquisition_type``.
        """
        data: dict[str, Any] = dict(kwargs)
        data["baudrate"] = baudrate
        data["timeout"] = timeout
        if port is not None:
            data["port"] = port
        else:
            data.pop("port", None)
        super().__init__(**data)

    @property
    def ser(self) -> serial.Serial:
        """Open serial handle."""
        if self._serial is None:
            raise RuntimeError(f"{type(self).__name__} is not open. Call open() first.")
        return self._serial

    @property
    def start_time(self) -> float | None:
        """Experiment clock origin passed to ``set_timer``, in seconds."""
        return self._start_time

    @property
    def latest_timestamp(self) -> float | None:
        """Seconds since ``start_time`` at the last successful ``read``."""
        return self._latest_timestamp

    @property
    def latest_temperature(self) -> str | None:
        """Raw string from the last ``get_temperature`` call."""
        return self._latest_temperature

    @property
    def output_file(self) -> str | None:
        """CSV path set by ``set_output_file``."""
        return self._output_file

    @property
    def error_log_file(self) -> str | None:
        """Path stored by ``set_error_log_path``. The driver does not write it."""
        return self._error_log_file

    def _open(self) -> None:
        self._open_serial()
        BaseStimulator._open(self)

    def _close(self) -> None:
        if self.acquisition_type == AcquisitionType.FINITE and self.is_capturing:
            self.stop_capture()
        BaseStimulator._close(self)
        self._close_serial()

    def _get_sample_spec(self) -> SAMPLE_SPEC:
        return [("data", "float64")]

    def _start_capture(self) -> None:
        """Capture reads the reply queue opened with the serial port."""

    def _stop_capture(self) -> None:
        """The reader stays up until the port closes."""

    def _acquire_samples(self) -> tuple[_Array, _Array] | None:
        if not self._is_capturing:
            return None
        item = self._exchange(JulaboCommand.READ_TEMPERATURE)
        if item is None:
            return None
        timestamp, text = item
        try:
            value = float(text)
        except ValueError:
            LOGGER.warning(f"{type(self).__name__} could not parse bath temperature {text!r}")
            return None
        return array([timestamp], dtype="uint64"), array([value], dtype="float64")

    def _validate_stimulus(self, stimulus: BaseStimulus) -> JulaboStimulus | None:
        if isinstance(stimulus, JulaboStimulus):
            return stimulus
        return None

    def _run_stimulus(self, stimulus: BaseStimulus) -> None:
        """Send the setpoint and wait out the active phase.

        The circulator is left as it was. The setpoint is not restored.
        """
        if not isinstance(stimulus, JulaboStimulus) or stimulus.interrupted:
            return
        with self._cmd_lock:
            self._send(stimulus.build())
        stimulus.wait_phase_end()

    def close_port(self) -> None:
        """Close the reader, the stimulus thread, and the serial port."""
        self.close()

    def write(self, command: str) -> None:
        """Send ``command`` followed by CR LF, then wait 0.1 s.

        Parameters
        ----------
        command : str
            Command text without the line ending.
        """
        self._ensure_open()
        try:
            with self._cmd_lock:
                self._send(command)
        except (OSError, UnicodeError):
            LOGGER.exception("Error writing to serial port")

    def read(self) -> str | None:
        """Return one queued reply after a 0.1 s guard, without waiting further.

        Returns
        -------
        str or None
            Decoded line, or None when nothing has arrived yet.
        """
        self._ensure_open()
        try:
            with self._cmd_lock:
                item = self._receive(block=False)
        except (OSError, UnicodeError):
            LOGGER.exception("Error reading from serial port")
            return None
        return self._remember_line(item)

    def set_temperature(self, temperature: float) -> None:
        """Set the working-temperature setpoint.

        Parameters
        ----------
        temperature : float
            Setpoint in degrees Celsius, sent with one decimal place.
        """
        self.write(f"{JulaboCommand.SET_SETPOINT} {temperature:.1f}")

    def get_temperature(self) -> str | None:
        """Query the bath temperature with ``IN_PV_00``.

        Returns
        -------
        str or None
            Raw reply. Also stored on ``latest_temperature``.
        """
        self._latest_temperature = self._query(JulaboCommand.READ_TEMPERATURE)
        return self._latest_temperature

    def start(self) -> None:
        """Turn the circulator on (``OUT_MODE_05 1``)."""
        self.write(f"{JulaboCommand.CIRCULATOR} 1")

    def stop(self) -> None:
        """Turn the circulator off (``OUT_MODE_05 0``)."""
        self.write(f"{JulaboCommand.CIRCULATOR} 0")

    def check_version(self) -> str | None:
        """Read the instrument version string."""
        return self._query(JulaboCommand.VERSION)

    def check_status(self) -> str | None:
        """Read the instrument status string."""
        return self._query(JulaboCommand.STATUS)

    def check_started(self) -> str | None:
        """Read the circulator on/off flag (``IN_MODE_05``)."""
        return self._query(JulaboCommand.READ_CIRCULATOR)

    def get_target_temperature(self) -> str | None:
        """Read the working-temperature setpoint (``IN_SP_00``)."""
        return self._query(JulaboCommand.READ_SETPOINT)

    def set_timer(self, start_time: float) -> None:
        """Store the experiment clock origin used for ``latest_timestamp``.

        Parameters
        ----------
        start_time : float
            ``time.time()`` value at the start of the recording.
        """
        self._start_time = start_time

    def set_error_log_path(self, path: str, file_name: str) -> None:
        """Remember an error-log path. The driver does not write that file.

        Parameters
        ----------
        path : str
            Directory for the log file.
        file_name : str
            File name inside ``path``.
        """
        self._error_log_file = os.path.join(path, file_name)

    def set_output_file(
        self,
        path: str,
        extra_name: str,
        base_file_name: str = "julabo_chiller",
    ) -> None:
        """Create the temperature CSV if it does not already exist.

        Parameters
        ----------
        path : str
            Directory for the CSV file.
        extra_name : str
            Suffix appended after ``base_file_name``.
        base_file_name : str, optional
            File stem. Default is ``julabo_chiller``.
        """
        self._output_file = os.path.join(path, f"{base_file_name}-{extra_name}.csv")
        if os.path.isfile(self._output_file):
            return
        with open(self._output_file, mode="w", newline="") as csvfile:
            csv.writer(csvfile).writerow(["timestamp", "temperature"])

    def save_temperature(self, timestamp: float | None, temperature: str | None) -> None:
        """Append one ``timestamp,temperature`` row to the output CSV.

        Parameters
        ----------
        timestamp : float or None
            Value written in the timestamp column.
        temperature : str or None
            Value written in the temperature column.
        """
        try:
            output = self._output_file
            if output is None:
                raise OSError(f"{type(self).__name__} output file is not set")
            with open(output, mode="a", newline="") as csvfile:
                csv.writer(csvfile).writerow([timestamp, temperature])
        except OSError:
            LOGGER.exception("Error saving temperature")

    def _query(self, command: str) -> str | None:
        item = self._exchange(command)
        if item is None:
            return None
        return self._remember_line(item)

    def _exchange(self, command: str) -> tuple[int, str] | None:
        """Send one command and wait for its reply.

        A timed-out or partial exchange is marked out of sync. The next
        exchange waits until a late line has arrived and the link has gone
        quiet, then sends.
        """
        self._ensure_open()
        try:
            with self._cmd_lock:
                if not self._link_synced:
                    self._recover_link()
                if not self._send(command):
                    return None
                item = self._await_reply()
                if item is None:
                    self._link_synced = False
                    return None
                return item
        except (OSError, UnicodeError):
            self._link_synced = False
            LOGGER.exception(f"{type(self).__name__} command failed")
            return None

    def _recover_link(self) -> None:
        """Discard a late reply, then wait until the line stays quiet."""
        while True:
            self._discard_buffered_input()
            try:
                self._line_queue.get(timeout=self.timeout)
            except Empty:
                self._discard_buffered_input()
                try:
                    self._line_queue.get_nowait()
                except Empty:
                    self._link_synced = True
                    return

    def _discard_buffered_input(self) -> None:
        """Drop queued lines, a partial frame, and bytes still in the port."""
        while True:
            try:
                self._line_queue.get_nowait()
            except Empty:
                break
        protocol = self._protocol
        if protocol is not None:
            protocol.clear()
        serial_port = self._serial
        if serial_port is not None and serial_port.is_open:
            serial_port.reset_input_buffer()

    def _remember_line(self, item: tuple[int, str] | None) -> str | None:
        if item is None:
            return None
        if self._start_time:
            self._latest_timestamp = time() - self._start_time
        return item[1]

    def _open_serial(self) -> None:
        self._line_queue = Queue()
        self._link_synced = True
        try:
            self._serial = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=self.timeout,
            )
        except OSError as exc:
            raise RuntimeError(f"{type(self).__name__} Serial initialization failed") from exc

        protocol = _JulaboProtocol(self._handle_line, self._handle_connection_lost)
        self._protocol = protocol
        reader = ReaderThread(self._serial, lambda: protocol)
        reader.name = "Julabo Reader Thread"
        self._reader = reader
        reader.start()
        reader.connect()

    def _close_serial(self) -> None:
        reader = self._reader
        if reader is not None:
            reader.stop()
            self._reader = None

        serial_port = self._serial
        if serial_port is not None and serial_port.is_open:
            serial_port.reset_input_buffer()
            serial_port.reset_output_buffer()
            serial_port.close()
        self._protocol = None
        self._link_synced = True

    def _send(self, command: str) -> bool:
        """Write one command. A short write leaves the link out of sync."""
        reader = self._reader
        if reader is None:
            raise RuntimeError(f"{type(self).__name__} serial reader is not running")
        payload = command.encode("ascii") + b"\r\n"
        written = reader.write(payload)
        if written != len(payload):
            LOGGER.warning(
                f"{type(self).__name__} Partial write: {written}/{len(payload)} bytes"
            )
            self._link_synced = False
            return False
        sleep(_COMMAND_GUARD_S)
        return True

    def _await_reply(self) -> tuple[int, str] | None:
        """Return the next line within ``timeout``, or None."""
        sleep(_COMMAND_GUARD_S)
        try:
            timestamp, line = self._line_queue.get(timeout=self.timeout)
        except Empty:
            return None
        return timestamp, line.decode("ascii").strip()

    def _receive(self, *, block: bool) -> tuple[int, str] | None:
        sleep(_COMMAND_GUARD_S)
        timeout = self.timeout if block else 0
        try:
            timestamp, line = self._line_queue.get(timeout=timeout)
        except Empty:
            return None
        return timestamp, line.decode("ascii").strip()

    def _handle_line(self, line: bytes, timestamp: int) -> None:
        self._line_queue.put_nowait((timestamp, line))

    def _handle_connection_lost(self, exc: BaseException | None) -> None:
        if exc is None or not self._is_open:
            return
        LOGGER.error(f"{type(self).__name__} serial connection lost: {exc}")
        self._error = exc
