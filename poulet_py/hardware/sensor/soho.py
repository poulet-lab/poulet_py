"""DSI SoHo telemetry from Ponemah.

``Soho`` is a :class:`~poulet_py.hardware.common.BaseHardware` sensor. It
reads the Ponemah TCP stream: a 2-byte big-endian length, then that many
ASCII bytes split on ``;``. Type ``1`` is channel metadata. Type ``2`` is
one sample. Capture is continuous only: finite and idle modes are rejected.

Recording helpers used by the thermal-probe and thermal-ring experiments
(``start``, ``stop``, ``save``, the Space / E / T prompts) stay on this
class. Launching Ponemah and the remote-connection handshake are defined
in ``poulet_py.utils.ponemah`` and re-exported here.
"""

try:
    import asyncio
    import socket
    from collections.abc import Callable
    from dataclasses import dataclass
    from os.path import join
    from pathlib import Path
    from queue import Empty, SimpleQueue
    from struct import unpack
    from threading import Event, Lock, Thread, current_thread
    from time import monotonic_ns, sleep, time
    from typing import Any, TypedDict, cast

    from numpy import array, ndarray
    from pandas import DataFrame, MultiIndex, concat
    from prompt_toolkit.application import Application
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.key_binding.key_processor import KeyPressEvent
    from prompt_toolkit.layout import Layout
    from prompt_toolkit.layout.containers import Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.shortcuts import yes_no_dialog
    from pydantic import Field, PrivateAttr, field_validator
    from rich.console import Console

    from poulet_py import LOGGER
    from poulet_py.hardware.common import SAMPLE_SPEC, AcquisitionType, BaseHardware
    from poulet_py.utils.ponemah import (
        HOST,
        PONEMAH_EXECUTABLE,
        PORT,
        open_ponemah,
        test_ponemah_connection,
    )
except ImportError as e:
    raise ImportError("""
Missing 'soho' module. Install options:
- Dedicated:    pip install poulet_py[soho]
- Module:       pip install poulet_py[hardware]
- Full:         pip install poulet_py[all]
""") from e

console = Console()

_META_TYPE = "1"
_DATA_TYPE = "2"
_PREFIX_BYTES = 2
_MIN_META_FIELDS = 8
_MIN_DATA_FIELDS = 4
_FLUSH_EVERY = 100
_READER_JOIN_S = 5.0
_KEYBOARD_JOIN_S = 2.0
_COLLECT_POLL_S = 0.05
_KEYBOARD_INTERNAL = "internal"
_READY_PROMPT = (
    "[bold yellow]\nWARNING: Ensure that the continuous sampling is "
    "activated. Press Space when you're ready to start recording."
)
_RowKey = tuple[str, str]
_Row = dict[_RowKey, str]


class SohoSample(TypedDict):
    """One accepted Ponemah type 2 packet.

    ``parameters`` holds the channel values after ``ElapsedTime``,
    ``RealTime``, and ``Event`` are removed. ``wall_time_s`` is ``time()``
    when the packet was parsed and is the clock used for
    ``experiment_timestamp``.
    """

    elapsed_time: str
    real_time: str
    event: str
    subject_id: str
    channel_label: str
    parameters: dict[str, str]
    wall_time_s: float


@dataclass(frozen=True, slots=True)
class SohoChannel:
    """Channel metadata from one Ponemah type 1 packet."""

    instrument_id: str
    subject_id: str
    channel_number: str
    channel_label: str
    channel_analysis: str
    param_names: tuple[str, ...]


def _build_press_space_application() -> Application[None]:
    """Minimal prompt_toolkit app that exits on Space."""
    bindings = KeyBindings()

    @bindings.add("space")
    def _on_space(event: KeyPressEvent) -> None:
        event.app.exit(result=None)

    return Application(
        layout=Layout(Window(FormattedTextControl(""))),
        key_bindings=bindings,
        full_screen=False,
    )


def _wait_for_space(prompt: str) -> None:
    """Block until Space is pressed.

    Space is used instead of Enter so Ponemah's own connection test keeps
    the Enter key. Keystrokes are captured only while this terminal is focused.
    """
    console.print(prompt)
    _build_press_space_application().run(handle_sigint=False)


async def _wait_for_space_async(prompt: str) -> None:
    """Async variant of :func:`_wait_for_space`."""
    console.print(prompt)
    await _build_press_space_application().run_async(handle_sigint=False)


async def _ptk_yes_no_async(text: str, *, default: bool = True) -> bool:
    """Yes/no dialog for key-binding background tasks."""
    result = await yes_no_dialog(title="", text=text).run_async(handle_sigint=False)
    return default if result is None else result


def _channel_from_fields(fields: list[str]) -> SohoChannel | None:
    """Build channel metadata, or return None when the frame is short."""
    if len(fields) < _MIN_META_FIELDS:
        return None
    return SohoChannel(
        instrument_id=fields[1],
        subject_id=fields[3],
        channel_number=fields[4],
        channel_label=fields[5],
        channel_analysis=fields[6],
        param_names=tuple(fields[7].split(",")),
    )


def _sample_from_fields(
    fields: list[str], channel: SohoChannel, wall_time_s: float
) -> SohoSample | None:
    """Build one sample, or return None when the frame is short."""
    if len(fields) < _MIN_DATA_FIELDS:
        return None
    paired = dict(zip(channel.param_names, fields[3].split(","), strict=False))
    return {
        "elapsed_time": paired.pop("ElapsedTime", ""),
        "real_time": paired.pop("RealTime", ""),
        "event": paired.pop("Event", ""),
        "subject_id": channel.subject_id,
        "channel_label": channel.channel_label,
        "parameters": paired,
        "wall_time_s": wall_time_s,
    }


class Soho(BaseHardware):
    """Ponemah TCP client for DSI SoHo telemetry.

    ``open`` connects to ``host:port`` and starts capture. A reader thread
    fills the ring buffer, and the acquisition thread drains that handoff
    while the device stays open. ``read_sample`` returns the latest queued
    packet. ``data`` is the full pandas table used by ``save``, merged on
    ``(ElapsedTime, RealTime)`` the same way as the previous collector.
    A failed ``start`` or an unexpected socket close ends the legacy
    session (``_active`` false and ``_stop`` true) and closes the hardware.
    An intentional pause still leaves ``_active`` true.

    Positional construction stays ``Soho(host, port)``.

    Parameters
    ----------
    host : str, optional
        Ponemah address. Default is ``localhost``.
    port : int, optional
        Ponemah TCP port. Default is ``6732``.
    output_path : str, optional
        Unused default directory kept for the previous constructor.
    error_log_path : str, optional
        Unused default directory kept for the previous constructor.
    """

    acquisition_type: AcquisitionType = Field(
        default=AcquisitionType.CONTINUOUS,
        description="Continuous only. Finite and idle modes are rejected.",
    )

    @field_validator("acquisition_type")
    @classmethod
    def _continuous_capture_only(cls, value: AcquisitionType) -> AcquisitionType:
        """Reject modes the Ponemah clients do not use."""
        if value is not AcquisitionType.CONTINUOUS:
            raise ValueError(
                "Soho only supports continuous capture. "
                "Finite and idle modes are not used by the Ponemah clients."
            )
        return value
    host: str = Field(default=HOST, min_length=1, description="Ponemah hostname or IP address.")
    port: int = Field(default=PORT, ge=1, le=65535, description="Ponemah TCP port.")
    timeout: float = Field(
        default=1.0,
        gt=0,
        description="Socket connect, read, and queue poll timeout in seconds.",
    )
    output_path: str | None = Field(default=None, description="Default output directory.")
    error_log_path: str | None = Field(default=None, description="Default error-log directory.")
    error_log_file: str | None = Field(default=None, description="Error log file path.")
    output_file: str | None = Field(default=None, description="CSV path written by save().")
    experiment_start_time: float | None = Field(
        default=None,
        description="Unix time subtracted to form meta.experiment_timestamp.",
    )

    _data: DataFrame | None = PrivateAttr(default=None)
    _on_data_callback: Callable[[], None] | None = PrivateAttr(default=None)
    _socket: socket.socket | None = PrivateAttr(default=None)
    _reader_thread: Thread | None = PrivateAttr(default=None)
    _reader_stop: Event = PrivateAttr(default_factory=Event)
    _accept_samples: Event = PrivateAttr(default_factory=Event)
    _capture_queue: SimpleQueue[tuple[int, SohoSample]] = PrivateAttr(default_factory=SimpleQueue)
    _channels: dict[str, SohoChannel] = PrivateAttr(default_factory=dict)
    _rows: dict[_RowKey, _Row] = PrivateAttr(default_factory=dict)
    _connection_baseline: DataFrame | None = PrivateAttr(default=None)
    _packet_count: int = PrivateAttr(default=0)
    _data_lock: Lock = PrivateAttr(default_factory=Lock)
    _active: bool = PrivateAttr(default=True)
    _stop: bool = PrivateAttr(default=False)
    _closing: Event = PrivateAttr(default_factory=Event)
    _skip_keyboard_join: bool = PrivateAttr(default=False)
    _keyboard_thread: Thread | None = PrivateAttr(default=None)

    def __init__(
        self,
        host: str = HOST,
        port: int = PORT,
        output_path: str | None = None,
        error_log_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Create a SoHo client without connecting."""
        callback = kwargs.pop("on_data_callback", None)
        initial_data = kwargs.pop("data", None)
        init_model = cast("Callable[..., None]", super().__init__)
        init_model(
            host=host,
            port=port,
            output_path=output_path,
            error_log_path=error_log_path,
            **kwargs,
        )
        if initial_data is not None:
            self.data = initial_data
        if callback is not None:
            self.on_data_callback = callback

    @property
    def data(self) -> DataFrame | None:
        """Collected rows, or None before the first publish."""
        return self._data

    @data.setter
    def data(self, value: DataFrame | None) -> None:
        """Replace the collected table."""
        if value is not None and not isinstance(value, DataFrame):
            raise TypeError("data must be a pandas DataFrame or None")
        self._data = value

    @property
    def on_data_callback(self) -> Callable[[], None] | None:
        """Callback invoked after each accepted type 2 packet."""
        return self._on_data_callback

    @on_data_callback.setter
    def on_data_callback(self, callback: Callable[[], None] | None) -> None:
        """Replace the data callback."""
        if callback is not None and not callable(callback):
            raise TypeError("on_data_callback must be callable")
        self._on_data_callback = callback

    def set_error_log_path(self, path: str, file_name: str) -> None:
        """Set the error log file to ``path/file_name``."""
        self.error_log_file = join(path, file_name)

    def set_output_file(self, path: str, extra_name: str, base_file_name: str) -> None:
        """Set the CSV path to ``path/{extra_name}_{base_file_name}``."""
        self.output_file = join(path, f"{extra_name}_{base_file_name}")

    def set_experiment_start_time(self, start_time: float) -> None:
        """Set the unix time used for ``meta.experiment_timestamp``.

        Rows already stored are left unchanged. Later packets subtract
        ``start_time`` from the wall clock at parse time.
        """
        self.experiment_start_time = start_time

    def set_on_data_callback(self, callback: Callable[[], None]) -> None:
        """Register a no-argument callback for each accepted sample."""
        self.on_data_callback = callback

    def collect(self) -> DataFrame:
        """Block until ``stop`` or the reader exits, then return ``data``.

        Opens the device when it is closed. Connection failures are logged.
        The socket is closed before this method returns.

        Returns
        -------
        DataFrame
            The table published for this session. Empty when nothing arrived.
        """
        try:
            if not self.is_open:
                self.open()
            elif not self.is_capturing:
                self.start_capture()
        except RuntimeError as err:
            self.log_error(str(err), self.error_log_file)
        else:
            while not self._stop and self.is_open and self._reader_is_alive():
                sleep(_COLLECT_POLL_S)
        if self.is_open:
            self.close()
        published = self.data
        if published is None:
            return DataFrame()
        return published

    def save(self) -> None:
        """Write ``data`` to ``output_file``.

        Missing path or missing data is logged and ignored. ``OSError`` from
        the write is logged and ignored.
        """
        if self.output_file is None:
            self.log_error("Output file not set.", self.error_log_file)
            return
        with self._data_lock:
            published = self._data
        if published is None:
            self.log_error("No data to save.", self.error_log_file)
            return
        try:
            published.to_csv(self.output_file, index=False)
        except OSError as err:
            self.log_error(str(err), self.error_log_file)

    def start(self, keyboard_handler: str = _KEYBOARD_INTERNAL) -> None:
        """Arm recording after Space, then open the Ponemah stream.

        Parameters
        ----------
        keyboard_handler : str, optional
            ``internal`` runs the E / T keyboard thread. Any other value,
            including ``external``, leaves those keys to the caller.

        Raises
        ------
        RuntimeError
            When a reader thread is already alive.

        A refused connection logs the error, keeps rows already accepted,
        and ends the legacy session.
        """
        if self._reader_is_alive():
            raise RuntimeError(f"{type(self).__name__} is already recording")

        self._active = True
        self._stop = False
        _wait_for_space(_READY_PROMPT)
        console.rule("[bold cyan]🟢 RECORDING WITH PONEMAH[/bold cyan]", style="bold cyan")
        console.print("Press 'e' to end recording, 't' to test connection.")

        try:
            if self.is_open:
                self.close()
            self.open()
        except RuntimeError as err:
            self.log_error(str(err), self.error_log_file)
            self._end_legacy_session()
            return

        if keyboard_handler == _KEYBOARD_INTERNAL:
            self._keyboard_thread = Thread(
                target=self._keyboard_listener_loop,
                name="Soho Keyboard Thread",
                daemon=True,
            )
            self._keyboard_thread.start()
        console.print("[bold green]Soho recording started.[/bold green]")

    def stop(self) -> None:
        """End the session, close the socket, and stop the keyboard thread."""
        self._closing.set()
        self._stop = True
        self._active = False
        self._stop_keyboard_listener()
        if self.is_open:
            self.close()
        thread = self._keyboard_thread
        if thread is not None and not self._skip_keyboard_join and thread is not current_thread():
            thread.join(timeout=_KEYBOARD_JOIN_S)
            self._keyboard_thread = None

    def wait_for_completion(self) -> None:
        """Mark the session inactive and block until the reader has stopped."""
        self._stop_keyboard_listener()
        thread = self._keyboard_thread
        if thread is not None and thread is not current_thread():
            thread.join(timeout=_KEYBOARD_JOIN_S)
            self._keyboard_thread = None
        if self.is_open:
            self.close()
        reader = self._reader_thread
        if reader is not None and reader is not current_thread() and reader.is_alive():
            reader.join(timeout=_READER_JOIN_S)

    def pause_and_test_connection(self) -> None:
        """Disconnect, run the Ponemah handshake, and optionally record again.

        ``_stop`` is true while the socket is down so callers can freeze a
        pre-run timer. ``_active`` stays true unless the operator declines
        to resume or the new connection fails.

        Raises
        ------
        RuntimeError
            When called from a running asyncio event loop.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self._pause_and_test_connection_async())
        else:
            raise RuntimeError(
                "pause_and_test_connection() cannot be called from a running event loop"
            )

    def _end_legacy_session(self) -> None:
        """Stop the legacy session without touching an intentional pause.

        Callers treat ``_active`` as "still recording" and ``_stop`` as
        "timer frozen". Both are set here so a dead stream is not a pause.
        """
        self._stop = True
        self._active = False

    def _open(self) -> None:
        """Connect and start the reader. Samples are accepted immediately."""
        if self.acquisition_type is not AcquisitionType.CONTINUOUS:
            raise ValueError(
                "Soho only supports continuous capture. "
                "Finite and idle modes are not used by the Ponemah clients."
            )
        self._connection_baseline = self._data
        self._rows = {}
        self._packet_count = 0
        self._channels = {}
        self._capture_queue = SimpleQueue()
        self._closing.clear()
        self._reader_stop.clear()
        self._accept_samples.set()
        try:
            self._connect()
        except OSError as err:
            self.log_error(str(err), self.error_log_file)
            raise
        self._start_reader()

    def _close(self) -> None:
        """Stop the reader, publish rows, and close the socket."""
        self._closing.set()
        self._accept_samples.clear()
        self._stop_reader()
        self._publish_rows()
        self._close_socket()

    def _get_sample_spec(self) -> SAMPLE_SPEC:
        """One object field. Each entry is a :class:`SohoSample` dict."""
        return [("data", "O")]

    def _start_capture(self) -> None:
        """Accept type 2 packets into the handoff queue."""
        self._accept_samples.set()

    def _stop_capture(self) -> None:
        """Stop accepting type 2 packets and publish the rows held so far."""
        self._accept_samples.clear()
        self._publish_rows()

    def _acquire_samples(self) -> tuple[ndarray[Any, Any], ndarray[Any, Any]] | None:
        """Return one queued sample, or None on timeout."""
        try:
            timestamp, sample = self._capture_queue.get(timeout=self.timeout)
        except Empty:
            return None
        return array([timestamp], dtype="uint64"), array([sample], dtype=object)

    def _connect(self) -> None:
        """Open the TCP socket with ``timeout`` covering the connect."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.settimeout(self.timeout)
            sock.connect((self.host, self.port))
        except OSError:
            sock.close()
            raise
        self._socket = sock

    def _start_reader(self) -> None:
        """Start the daemon thread that drains the socket."""
        thread = Thread(target=self._reader_loop, name="Soho Reader Thread", daemon=True)
        self._reader_thread = thread
        thread.start()

    def _stop_reader(self) -> None:
        """Unblock the reader and join it."""
        self._reader_stop.set()
        sock = self._socket
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        thread = self._reader_thread
        if thread is not None and thread.is_alive() and thread is not current_thread():
            thread.join(timeout=_READER_JOIN_S)
            if thread.is_alive():
                LOGGER.warning(f"{type(self).__name__} Reader thread did not stop gracefully")

    def _close_socket(self) -> None:
        """Close the TCP socket if it is still open."""
        sock = self._socket
        self._socket = None
        if sock is None:
            return
        try:
            sock.close()
        except OSError:
            pass

    def _reader_is_alive(self) -> bool:
        """Return whether the reader thread is running."""
        thread = self._reader_thread
        return thread is not None and thread.is_alive()

    def _reader_loop(self) -> None:
        """Read length-prefixed frames until the socket closes or stop is set."""
        lost = False
        try:
            while not self._reader_stop.is_set():
                try:
                    raw_length = self._read_exact(_PREFIX_BYTES)
                    length = unpack(">H", raw_length)[0]
                    payload = self._read_exact(length)
                except (ConnectionError, OSError) as err:
                    if self._closing.is_set() or self._reader_stop.is_set():
                        break
                    self.log_error(str(err), self.error_log_file)
                    lost = True
                    break
                try:
                    self._handle_payload(payload, monotonic_ns(), time())
                except Exception as err:
                    self.log_error(str(err), self.error_log_file)
                    if not self._closing.is_set() and not self._reader_stop.is_set():
                        lost = True
                    break
        finally:
            self._publish_rows()
            if lost and not self._closing.is_set() and not self._reader_stop.is_set():
                self._end_legacy_session()
                if self.is_open:
                    self.close()

    def _read_exact(self, n: int) -> bytes:
        """Read ``n`` bytes, retrying timeouts without dropping a partial frame.

        Raises
        ------
        ConnectionError
            When the socket closes or the reader is asked to stop.
        """
        sock = self._socket
        if sock is None:
            raise ConnectionError("Soho socket is closed")
        buf = bytearray()
        while len(buf) < n:
            if self._reader_stop.is_set():
                raise ConnectionError("Soho reader stopping")
            try:
                chunk = sock.recv(n - len(buf))
            except TimeoutError:
                continue
            if not chunk:
                raise ConnectionError("Socket closed while reading")
            buf.extend(chunk)
        return bytes(buf)

    def _handle_payload(self, payload: bytes, timestamp_ns: int, wall_time_s: float) -> None:
        """Store type 1 metadata and, while capturing, one type 2 sample."""
        fields = payload.decode("ascii", errors="ignore").strip().split(";")
        if not fields:
            return
        kind = fields[0]
        if kind == _META_TYPE:
            self._store_channel(fields)
            return
        if kind == _DATA_TYPE and self._accept_samples.is_set():
            self._store_data_frame(fields, timestamp_ns, wall_time_s)

    def _store_channel(self, fields: list[str]) -> None:
        """Remember type 1 metadata, or log a frame that is too short."""
        channel = _channel_from_fields(fields)
        if channel is None:
            self.log_error(
                f"Ignored short Ponemah type 1 frame ({len(fields)} fields)",
                self.error_log_file,
            )
            return
        self._channels[channel.instrument_id] = channel

    def _store_data_frame(self, fields: list[str], timestamp_ns: int, wall_time_s: float) -> None:
        """Merge one known type 2 sample into the table and the ring buffer."""
        if len(fields) < _MIN_DATA_FIELDS:
            self.log_error(
                f"Ignored short Ponemah type 2 frame ({len(fields)} fields)",
                self.error_log_file,
            )
            return
        channel = self._channels.get(fields[2])
        if channel is None:
            return
        sample = _sample_from_fields(fields, channel, wall_time_s)
        if sample is None:
            return
        self._store_row(sample)
        self._capture_queue.put_nowait((timestamp_ns, sample))
        self._emit_callback()
        self._packet_count += 1
        if self._packet_count % _FLUSH_EVERY == 0:
            self._publish_rows()

    def _store_row(self, sample: SohoSample) -> None:
        """Merge ``sample`` into the wide row keyed by elapsed and real time."""
        key = (sample["elapsed_time"], sample["real_time"])
        row = self._rows.setdefault(
            key,
            {
                ("meta", "ElapsedTime"): sample["elapsed_time"],
                ("meta", "RealTime"): sample["real_time"],
                ("meta", "Event"): sample["event"],
            },
        )
        if self.experiment_start_time is not None:
            delta = sample["wall_time_s"] - self.experiment_start_time
            row[("meta", "experiment_timestamp")] = f"{delta:.6f}"
        row[("meta", "subject_id")] = sample["subject_id"]
        channel = sample["channel_label"]
        for name, value in sample["parameters"].items():
            row[(channel, name)] = value

    def _publish_rows(self) -> None:
        """Replace ``data`` with the baseline table plus this connection's rows."""
        frame = DataFrame(list(self._rows.values()))
        if not frame.empty and len(frame.columns) > 0:
            labels = [cast("tuple[str, str]", column) for column in frame.columns]
            frame.columns = MultiIndex.from_tuples(labels)
        baseline = self._connection_baseline
        if baseline is not None and not baseline.empty:
            if not frame.empty:
                combined: DataFrame = concat([baseline, frame], ignore_index=True)
            else:
                combined = baseline
        else:
            combined = frame
        with self._data_lock:
            self._data = combined

    def _emit_callback(self) -> None:
        """Run the data callback and log any exception it raises."""
        callback = self._on_data_callback
        if callback is None:
            return
        try:
            callback()
        except Exception as err:
            self.log_error(f"Error in data callback: {err}", self.error_log_file)

    async def _pause_and_test_connection_async(self) -> None:
        """Disconnect, handshake, and optionally open the stream again."""
        console.print("[bold yellow]Pausing recording...[/bold yellow]")
        self._closing.set()
        self._stop = True
        if self.is_open:
            self.close()

        console.print("[bold cyan]🔌 CONNECTION TEST[/bold cyan]")
        await _wait_for_space_async(
            "Go to Ponemah 'Experiment Setup' and click 'Test' remote "
            "connection. Press Space when ready to test."
        )
        await asyncio.to_thread(test_ponemah_connection, self.host, self.port)
        await _wait_for_space_async(
            "Close the remote connection test window by pressing 'OK'. Press Space when done."
        )
        confirm_resume = await _ptk_yes_no_async("Resume recording? (y/n)", default=True)
        if not confirm_resume:
            console.print("[bold red]Recording not resumed.[/bold red]")
            self._active = False
            return

        await _wait_for_space_async(_READY_PROMPT)
        self._stop = False
        try:
            self.open()
        except RuntimeError as err:
            self.log_error(str(err), self.error_log_file)
            console.print("[bold red]Recording not resumed.[/bold red]")
            self._end_legacy_session()
            return
        console.print("[bold green]Recording resumed.[/bold green]")

    def _stop_keyboard_listener(self) -> None:
        """Ask the keyboard app to exit by clearing the session flags."""
        self._stop = True
        self._active = False

    def _keyboard_listener_loop(self) -> None:
        """Prompt-toolkit loop for E and T while a session is active."""
        bindings = KeyBindings()

        @bindings.add("e")
        def _on_end(event: KeyPressEvent) -> None:
            event.app.create_background_task(self._handle_key_async("e"))

        @bindings.add("t")
        def _on_test(event: KeyPressEvent) -> None:
            event.app.create_background_task(self._handle_key_async("t"))

        exit_requested = False

        def _stop_if_inactive(app: Application[None]) -> None:
            nonlocal exit_requested
            if not self._active and not exit_requested:
                exit_requested = True
                app.exit(result=None)

        app: Application[None] = Application(
            layout=Layout(Window(FormattedTextControl(""))),
            key_bindings=bindings,
            full_screen=False,
            refresh_interval=0.1,
            before_render=_stop_if_inactive,
        )
        app.run(in_thread=True, handle_sigint=False)

    async def _handle_key_async(self, key: str) -> None:
        """Confirm E or T and run the matching session action."""
        if key == "e":
            confirmed = await _ptk_yes_no_async(
                "Are you sure you want to stop recording? (y/n)", default=True
            )
            if not confirmed:
                return
            console.print("[bold green]Stopping recording...[/bold green]")
            self._skip_keyboard_join = True
            try:
                self.stop()
            finally:
                self._skip_keyboard_join = False
            return

        if key != "t":
            return
        confirmed = await _ptk_yes_no_async(
            "Pause recording to test connection? (y/n)", default=True
        )
        if confirmed:
            await self._pause_and_test_connection_async()

    @staticmethod
    def log_error(message: str, log_file: str | None = None) -> None:
        """Log ``message`` and append it to ``log_file`` when that path is set."""
        LOGGER.error(message)
        if log_file is None:
            return
        with Path(log_file).open("a", encoding="utf-8") as handle:
            handle.write(f"{message}\n")


__all__ = [
    "HOST",
    "PONEMAH_EXECUTABLE",
    "PORT",
    "Soho",
    "SohoChannel",
    "SohoSample",
    "open_ponemah",
    "test_ponemah_connection",
]
