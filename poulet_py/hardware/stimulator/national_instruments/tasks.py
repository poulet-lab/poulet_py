try:
    from abc import ABC, abstractmethod
    from collections.abc import Callable, Sequence
    from threading import Event, Thread
    from typing import ClassVar, Self

    from nidaqmx import Task
    from nidaqmx.constants import (
        READ_ALL_AVAILABLE,
        WAIT_INFINITELY,
        Edge,
        LineGrouping,
        OverwriteMode,
        RegenerationMode,
        SampleTimingType,
        TaskMode,
    )
    from nidaqmx.constants import AcquisitionType as NIAcquisitionType
    from nidaqmx.stream_readers import AnalogMultiChannelReader, DigitalMultiChannelReader
    from nidaqmx.stream_readers._channel_reader_base import ChannelReaderBase
    from nidaqmx.stream_writers import AnalogMultiChannelWriter, DigitalMultiChannelWriter
    from nidaqmx.stream_writers._channel_writer_base import ChannelWriterBase
    from nidaqmx.utils import flatten_channel_string
    from numpy import array, ascontiguousarray, empty, ndarray, zeros
    from numpy.lib.recfunctions import unstructured_to_structured
    from pydantic import BaseModel, Field, PrivateAttr, model_validator

    from poulet_py.hardware import AcquisitionType
    from poulet_py.hardware.stimulator.national_instruments.channels import (
        NIAnalogInputChannel,
        NIAnalogOutputChannel,
        NIDigitalInputChannel,
        NIDigitalOutputChannel,
        _NIBaseChannel,
    )
    from poulet_py.stimulus import (
        BaseStimulus,
        NIAnalogBaseStimulus,
        NICompositeStimulus,
        NIDigitalBaseStimulus,
    )
    from poulet_py.stimulus.nidaq import _NIBaseStimulus
except ImportError as e:
    raise ImportError("""
Missing 'nidaq' module. Install options:
- Dedicated:    pip install poulet_py[nidaq]
- Submodule:    pip install poulet_py[daq]
- Module:       pip install poulet_py[hardware]
- Full:         pip install poulet_py[all]
""") from e

_BLOCK_SECONDS = 0.1


class _NIBaseTask(BaseModel, ABC):
    name: str = Field(default="", description="A descriptive name for the task.")

    _device: str = PrivateAttr()
    _task: Task | None = PrivateAttr(default=None)
    _has_started: bool = PrivateAttr(default=False)

    @property
    def is_done(self) -> bool:
        return self._task is None or self._task.is_task_done()

    @property
    def has_started(self) -> bool:
        return self._has_started

    @model_validator(mode="after")
    def _validate_tasks(self) -> Self:
        if not self.name:
            self.name = type(self).__name__

        return self

    @abstractmethod
    def _init(self) -> None: ...

    def _deinit(self) -> None:
        self._release_task()

    def _set_task(self) -> None:
        self._task = Task(new_task_name=self.name)

    def _release_task(self) -> None:
        if self._task is not None:
            self._task.close()
            self._task = None

    def _start(self) -> None:
        if self._has_started or self._task is None:
            return

        self._task.start()
        self._has_started = True

    def _stop(self) -> None:
        if not self._has_started or self._task is None:
            return

        try:
            self._task.stop()
        finally:
            self._has_started = False

    def _wait_until_done(self, timeout: float = WAIT_INFINITELY) -> None:
        if self._task is None:
            return

        self._task.wait_until_done(timeout=timeout)


class _NIClockTask(_NIBaseTask):
    rate: float = Field(..., description="The frequency of the clock signal in Hz.")
    line: int | None = Field(
        default=None, description="The counter line number to use (e.g., 0 for ctr0)."
    )
    active_edge: Edge = Field(default=Edge.RISING)
    samps_per_chan: int = Field(
        ...,
        description="Number of samples per channel. "
        "On continuous sampling defines the buffer size.",
    )
    acquisition_type: AcquisitionType = Field(
        AcquisitionType.FINITE, description="The acquisition type (FINITE or CONTINUOUS)."
    )

    _terminal: str = PrivateAttr(default="")

    @property
    def hardware_clock(self) -> bool:
        """False when clock_line is None (onboard sample clock, no counter task)."""
        return self._task is not None

    def _init(self) -> None:
        if self.line is None:
            return

        self._set_task()
        if self._task is None:
            raise RuntimeError(f"{self.name}: failed to create task")

        self._terminal = f"/{self._device}/Ctr{self.line}InternalOutput"

        self._task.co_channels.add_co_pulse_chan_freq(
            f"{self._device}/ctr{self.line}", freq=self.rate
        )

        self._task.timing.cfg_implicit_timing(
            sample_mode=self._to_ni_acquisition_type(), samps_per_chan=self.samps_per_chan
        )

    def _set_pulse_count(self, n: int) -> None:
        if self._task is None:
            return

        self._task.control(TaskMode.TASK_UNRESERVE)
        self._task.timing.cfg_implicit_timing(
            sample_mode=NIAcquisitionType.FINITE, samps_per_chan=n
        )

    def _to_ni_acquisition_type(self) -> NIAcquisitionType:
        if self.acquisition_type == AcquisitionType.FINITE:
            return NIAcquisitionType.FINITE
        if self.acquisition_type == AcquisitionType.CONTINUOUS:
            return NIAcquisitionType.CONTINUOUS

        raise RuntimeError("wrong acquisition type")


class _NIClockedTask(_NIBaseTask, ABC):
    _clock: _NIClockTask = PrivateAttr()

    def _cfg_sample_clock(self, samps_per_chan: int | None = None) -> None:
        if self._task is None:
            raise RuntimeError(f"{self.name}: task is not open")

        finite = samps_per_chan is not None
        self._task.timing.cfg_samp_clk_timing(
            rate=self._clock.rate,
            source=self._clock._terminal,
            active_edge=self._clock.active_edge,
            sample_mode=NIAcquisitionType.FINITE
            if finite
            else self._clock._to_ni_acquisition_type(),
            samps_per_chan=samps_per_chan if finite else self._clock.samps_per_chan,
        )


type NIChannelBound = _NIBaseChannel


class _NIChannelTask[NIChannelT: NIChannelBound](_NIClockedTask):
    DTYPE: ClassVar[str]

    channels: Sequence[NIChannelT]

    _channel_by_name: dict[str, NIChannelT] = PrivateAttr(default_factory=dict)

    @model_validator(mode="after")
    def _validate(self) -> Self:
        for ch in self.channels:
            self._channel_by_name[ch.name] = ch

        return self

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    @property
    def channel_names(self) -> list[str]:
        return [ch.name for ch in self.channels]

    def get_channel(self, ch: str) -> NIChannelT | None:
        return self._channel_by_name.get(ch)


type ReaderBound = ChannelReaderBase


class _NIInputTask[NIChannelT: NIChannelBound, NIReaderT: ReaderBound](_NIChannelTask[NIChannelT]):
    _reader: NIReaderT = PrivateAttr()
    _raw: ndarray = PrivateAttr()

    @property
    def available_samples(self) -> int:
        return self._reader._in_stream.avail_samp_per_chan

    @abstractmethod
    def _read_into(self, r: ndarray, n: int, timeout: float) -> int: ...

    def _setup_input_stream(self) -> None:
        if self._task is None:
            raise RuntimeError(f"{self.name}: task is not open")

        stream = self._task.in_stream
        stream.overwrite = OverwriteMode.OVERWRITE_UNREAD_SAMPLES

        if self._clock.acquisition_type == AcquisitionType.CONTINUOUS:
            stream.input_buf_size = self._clock.samps_per_chan

        capacity = max(1, min(self._clock.samps_per_chan, int(self._clock.rate * _BLOCK_SECONDS)))
        self._raw = empty(self.n_channels * capacity, dtype=self.DTYPE)

    def _read(
        self, dest: ndarray, n: int = READ_ALL_AVAILABLE, timeout: float = WAIT_INFINITELY
    ) -> int:
        if n == READ_ALL_AVAILABLE:
            n = self.available_samples

        n = min(n, self._raw.size // self.n_channels)
        if n == 0:
            return 0

        r = self._raw[: self.n_channels * n].reshape(self.n_channels, n)
        got = self._read_into(r, n, timeout)
        dest[self.name][:got] = unstructured_to_structured(r[:, :got].T, names=self.channel_names)
        return got


class NIAnalogInputTask(_NIInputTask[NIAnalogInputChannel, AnalogMultiChannelReader]):
    DTYPE: ClassVar[str] = "float64"

    channels: Sequence[NIAnalogInputChannel] = Field(
        ..., description="List of analog input channel configurations."
    )

    _reader: AnalogMultiChannelReader = PrivateAttr()

    def _init(self) -> None:
        self._set_task()
        if self._task is None:
            raise RuntimeError(f"{self.name}: failed to create task")

        for ch in self.channels:
            self._task.ai_channels.add_ai_voltage_chan(
                f"{self._device}/ai{ch.number}",
                name_to_assign_to_channel=ch.name,
                min_val=ch.min_val,
                max_val=ch.max_val,
                terminal_config=ch.terminal_config,
            )

        self._cfg_sample_clock()
        self._setup_input_stream()
        self._reader = AnalogMultiChannelReader(self._task.in_stream)

    def _read_into(self, r: ndarray, n: int, timeout: float) -> int:
        return self._reader.read_many_sample(r, number_of_samples_per_channel=n, timeout=timeout)


class NIDigitalInputTask(_NIInputTask[NIDigitalInputChannel, DigitalMultiChannelReader]):
    DTYPE: ClassVar[str] = "uint32"

    channels: Sequence[NIDigitalInputChannel] = Field(
        ..., description="List of digital input channel configurations."
    )

    _reader: DigitalMultiChannelReader = PrivateAttr()
    _bit_shifts: ndarray = PrivateAttr()

    def _init(self) -> None:
        self._set_task()
        if self._task is None:
            raise RuntimeError(f"{self.name}: failed to create task")

        lines = [f"{self._device}/port{c.port}/line{c.line}" for c in self.channels]
        self._task.di_channels.add_di_chan(
            flatten_channel_string(lines), line_grouping=LineGrouping.CHAN_PER_LINE
        )

        self._cfg_sample_clock()
        self._setup_input_stream()
        self._reader = DigitalMultiChannelReader(self._task.in_stream)
        self._bit_shifts = array([c.line for c in self.channels], dtype="uint32").reshape(-1, 1)

    def _read_into(self, r: ndarray, n: int, timeout: float) -> int:
        got = self._reader.read_many_sample_port_uint32(
            r, number_of_samples_per_channel=n, timeout=timeout
        )
        r[:, :got] >>= self._bit_shifts
        r[:, :got] &= 1
        return got


type WriterBound = ChannelWriterBase


class _NIOutputTask[NIChannelT: NIChannelBound, NIWriterT: WriterBound](_NIChannelTask[NIChannelT]):
    STIMULUS_TYPES: ClassVar[tuple[type[_NIBaseStimulus], ...]] = ()

    streaming: bool = Field(default=False)
    lookahead_ms: int = Field(default=50, ge=1)

    _data: ndarray = PrivateAttr()
    _cursor: int = PrivateAttr(default=0)
    _n: int = PrivateAttr(default=0)
    _lookahead_samples: int = PrivateAttr(default=0)
    _armed: bool = PrivateAttr(default=False)

    _modifier: Callable[[ndarray, int], None] | None = PrivateAttr(default=None)

    _writer: NIWriterT = PrivateAttr()

    _producer_stop: Event | None = PrivateAttr(default=None)
    _producer_thread: Thread | None = PrivateAttr(default=None)
    _producer_error: Exception | None = PrivateAttr(default=None)

    @abstractmethod
    def _write_chunk(self, chunk: ndarray, timeout: float) -> None: ...

    def set_modifier(
        self,
        fn: Callable[[ndarray, int], None] | None,
    ) -> None:
        """fn(chunk, start) edits chunk (channels x samples, 0/1) in place."""
        self._modifier = fn

    def _accepts(self, stimulus: BaseStimulus) -> bool:
        if not isinstance(stimulus, _NIBaseStimulus):
            return False

        if stimulus.run_on_task and stimulus.run_on_task != self.name:
            return False

        if stimulus.run_on_channel and stimulus.run_on_channel not in self.channel_names:
            return False

        if isinstance(stimulus, NICompositeStimulus):
            return bool(stimulus.stimuli) and all(self._accepts(s) for s in stimulus.stimuli)

        return isinstance(stimulus, self.STIMULUS_TYPES)

    def _prepare(self, stimulus: BaseStimulus) -> int:
        if self._task is None:
            raise RuntimeError(f"{self.name}: task is not open")

        self._stop()

        self._n = 0
        self._armed = False

        self._task.control(TaskMode.TASK_UNRESERVE)

        data = stimulus.build(self._clock.rate)

        if not isinstance(stimulus, NICompositeStimulus) and isinstance(stimulus, _NIBaseStimulus):
            d = zeros(
                (len(self.channels), data.shape[-1]),
                dtype=data.dtype,
            )

            if not stimulus.run_on_channel:
                raise RuntimeError(
                    "channel must be defined if not all explicitly added using NICompositeStimulus"
                )

            for i, ch in enumerate(self.channels):
                if stimulus.run_on_channel == ch.name:
                    d[i, :] = data
                    break

            data = d

        n = data.shape[-1]

        self._cfg_sample_clock(samps_per_chan=n)
        self._write(data)

        return n

    def _zero_values(self) -> list[float | int]:
        res = []

        for ch in self.channels:
            if isinstance(ch, NIAnalogOutputChannel):
                res.append(min(max(0.0, ch.min_val), ch.max_val))

            elif isinstance(ch, NIDigitalOutputChannel):
                res.append(False)

        return res

    def _zero_out_output(self) -> None:
        if self._task is None:
            return

        try:
            self._stop()
        finally:
            self._armed = False
            self._task.control(TaskMode.TASK_UNRESERVE)

            del self._task.out_stream.regen_mode
            del self._task.out_stream.output_buf_size

            self._task.timing.samp_timing_type = SampleTimingType.ON_DEMAND
            self._task.write(self._zero_values(), auto_start=True)
            self._task.stop()

    def _write(self, data: ndarray, timeout: float = WAIT_INFINITELY) -> None:
        if self._task is None:
            raise RuntimeError(f"{self.name}: task is not open")

        self._stop_paced_producer()

        self._data = data.astype(self.DTYPE, copy=True)
        self._cursor = 0
        self._n = data.shape[-1]
        self._producer_error = None

        rate = self._clock.rate

        out = self._task.out_stream

        out.regen_mode = RegenerationMode.DONT_ALLOW_REGENERATION

        if self.streaming:
            self._lookahead_samples = max(2, round(rate * self.lookahead_ms / 1000))
        else:
            self._lookahead_samples = self._n

        initial_size = min(self._n, self._lookahead_samples)
        out.output_buf_size = max(1, initial_size)
        self._write_next(initial_size, timeout)

        self._armed = True

    def _rearm(self) -> None:
        self._task.control(TaskMode.TASK_UNRESERVE)
        self._cfg_sample_clock(samps_per_chan=self._n)
        self._write(self._data)

    def _write_next(self, count: int, timeout: float) -> None:
        if count <= 0 or self._cursor >= self._n:
            return

        start = self._cursor
        end = min(start + count, self._n)

        chunk = self._data[:, start:end].copy()

        if chunk.shape[1] == 0:
            return

        if self._modifier is not None:
            self._modifier(chunk, start)

        self._write_chunk(chunk, timeout)

        self._cursor = end

    def _start_paced_producer(self) -> None:
        if not self.streaming:
            return

        if self._cursor >= self._n:
            return

        if self._producer_thread is not None:
            return

        self._producer_stop = Event()

        self._producer_thread = Thread(
            target=self._paced_producer,
            name=f"{self.name}-paced-producer",
            daemon=True,
        )

        self._producer_thread.start()

    def _stop_paced_producer(self) -> None:
        stop = self._producer_stop
        thread = self._producer_thread

        if stop is not None:
            stop.set()

        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

            if thread.is_alive():
                raise RuntimeError(
                    f"{self.name}: paced producer did not stop; a DAQmx write may still be blocked"
                )

        self._producer_thread = None
        self._producer_stop = None

    def _paced_producer(self) -> None:
        stop, task = self._producer_stop, self._task
        if stop is None or task is None:
            return

        min_write = max(2, self._lookahead_samples // 10)  # ~5 ms at the default

        try:
            while not stop.is_set() and self._cursor < self._n:
                ahead = self._cursor - task.out_stream.total_samp_per_chan_generated
                room = self._lookahead_samples - ahead

                if room >= min(min_write, self._n - self._cursor):
                    # Finite timeout: the thread must stay stoppable.
                    self._write_next(room, timeout=1.0)
                else:
                    stop.wait(0.001)
        except Exception as exc:
            self._producer_error = exc

    def _start(self) -> None:
        if self._has_started or self._task is None or self._n == 0:
            return

        if not self._armed:
            self._rearm()

        super()._start()
        self._armed = False
        self._start_paced_producer()

    def _stop(self) -> None:
        try:
            try:
                self._stop_paced_producer()
            finally:
                super()._stop()
        finally:
            error, self._producer_error = self._producer_error, None
            if error is not None:
                raise RuntimeError(f"{self.name}: paced producer failed") from error

    def _wait_until_done(self, timeout: float = WAIT_INFINITELY) -> None:
        try:
            super()._wait_until_done(timeout)
        except Exception:
            if self._producer_error is not None:
                raise RuntimeError(f"{self.name}: paced producer failed") from self._producer_error
            raise

    def _deinit(self) -> None:
        try:
            self._zero_out_output()
        finally:
            self._release_task()

    def _release_task(self) -> None:
        try:
            self._stop_paced_producer()
        finally:
            super()._release_task()
            self._n = 0
            self._armed = False


class NIAnalogOutputTask(_NIOutputTask[NIAnalogOutputChannel, AnalogMultiChannelWriter]):
    DTYPE: ClassVar[str] = "float64"
    STIMULUS_TYPES = (NIAnalogBaseStimulus, NICompositeStimulus[NIAnalogBaseStimulus])

    channels: Sequence[NIAnalogOutputChannel] = Field(
        ..., description="List of analog output channel configurations."
    )

    _writer: AnalogMultiChannelWriter = PrivateAttr()

    def _init(self) -> None:
        self._set_task()
        if self._task is None:
            raise RuntimeError(f"{self.name}: failed to create task")

        for ch in self.channels:
            self._task.ao_channels.add_ao_voltage_chan(
                f"{self._device}/ao{ch.number}",
                name_to_assign_to_channel=ch.name,
                min_val=ch.min_val,
                max_val=ch.max_val,
            )

        self._cfg_sample_clock()
        self._writer = AnalogMultiChannelWriter(self._task.out_stream)
        self._writer.auto_start = False
        self._zero_out_output()

    def _write_chunk(self, chunk: ndarray, timeout: float) -> None:
        self._writer.write_many_sample(ascontiguousarray(chunk), timeout=timeout)


class NIDigitalOutputTask(_NIOutputTask[NIDigitalOutputChannel, DigitalMultiChannelWriter]):
    DTYPE: ClassVar[str] = "uint32"
    STIMULUS_TYPES = (NIDigitalBaseStimulus, NICompositeStimulus[NIDigitalBaseStimulus])

    channels: Sequence[NIDigitalOutputChannel] = Field(
        ..., description="List of digital output channel configurations."
    )

    _writer: DigitalMultiChannelWriter = PrivateAttr()
    _byte_shifts: ndarray = PrivateAttr()

    def _init(self) -> None:
        self._set_task()
        if self._task is None:
            raise RuntimeError(f"{self.name}: failed to create task")

        lines = [f"{self._device}/port{c.port}/line{c.line}" for c in self.channels]
        self._task.do_channels.add_do_chan(
            flatten_channel_string(lines), line_grouping=LineGrouping.CHAN_PER_LINE
        )

        self._cfg_sample_clock()
        self._writer = DigitalMultiChannelWriter(self._task.out_stream)
        self._writer.auto_start = False
        self._byte_shifts = array([c.line for c in self.channels], dtype="uint32").reshape(-1, 1)
        self._zero_out_output()

    def _write_chunk(self, chunk: ndarray, timeout: float) -> None:
        self._writer.write_many_sample_port_uint32(
            ascontiguousarray(chunk << self._byte_shifts), timeout=timeout
        )
