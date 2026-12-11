try:
    from abc import ABC, abstractmethod
    from collections.abc import Sequence
    from typing import ClassVar, Self

    from nidaqmx import Task
    from nidaqmx.constants import (
        READ_ALL_AVAILABLE,
        WAIT_INFINITELY,
        Edge,
        LineGrouping,
        OverwriteMode,
        SampleTimingType,
        TaskMode,
    )
    from nidaqmx.constants import AcquisitionType as NIAcquisitionType
    from nidaqmx.stream_readers import AnalogMultiChannelReader, DigitalMultiChannelReader
    from nidaqmx.stream_readers._channel_reader_base import ChannelReaderBase
    from nidaqmx.stream_writers import AnalogMultiChannelWriter, DigitalMultiChannelWriter
    from nidaqmx.stream_writers._channel_writer_base import ChannelWriterBase
    from nidaqmx.utils import flatten_channel_string
    from numpy import empty, ndarray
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
    def is_running(self) -> bool:
        if self._task is None:
            return False

        return not self._task.is_task_done()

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
        self._task = Task()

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

        self._task.stop()
        self._has_started = False

    def _wait_until_done(self, timeout: float = 10.0) -> None:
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
            raise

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
    channels: Sequence[NIChannelT]

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    @property
    def channel_names(self) -> list[str]:
        return [ch.name for ch in self.channels]


type ReaderBound = ChannelReaderBase


class _NIInputTask[NIChannelT: NIChannelBound, NIReaderT: ReaderBound](_NIChannelTask[NIChannelT]):
    DTYPE: ClassVar[str]

    _reader: NIReaderT = PrivateAttr()
    _raw: ndarray = PrivateAttr()

    @property
    def available_samples(self) -> int:
        return self._reader._in_stream.avail_samp_per_chan

    @abstractmethod
    def _read_into(self, r: ndarray, n: int, timeout: float) -> int: ...

    def _setup_input_stream(self) -> None:
        if self._task is None:
            raise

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
            raise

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
    line_grouping: LineGrouping = Field(
        default=LineGrouping.CHAN_PER_LINE,
        description="How to group digital lines (CHAN_PER_LINE or CHAN_FOR_ALL_LINES).",
    )

    _reader: DigitalMultiChannelReader = PrivateAttr()

    def _init(self) -> None:
        self._set_task()
        if self._task is None:
            raise

        lines = [f"{self._device}/port{c.port}/line{c.line}" for c in self.channels]
        self._task.di_channels.add_di_chan(
            flatten_channel_string(lines), line_grouping=self.line_grouping
        )

        self._cfg_sample_clock()
        self._setup_input_stream()
        self._reader = DigitalMultiChannelReader(self._task.in_stream)

    def _read_into(self, r: ndarray, n: int, timeout: float) -> int:
        return self._reader.read_many_sample_port_uint32(
            r, number_of_samples_per_channel=n, timeout=timeout
        )


type WriterBound = ChannelWriterBase


class _NIOutputTask[NIChannelT: NIChannelBound, NIWriterT: WriterBound](_NIChannelTask[NIChannelT]):
    STIMULUS_TYPES: ClassVar[tuple[type[_NIBaseStimulus], ...]] = ()

    _writer: NIWriterT = PrivateAttr()

    @abstractmethod
    def _write(self, data: ndarray, timeout: float = WAIT_INFINITELY) -> None: ...

    def _accepts(self, stimulus: BaseStimulus) -> bool:
        if not isinstance(stimulus, _NIBaseStimulus):
            return False

        if stimulus.run_on_task is not None and isinstance(self, stimulus.run_on_task):
            return False

        if isinstance(stimulus, NICompositeStimulus):
            return bool(stimulus.stimuli) and all(self._accepts(s) for s in stimulus.stimuli)

        return isinstance(stimulus, self.STIMULUS_TYPES)

    def _prepare(self, stimulus: BaseStimulus) -> int:
        if self._task is None:
            raise RuntimeError(f"{self.name}: task is not open")

        self._stop()
        self._task.control(TaskMode.TASK_UNRESERVE)
        data = stimulus.build(self._clock.rate)
        n: int = data.shape[-1]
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

        self._stop()
        self._task.control(TaskMode.TASK_UNRESERVE)
        self._task.timing.samp_timing_type = SampleTimingType.ON_DEMAND
        self._task.write(self._zero_values(), auto_start=True)
        self._task.stop()


class NIAnalogOutputTask(_NIOutputTask[NIAnalogOutputChannel, AnalogMultiChannelWriter]):
    STIMULUS_TYPES = (NIAnalogBaseStimulus, NICompositeStimulus[NIAnalogBaseStimulus])

    channels: Sequence[NIAnalogOutputChannel] = Field(
        ..., description="List of analog output channel configurations."
    )

    _writer: AnalogMultiChannelWriter = PrivateAttr()

    def _init(self) -> None:
        self._set_task()
        if self._task is None:
            raise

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

    def _write(self, data: ndarray, timeout: float = WAIT_INFINITELY) -> None:
        self._writer.write_many_sample(data, timeout=timeout)


class NIDigitalOutputTask(_NIOutputTask[NIDigitalOutputChannel, DigitalMultiChannelWriter]):
    STIMULUS_TYPES = (NIDigitalBaseStimulus, NICompositeStimulus[NIDigitalBaseStimulus])

    channels: Sequence[NIDigitalOutputChannel] = Field(
        ..., description="List of digital output channel configurations."
    )
    line_grouping: LineGrouping = Field(
        default=LineGrouping.CHAN_PER_LINE,
        description="How to group digital lines (CHAN_PER_LINE or CHAN_FOR_ALL_LINES).",
    )

    _writer: DigitalMultiChannelWriter = PrivateAttr()

    def _init(self) -> None:
        self._set_task()
        if self._task is None:
            raise

        lines = [f"{self._device}/port{c.port}/line{c.line}" for c in self.channels]

        self._task.do_channels.add_do_chan(
            flatten_channel_string(lines), line_grouping=self.line_grouping
        )

        self._cfg_sample_clock()
        self._writer = DigitalMultiChannelWriter(self._task.out_stream)
        self._writer.auto_start = False
        self._zero_out_output()

    def _write(self, data: ndarray, timeout: float = WAIT_INFINITELY) -> None:
        self._writer.write_many_sample_port_uint32(data, timeout=timeout)
