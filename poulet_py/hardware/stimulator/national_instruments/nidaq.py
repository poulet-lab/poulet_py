
try:
    from collections.abc import Sequence
    from time import monotonic_ns
    from typing import Self

    from nidaqmx.constants import WAIT_INFINITELY, Edge
    from nidaqmx.system import System
    from nidaqmx.system.system import DeviceCollection
    from numpy import ndarray, zeros
    from pydantic import Field, PrivateAttr, model_validator

    from poulet_py import (
        NIAnalogBaseStimulus,
        NIAnalogCompositeStimulus,
        NIDigitalBaseStimulus,
        NIDigitalCompositeStimulus,
    )
    from poulet_py.hardware import BaseHardware
    from poulet_py.hardware.stimulator.national_instruments.tasks import (
        NIAnalogInputTask,
        NIAnalogOutputTask,
        NIDigitalInputTask,
        NIDigitalOutputTask,
        _NIChannelTask,
        _NIClockTask,
        _NIInputTask,
        _NIOutputTask,
    )
    from poulet_py.stimulus import BaseStimulus
except ImportError as e:
    raise ImportError("""
Missing 'nidaq' module. Install options:
- Dedicated:    pip install poulet_py[nidaq]
- Submodule:    pip install poulet_py[daq]
- Module:       pip install poulet_py[hardware]
- Full:         pip install poulet_py[all]
""") from e


class NIDaQ(BaseHardware):
    device: str = Field(..., description='The device name (e.g., "Dev1") used by all tasks.')
    rate: float = Field(..., description="The sampling rate in Hz.")
    samps_per_chan: int = Field(
        ...,
        description="Number of samples per channel. On continuous sampling defines the buffer size",
    )
    tasks: Sequence[_NIChannelTask] = Field(...)
    clock_line: int | tuple[int, int] | None = Field(default=None)
    active_edge: Edge = Field(
        default=Edge.RISING, description="The active edge for sampling (RISING or FALLING)."
    )
    timeout: float | None = Field(
        default=None, gt=0, description="FINITE mode: seconds read_sample waits for a sample."
    )

    _read_clock_task: _NIClockTask = PrivateAttr()
    _read_tasks: list[_NIInputTask] = PrivateAttr(default_factory=list)
    _write_clock_task: _NIClockTask = PrivateAttr()
    _write_tasks: list[_NIOutputTask] = PrivateAttr(default_factory=list)

    _capacity: int = PrivateAttr(default=0)
    _capturing: bool = PrivateAttr(default=False)
    _internal_buffer: ndarray = PrivateAttr()

    @staticmethod
    def get_available_devices() -> Sequence[DeviceCollection]:
        return System.local().devices

    @model_validator(mode="after")
    def _validate_tasks(self) -> Self:
        self._create_clocks()

        names = []
        for t in self.tasks:
            t._device = self.device

            if t.name in names:
                raise RuntimeError("A task with the same name already exist")

            if isinstance(t, (NIAnalogInputTask, NIDigitalInputTask)):
                t._clock = self._read_clock_task
                self._read_tasks.append(t)

            if isinstance(t, (NIAnalogOutputTask, NIDigitalOutputTask)):
                t._clock = self._write_clock_task
                self._write_tasks.append(t)

            names.append(t.name)

        return self

    def stimulate(self, stimulus: BaseStimulus, *, wait: bool = False) -> None:
        self._ensure_open()

        for task in self._write_tasks:
            if isinstance(task, NIDigitalOutputTask) and isinstance(
                stimulus, (NIDigitalBaseStimulus, NIDigitalCompositeStimulus)
            ):
                task._write(stimulus.build(task._clock.rate))

            elif isinstance(task, NIAnalogOutputTask) and isinstance(
                stimulus, (NIAnalogBaseStimulus, NIAnalogCompositeStimulus)
            ):
                task._write(stimulus.build(task._clock.rate))
            task._start()

        self._write_clock_task._start()

        if wait:
            self.stimulate_wait()

    def stimulate_wait(self, timeout: float | None = None) -> bool:
        self._ensure_open()

        self._write_clock_task._wait_until_done(timeout or WAIT_INFINITELY)
        return True

    def _create_clocks(self) -> None:
        read_line = write_line = None

        if self.clock_line is not None:
            read_line = self.clock_line if isinstance(self.clock_line, int) else self.clock_line[0]
            write_line = self.clock_line if isinstance(self.clock_line, int) else self.clock_line[0]

        self._read_clock_task = _NIClockTask(
            line=read_line,
            rate=self.rate,
            active_edge=self.active_edge,
            samps_per_chan=self.samps_per_chan,
            acquisition_type=self.acquisition_type,
        )
        self._read_clock_task._device = self.device

        self._write_clock_task = _NIClockTask(
            line=write_line,
            rate=self.rate,
            active_edge=self.active_edge,
            samps_per_chan=self.samps_per_chan,
            acquisition_type=self.acquisition_type,
        )
        self._write_clock_task._device = self.device

    def _get_sample_spec(self) -> list[tuple[str, str] | tuple[str, str, tuple[int, ...]]]:
        return [(t.name, t.DTYPE, (t.n_channels,)) for t in self._read_tasks]

    def _open(self) -> None:
        self._read_clock_task._open()
        self._write_clock_task._open()

        for task in self.tasks:
            task._open()

    def _close(self) -> None:
        for task in self.tasks:
            task._close()

        self._read_clock_task._close()
        self._write_clock_task._close()

    def _start_capture(self) -> None:
        if self._capturing:
            return

        for t in self._read_tasks:
            t._start()

        self._read_clock_task._start()
        self._capturing = True

    def _stop_capture(self) -> None:
        self._read_clock_task._stop()

        for t in self._read_tasks:
            t._stop()

        self._capturing = False

    def _acquire_sample(self) -> tuple[int, ndarray] | None:
        ts = monotonic_ns()
        got = 0
        for task in self._read_tasks:
            got = task._read(self._internal_buffer)

        return ts, self._internal_buffer[:got]

    def _set_internal_buffer(self) -> None:
        spec = self._get_sample_spec()
        self._internal_buffer = zeros(self.samps_per_chan, dtype=[*spec])
