try:
    from collections.abc import Sequence
    from time import monotonic_ns
    from typing import Self

    from nidaqmx.constants import Edge
    from nidaqmx.system import System
    from nidaqmx.system.system import DeviceCollection
    from numpy import arange, mean, ndarray, zeros
    from pydantic import Field, PrivateAttr, model_validator

    from poulet_py import precise_sleep
    from poulet_py.hardware import SAMPLE_SPEC, BaseHardware, BaseStimulator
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


class NIDaQ(BaseHardware, BaseStimulator):
    device: str = Field(..., description='The device name (e.g., "Dev1") used by all tasks.')
    rate: float = Field(..., description="The sampling rate in Hz.")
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
    _active_outputs: list[_NIOutputTask] = PrivateAttr(default_factory=list)

    _capturing: bool = PrivateAttr(default=False)
    _internal_buffer: ndarray = PrivateAttr()
    _ts_buffer: ndarray = PrivateAttr()
    _armed: bool = PrivateAttr(default=False)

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

    def _get_sample_spec(self) -> SAMPLE_SPEC:
        return [
            (
                "data",
                [(t.name, [(ch.name, t.DTYPE) for ch in t.channels]) for t in self._read_tasks],
            )
        ]

    def _open(self) -> None:
        self._set_internal_buffer()
        self._read_clock_task._init()
        self._write_clock_task._init()

        for task in self.tasks:
            task._init()

        BaseStimulator._open(self)

    def _close(self) -> None:
        BaseStimulator._close(self)

        for task in self.tasks:
            task._deinit()

        self._read_clock_task._deinit()
        self._write_clock_task._deinit()
        self._release_internal_buffer()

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

    def _acquire_samples(self) -> tuple[ndarray, ndarray] | None:
        ts = []
        got = []
        for task in self._read_tasks:
            got.append(task._read(self._internal_buffer))
            ts.append(monotonic_ns())

        got = max(got)
        if got == 0:
            return

        timestamp = self._ts_buffer[:got] - self._ts_buffer[got - 1] + mean(ts)
        return timestamp, self._internal_buffer[:got]

    def _validate_stimulus(self, stimulus: BaseStimulus) -> BaseStimulus | None:
        # TODO task specific stimulus
        if not any(t._accepts(stimulus) for t in self._write_tasks):
            return None

        return stimulus

    def _prepare_stimulus(self, stimulus: BaseStimulus) -> None:
        self._active_outputs = [t for t in self._write_tasks if t._accepts(stimulus)]
        self._arm_outputs(stimulus)

    def _run_stimulus(self, stimulus: BaseStimulus) -> None:
        try:
            if not self._armed:
                self._arm_outputs(stimulus)

            self._fire()

            if not stimulus.wait_phase_end():
                self._wait_hw_done(stimulus)
        finally:
            self._halt_outputs()

    def _cleanup_stimulus(self, stimulus: BaseStimulus) -> None:  # noqa: ARG002
        self._halt_outputs()

    def _create_clocks(self) -> None:
        read_line = write_line = None

        if self.clock_line is not None:
            read_line = self.clock_line if isinstance(self.clock_line, int) else self.clock_line[0]
            write_line = self.clock_line if isinstance(self.clock_line, int) else self.clock_line[1]

        self._read_clock_task = _NIClockTask(
            line=read_line,
            rate=self.rate,
            active_edge=self.active_edge,
            samps_per_chan=self.buffer_size,
            acquisition_type=self.acquisition_type,
        )
        self._read_clock_task._device = self.device

        self._write_clock_task = _NIClockTask(
            line=write_line,
            rate=self.rate,
            active_edge=self.active_edge,
            samps_per_chan=self.buffer_size,
            acquisition_type=self.acquisition_type,
        )
        self._write_clock_task._device = self.device

    def _set_internal_buffer(self) -> None:
        spec = self._get_sample_spec()
        self._internal_buffer = zeros(self.buffer_size, dtype=spec[0][1])

        _ts = 1e9 / self.rate
        self._ts_buffer = arange(self.buffer_size) * _ts

    def _release_internal_buffer(self) -> None:
        buffer = getattr(self, "_internal_buffer", None)
        if buffer is not None:
            del self._internal_buffer

        buffer = getattr(self, "_ts_buffer", None)
        if buffer is not None:
            del self._ts_buffer

    def _arm_outputs(self, stimulus: BaseStimulus) -> None:
        n = max(t._prepare(stimulus) for t in self._active_outputs)
        self._write_clock_task._set_pulse_count(n)

        if self._write_clock_task.hardware_clock:
            for t in self._active_outputs:
                t._start()

        self._armed = True

    def _fire(self) -> None:
        if self._write_clock_task.hardware_clock:
            self._write_clock_task._start()
        else:
            for t in self._active_outputs:
                t._start()

    def _halt_outputs(self) -> None:
        self._armed = False
        self._write_clock_task._stop()

        for t in self._active_outputs:
            t._zero_out_output()

    def _wait_hw_done(self, stimulus: BaseStimulus) -> None:
        tasks = [t._task for t in self._active_outputs]
        if self._write_clock_task.hardware_clock:
            tasks.append(self._write_clock_task._task)

        while not stimulus.interrupted:
            if all(t is None or t.is_task_done() for t in tasks):
                return
            precise_sleep(0.001)
