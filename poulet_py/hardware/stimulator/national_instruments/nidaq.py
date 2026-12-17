try:
    from collections.abc import Sequence
    from threading import Lock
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
        _NIClockTask,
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
    tasks: Sequence[
        NIAnalogInputTask | NIDigitalInputTask | NIAnalogOutputTask | NIDigitalOutputTask
    ] = Field(...)
    clock_line: int | tuple[int, int] | None = Field(default=None)
    active_edge: Edge = Field(
        default=Edge.RISING, description="The active edge for sampling (RISING or FALLING)."
    )
    timeout: float | None = Field(
        default=None, gt=0, description="FINITE mode: seconds read_sample waits for a sample."
    )

    _read_clock_task: _NIClockTask = PrivateAttr()
    _read_tasks: list[NIAnalogInputTask | NIDigitalInputTask] = PrivateAttr(default_factory=list)
    _write_clock_task: _NIClockTask = PrivateAttr()
    _write_tasks: list[NIAnalogOutputTask | NIDigitalOutputTask] = PrivateAttr(default_factory=list)

    _internal_buffer: ndarray = PrivateAttr()
    _ts_buffer: ndarray = PrivateAttr()

    _claims: dict[int, list[NIAnalogOutputTask | NIDigitalOutputTask]] = PrivateAttr(
        default_factory=dict
    )
    _armed: set[int] = PrivateAttr(default_factory=set)
    _claims_lock: Lock = PrivateAttr(default_factory=Lock)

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
        for t in self._read_tasks:
            t._start()

        self._read_clock_task._start()

    def _stop_capture(self) -> None:
        self._read_clock_task._stop()

        for t in self._read_tasks:
            t._stop()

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
        if not any(t._accepts(stimulus) for t in self._write_tasks):
            return None

        return stimulus

    def _prepare_stimulus(self, stimulus: BaseStimulus) -> None:
        tasks = [t for t in self._write_tasks if t._accepts(stimulus)]

        with self._claims_lock:
            busy = {id(t) for ts in self._claims.values() for t in ts}

            if any(id(t) in busy for t in tasks):
                raise RuntimeError("An output task is already used by another running stimulus")

            if self._write_clock_task.hardware_clock and self._claims:
                raise RuntimeError(
                    "With a hardware write clock only one stimulus can run at a time"
                )

            self._claims[id(stimulus)] = tasks

        self._arm_outputs(stimulus)

    def _run_stimulus(self, stimulus: BaseStimulus) -> None:
        try:
            if id(stimulus) not in self._armed:
                self._arm_outputs(stimulus)

            self._fire(stimulus)

            if not stimulus.wait_state_end():
                self._wait_hw_done(stimulus)
        finally:
            self._halt_outputs(stimulus)

    def _cleanup_stimulus(self, stimulus: BaseStimulus) -> None:
        key = id(stimulus)
        if key not in self._claims:
            return

        try:
            self._halt_outputs(stimulus)
        finally:
            with self._claims_lock:
                self._claims.pop(key, None)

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
        tasks = self._claims[id(stimulus)]

        n = max(t._prepare(stimulus) for t in tasks)

        if self._write_clock_task.hardware_clock:
            self._write_clock_task._set_pulse_count(n)

            for t in tasks:
                t._start()
        self._armed.add(id(stimulus))

    def _fire(self, stimulus: BaseStimulus) -> None:
        if self._write_clock_task.hardware_clock:
            self._write_clock_task._start()
        else:
            for t in self._claims[id(stimulus)]:
                t._start()

    def _halt_outputs(self, stimulus: BaseStimulus) -> None:
        self._armed.discard(id(stimulus))

        if self._write_clock_task.hardware_clock:
            self._write_clock_task._stop()

        for t in self._claims.get(id(stimulus), []):
            t._zero_out_output()

    def _wait_hw_done(self, stimulus: BaseStimulus) -> None:
        outs = self._claims.get(id(stimulus), [])
        clock = self._write_clock_task._task if self._write_clock_task.hardware_clock else None

        while not stimulus.interrupted:
            if all(t.is_done for t in outs) and (clock is None or clock.is_task_done()):
                return
            precise_sleep(0.001)
