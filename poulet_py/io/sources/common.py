try:
    from abc import abstractmethod
    from collections.abc import Callable, Sequence
    from threading import Barrier, Event, Lock, Thread
    from typing import Literal

    from numpy import concatenate, ndarray, zeros
    from pydantic import Field, PrivateAttr

    from poulet_py import LOGGER
    from poulet_py.config import BaseClass
    from poulet_py.hardware import SAMPLE_SPEC
    from poulet_py.io import EventBus, SinkEvent
    from poulet_py.stimulus import BaseStimulus
    from poulet_py.utils.experiment import Trial
except ImportError as e:
    raise ImportError("""
Missing 'sources' module. Install options:
- Dedicated:    pip install poulet_py[sources]
- Module:       pip install poulet_py[io]
- Full:         pip install poulet_py[all]
""") from e


class BaseSource(BaseClass):
    name: str = Field(..., description="Name of the data source")
    trial_filter: Literal["all"] | tuple[type[BaseStimulus], ...] = Field(
        default="all",
        description="Filter this source to trigger on specific stimuli ,  or 'all' for all stimuli",
    )
    buffer_size: int = Field(default=100, description="Size of the circular buffer", ge=1)
    conversion_callback: (
        Callable[
            [
                ndarray
                | tuple[str | int | float | bool | bytes, ...]
                | dict[str, str | int | float | bool]
            ],
            ndarray
            | tuple[str | int | float | bool | bytes, ...]
            | dict[str, str | int | float | bool],
        ]
        | None
    ) = Field(default=None, description="Optional callback to convert the data before publishing")
    data_integrity_callback: (
        Callable[
            [
                ndarray
                | tuple[str | int | float | bool | bytes, ...]
                | dict[str, str | int | float | bool]
            ],
            bool,
        ]
        | None
    ) = Field(default=None, description="Optional callback to check the health of the data")
    data_integrity_raise: bool = Field(
        default=False, description="Whether to raise an error if data integrity check fails"
    )

    _bus: EventBus = PrivateAttr(default_factory=EventBus)
    _external_bus: bool = PrivateAttr(default=False)

    _lock: Lock = PrivateAttr(default_factory=Lock)
    _buffer: ndarray = PrivateAttr()
    _buffer_idx: int = PrivateAttr(default=0)
    _buffer_needle: int = PrivateAttr(default=0)
    _total_written: int = PrivateAttr(default=0)
    _last_published_written: int = PrivateAttr(default=0)

    _trial: Trial | None = PrivateAttr(default=None)
    _trial_thread: Thread = PrivateAttr()
    _publish_thread: Thread = PrivateAttr()
    _start_trial_event: Event = PrivateAttr(default_factory=Event)
    _done_trial_event: Event = PrivateAttr(default_factory=Event)
    _stop_thread: Event = PrivateAttr(default_factory=Event)
    _barrier: Barrier | None = PrivateAttr(default=None)

    @abstractmethod
    def _get_sample_spec(self) -> SAMPLE_SPEC: ...

    @abstractmethod
    def _open(self) -> None: ...

    @abstractmethod
    def _close(self) -> None: ...

    def _on_trial(self, trial: Trial) -> None:
        return

    def _on_stimuli(self, stimuli: Sequence[BaseStimulus]) -> None:
        return

    def _continuous_acquisition(self) -> None:
        return

    @property
    def has_crashed(self) -> bool:
        if (self._is_open and self._stop_thread.is_set()) or self._error is not None:
            return True
        return False

    @property
    def bus(self) -> EventBus:
        return self._bus

    @bus.setter
    def bus(self, value: EventBus) -> None:
        if self._is_open:
            raise RuntimeError(f"Cannot change bus while {self.name} is open")

        self._bus = value
        self._external_bus = True

    @property
    def barrier(self) -> Barrier | None:
        return self._barrier

    @barrier.setter
    def barrier(self, value: Barrier | None) -> None:
        self._barrier = value

    def open(self) -> None:
        if self._is_open:
            return

        if not self._external_bus:
            self.bus.open()

        self._open()
        self._set_buffer()

        self._stop_thread.clear()
        self._start_trial_event.clear()
        self._done_trial_event.clear()
        self._error = None

        self._trial_thread = Thread(
            target=self._trial_loop, daemon=True, name=f"{self.name}-trial-loop"
        )
        self._trial_thread.start()

        self._publish_thread = Thread(
            target=self._publish_loop, daemon=True, name=f"{self.name}-publish-loop"
        )
        self._publish_thread.start()

        self._is_open = True

    def close(self) -> None:
        if not self._is_open:
            return

        self._stop_thread.set()
        self._start_trial_event.set()

        if self._trial_thread.is_alive():
            self._trial_thread.join(timeout=5)

        if self._publish_thread.is_alive():
            self._publish_thread.join(timeout=5)

        self._close()

        while self._publish():
            continue

        self._del_buffer()

        if not self._external_bus:
            self.bus.close()

        self._is_open = False

    def start_trial(self, trial: Trial) -> bool:
        self._ensure_open()
        self._trial = trial

        self._done_trial_event.clear()
        self._start_trial_event.set()

        return True

    def wait(self) -> bool:
        res = self._done_trial_event.wait()
        self._ensure_open()
        return res

    def _ensure_buffer_size(self, n: int) -> None:
        with self._lock:
            if n > self.buffer_size:
                new_size = int(n * 1.5)
                LOGGER.warning(
                    f"{type(self).__name__} Incoming batch size ({n}) "
                    f"exceeds buffer_size ({self.buffer_size}). "
                    f"Automatically expanding circular buffer to {new_size} to prevent data loss."
                )
                spec = self._get_sample_spec()
                new_buffer = zeros(new_size, [("timestamp", "uint64"), *spec])

                current = self._buffer_idx
                needle = self._buffer_needle
                unread_count = current - needle

                if unread_count > 0:
                    unread_count = min(unread_count, self.buffer_size)
                    start_read = (current - unread_count) % self.buffer_size
                    end_read = current % self.buffer_size

                    if start_read < end_read:
                        new_buffer[:unread_count] = self._buffer[start_read:end_read]
                    else:
                        split_read = self.buffer_size - start_read
                        new_buffer[:split_read] = self._buffer[start_read:]
                        new_buffer[split_read:unread_count] = self._buffer[:end_read]

                self._buffer = new_buffer
                self.buffer_size = new_size
                self._buffer_needle = 0
                self._buffer_idx = unread_count

    def _set_buffer(self) -> None:
        spec = self._get_sample_spec()

        self._buffer = zeros(self.buffer_size, dtype=[("timestamp", "uint64"), *spec])
        self._buffer_idx = 0
        self._buffer_needle = 0

    def _del_buffer(self) -> None:
        buffer = getattr(self, "_buffer", None)
        if buffer is None:
            return

        del self._buffer
        self._buffer_idx = 0
        self._buffer_needle = 0

    def _write_sample(
        self,
        sample: tuple[str | int | float | bool | bytes, ...] | dict[str, str | int | float | bool],
    ) -> None:
        if self.conversion_callback is not None:
            s = self.conversion_callback(sample)
            if isinstance(s, ndarray):
                raise ValueError("conversion_callback must return a tuple or dict, not an ndarray")
            sample = s

        if self.data_integrity_callback is not None:
            if not self.data_integrity_callback(sample):
                if self.data_integrity_raise:
                    raise ValueError("Data integrity check failed for the written samples.")
                else:
                    LOGGER.warning("Data integrity check failed for the written samples.")

        with self._lock:
            idx = self._buffer_idx % self.buffer_size

            if isinstance(sample, dict):
                for k, v in sample.items():
                    self._buffer[k][idx] = v
            else:
                self._buffer[idx] = sample

            self._buffer_idx += 1

    def _write_samples(self, samples: ndarray) -> None:
        n = len(samples)
        if n == 0:
            return

        if self.conversion_callback is not None:
            s = self.conversion_callback(samples)
            if not isinstance(s, ndarray):
                raise ValueError("conversion_callback must return an ndarray when given an ndarray")
            samples = s

        if self.data_integrity_callback is not None:
            if not self.data_integrity_callback(samples):
                if self.data_integrity_raise:
                    raise ValueError("Data integrity check failed for the written samples.")
                else:
                    LOGGER.warning("Data integrity check failed for the written samples.")

        self._ensure_buffer_size(n)

        with self._lock:
            start = self._buffer_idx % self.buffer_size
            end = start + n

            if end <= self.buffer_size:
                self._buffer[start:end] = samples
            else:
                split = self.buffer_size - start
                remainder = (end % self.buffer_size) or self.buffer_size

                self._buffer[start:] = samples[:split]
                if remainder > 0:
                    self._buffer[:remainder] = samples[split:]

            self._buffer_idx += n

    def _filter_trial(self, trial: Trial) -> Sequence[BaseStimulus]:
        stimuli = trial.stimuli

        if isinstance(stimuli, BaseStimulus):
            stimuli = (stimuli,)

        if self.trial_filter == "all":
            return stimuli

        return tuple(st for st in stimuli if isinstance(st, self.trial_filter))

    def _publish(self) -> bool:
        chunk = self._get_new_chunk()

        if chunk is None or chunk.size == 0:
            return False

        self.bus.emit(SinkEvent(name=self.name, payload=chunk))

        return True

    def _get_new_chunk(self) -> ndarray | None:
        # TODO write in chunks
        with self._lock:
            current = self._buffer_idx
            last = self._buffer_needle

            if current == last:
                return None

            unread = current - last

            if unread > self.buffer_size:
                last = current - self.buffer_size

            start = last % self.buffer_size
            end = current % self.buffer_size

            chunk = (
                self._buffer[start:end]
                if start < end
                else concatenate(
                    (
                        self._buffer[start:],
                        self._buffer[:end],
                    )
                )
            )

            self._buffer_needle = current

            return chunk

    def _trial_loop(self) -> None:
        while not self._stop_thread.is_set():
            try:
                self._start_trial_event.wait()
                self._start_trial_event.clear()

                if self._stop_thread.is_set():
                    break

                if self._trial is None:
                    self._done_trial_event.set()
                    continue

                stimuli = self._filter_trial(self._trial)

                if self._barrier:
                    self._barrier.wait()

                if stimuli:
                    self._on_trial(self._trial)
                    self._on_stimuli(stimuli)
                    for st in stimuli:
                        st.wait_finished()

                self._done_trial_event.set()
            except Exception as e:
                LOGGER.exception(f"{type(self).__name__} trial thread crashed")
                self._error = e
                self._stop_thread.set()
            finally:
                self._done_trial_event.set()

    def _publish_loop(self) -> None:
        while not self._stop_thread.is_set():
            try:
                self._continuous_acquisition()
                self._publish()
                self._stop_thread.wait(0.01)
            except Exception as e:
                LOGGER.exception(f"{type(self).__name__} publish thread crashed")
                self._error = e
                self._stop_thread.set()
