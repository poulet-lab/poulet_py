try:
    from abc import ABC, abstractmethod
    from collections.abc import Callable, Sequence
    from enum import StrEnum
    from threading import Condition, Event, Lock, Thread
    from time import monotonic_ns

    from numpy import dtype, generic, ndarray, zeros
    from pydantic import Field, PrivateAttr

    from poulet_py import LOGGER
    from poulet_py.config import BaseClass
    from poulet_py.stimulus.common import BaseStimulus, StimulusState
except ImportError as e:
    raise ImportError("""
Missing 'hardware' module. Install options:
- Module:       pip install poulet_py[hardware]
- Full:         pip install poulet_py[all]
""") from e

type DTYPE = str | type[generic] | dtype | SAMPLE_SPEC
type STRUCTURED_FIELD = tuple[str, DTYPE] | tuple[str, DTYPE, tuple[int, ...]]
type SAMPLE_SPEC = list[STRUCTURED_FIELD]


class AcquisitionType(StrEnum):
    NONE = "None"
    CONTINUOUS = "continuous"
    FINITE = "finite"


class BaseHardware(BaseClass, ABC):
    acquisition_type: AcquisitionType = Field(
        default=AcquisitionType.FINITE, description="Type of data acquisition, continuous or finite"
    )
    buffer_size: int = Field(default=100, description="Size of the internal sampling queue", ge=1)

    _buffer_idx: int = PrivateAttr(default=0)
    _buffer_needle: int = PrivateAttr(default=0)
    _buffer: ndarray = PrivateAttr()

    _is_capturing: bool = PrivateAttr(default=False)
    _acquisition_thread: Thread = PrivateAttr()
    _stop_acquisition_event: Event = PrivateAttr(default_factory=Event)
    _acquisition_condition: Condition = PrivateAttr(default_factory=Condition)

    @abstractmethod
    def _get_sample_spec(self) -> SAMPLE_SPEC: ...

    @abstractmethod
    def _open(self) -> None: ...

    @abstractmethod
    def _close(self) -> None: ...

    @abstractmethod
    def _start_capture(self) -> None: ...

    @abstractmethod
    def _stop_capture(self) -> None: ...

    @abstractmethod
    def _acquire_samples(self) -> tuple[ndarray, ndarray] | None: ...

    @property
    def is_capturing(self) -> bool:
        return self._is_capturing

    def open(self) -> None:
        if self._is_open:
            return

        self._is_open = True

        try:
            self._open()
            self._set_buffer()

            if self.acquisition_type == AcquisitionType.CONTINUOUS:
                self.start_capture()
                self._start_acquisition_thread()
        except Exception as e:
            self.close()
            raise RuntimeError(f"{type(self).__name__} Failed to open") from e

    def close(self) -> None:
        if not self._is_open:
            return

        with self._acquisition_condition:
            self._acquisition_condition.notify_all()

        try:
            if self.acquisition_type == AcquisitionType.CONTINUOUS:
                self._stop_acquisition_thread()
                self.stop_capture()
        finally:
            self._close()
            self._release_buffer()
            self._is_open = False

    def start_capture(self) -> None:
        if self._is_capturing:
            return

        self._ensure_open()
        self._start_capture()
        self._is_capturing = True

    def stop_capture(self) -> None:
        if not self._is_capturing:
            return

        self._is_capturing = False
        self._ensure_open()
        self._stop_capture()

    def read_sample(self, timeout: float | None = None) -> ndarray | None:
        self._ensure_open()

        if self.acquisition_type == AcquisitionType.FINITE:
            item = self._acquire_samples()
            if item is not None:
                self._samples_to_buffer(item[1], item[0])

        with self._acquisition_condition:
            if self.acquisition_type == AcquisitionType.CONTINUOUS and timeout:
                self._acquisition_condition.wait_for(
                    lambda: self._buffer_idx != self._buffer_needle, timeout=timeout
                )

            if self._buffer_idx == self._buffer_needle:
                return None

            idx = (self._buffer_idx - 1) % self.buffer_size
            sample = self._buffer[idx].copy()
            self._buffer_needle = self._buffer_idx

        return sample

    def read_many_sample(self, data: ndarray, n: int = -1, timeout: float = -1) -> int:
        self._ensure_open()
        self._ensure_capturing()

        deadline = monotonic_ns() + int(timeout * 1e9) if timeout >= 0 else None

        if self.acquisition_type == AcquisitionType.FINITE:
            if n < 0 and timeout < 0:
                raise ValueError(
                    f"{type(self).__name__} For finite acquisition, "
                    "either n or timeout must be specified."
                )

            acquired = 0
            while (n < 0 or acquired < n) and (deadline is None or monotonic_ns() < deadline):
                item = self._acquire_samples()
                if item is None:
                    break

                self._samples_to_buffer(item[1], item[0])
                acquired += 1

        elif self.acquisition_type == AcquisitionType.CONTINUOUS:
            need = n if n > 0 else self.buffer_size
            need = min(need, self.buffer_size, len(data))

            with self._acquisition_condition:
                self._wait_for_samples(need, timeout if timeout >= 0 else None)
                self._acquisition_condition.wait_for(
                    lambda: not self._is_open or self._buffer_idx - self._buffer_needle >= need,
                    timeout=timeout if timeout >= 0 else None,
                )

        with self._acquisition_condition:
            needle = max(self._buffer_needle, self._buffer_idx - self.buffer_size)
            count = min(self._buffer_idx - needle, len(data))
            if n >= 0:
                count = min(count, n)

            start = needle % self.buffer_size
            end = start + count

            if end <= self.buffer_size:
                data[:count] = self._buffer[start:end]
            else:
                first = self.buffer_size - start
                data[:first] = self._buffer[start:]
                data[first:count] = self._buffer[: count - first]

            self._buffer_needle = needle + count

            return count

    def _ensure_capturing(self) -> None:
        if not self._is_capturing:
            raise RuntimeError(
                f"{type(self).__name__} is not capturing, use start_capture before read_sample"
            )

    def _set_buffer(self) -> None:
        spec = self._get_sample_spec()

        self._buffer = zeros(
            self.buffer_size,
            dtype=[("timestamp", "uint64"), *spec],
        )
        self._buffer_idx = 0
        self._buffer_needle = 0

    def _release_buffer(self) -> None:
        buffer = getattr(self, "_buffer", None)
        if buffer is None:
            return

        del self._buffer
        self._buffer_idx = 0
        self._buffer_needle = 0

    def _samples_to_buffer(self, samples: ndarray, timestamp: ndarray) -> None:
        n = samples.shape[0]

        with self._acquisition_condition:
            start = self._buffer_idx % self.buffer_size
            end = start + n

            if end <= self.buffer_size:
                self._buffer[start:end]["data"] = samples
                self._buffer[start:end]["timestamp"] = timestamp

            else:
                split = self.buffer_size - start
                remainder = (end % self.buffer_size) or self.buffer_size

                self._buffer[start:]["data"] = samples[:split]
                self._buffer[start:]["timestamp"] = timestamp[:split]
                if remainder > 0:
                    self._buffer[:remainder]["data"] = samples[split:]
                    self._buffer[:remainder]["timestamp"] = timestamp[split:]

            self._buffer_idx += n
            self._acquisition_condition.notify_all()

    def _wait_for_samples(self, need: int, timeout: float | None) -> None:
        self._acquisition_condition.wait_for(
            lambda: not self._is_open or self._buffer_idx - self._buffer_needle >= need,
            timeout,
        )
        self._ensure_open()

    def _start_acquisition_thread(self) -> None:
        try:
            self._stop_acquisition_event.clear()
            self._acquisition_thread = Thread(
                target=self._acquisition_thread_func,
                name=f"{type(self).__name__} Acquisition Thread",
                daemon=True,
            )
            self._acquisition_thread.start()
        except Exception as e:
            raise RuntimeError(f"{type(self).__name__} Acquisition thread failed to start") from e

    def _stop_acquisition_thread(self) -> None:
        thread = getattr(self, "_acquisition_thread", None)
        if thread is None:
            return

        self._stop_acquisition_event.set()
        thread.join(timeout=5)

        if thread.is_alive():
            LOGGER.warning(f"{type(self).__name__} Streaming thread did not stop gracefully")

        del self._acquisition_thread

        self._stop_acquisition_event.clear()

    def _acquisition_thread_func(self) -> None:
        try:
            while not self._stop_acquisition_event.is_set():
                samples = self._acquire_samples()
                if samples is not None:
                    self._samples_to_buffer(samples[1], samples[0])

        except Exception as e:
            LOGGER.exception(f"{type(self).__name__} Acquisition thread crashed")
            self._error = e
            self._is_open = False
            with self._acquisition_condition:
                self._acquisition_condition.notify_all()
            self._close()
            self._release_buffer()


class BaseStimulator(BaseClass):
    _stimuli: list[BaseStimulus] = PrivateAttr(default_factory=list)
    _workers: list[tuple[BaseStimulus, Thread]] = PrivateAttr(default_factory=list)
    _lock: Lock = PrivateAttr(default_factory=Lock)
    _wake: Event = PrivateAttr(default_factory=Event)
    _shutdown: Event = PrivateAttr(default_factory=Event)
    _thread: Thread | None = PrivateAttr(default=None)

    @property
    def stimulus_running(self) -> bool:
        return any(s.running for s in self._stimuli)

    def _validate_stimulus(self, stimulus: BaseStimulus) -> BaseStimulus | None:
        "Optional stimulus validation"
        return stimulus

    def _prepare_stimulus(self, stimulus: BaseStimulus) -> None:
        """Optional. Runs in the caller's thread after the busy check and before start(),
        so slow work (building/loading waveforms) doesn't consume pre_delay."""

    def _cleanup_stimulus(self, stimulus: BaseStimulus) -> None:
        """Optional. Runs on the worker after every run (finished, stopped, failed) and
        after a failed _prepare_stimulus. Must be idempotent."""

    @abstractmethod
    def _run_stimulus(self, stimulus: BaseStimulus) -> None:
        """Drive the output from stimulus.output_position_ms. Return at offset or as
        soon as stimulus.interrupted, always leaving the output off. May be called
        several times per run (after resume or restart)."""

    def open(self) -> None:
        if self._is_open:
            return

        self._is_open = True
        self._open()

    def close(self) -> None:
        if not self._is_open:
            return

        self._is_open = False
        self._close()

    def start_stimuli(self, stimuli: Sequence[BaseStimulus], *, wait: bool = False) -> None:
        self._ensure_open()

        valid = [st for s in stimuli if (st := self._validate_stimulus(s)) is not None]
        if not valid:
            return

        with self._lock:
            if any(s.running for s in valid):
                raise RuntimeError(f"{type(self).__name__} Stimulus already running")

            for st, w in self._workers:
                if not st.running:
                    w.join(5.0)
                    if w.is_alive():
                        raise RuntimeError(f"{type(self).__name__} Stimulus cleanup timed out")

            prepared: list[BaseStimulus] = []
            try:
                for st in valid:
                    prepared.append(st)
                    self._prepare_stimulus(st)
            except BaseException:
                for st in prepared:
                    self._cleanup_stimulus(st)
                raise

            for st in valid:
                st.start()

            self._stimuli = [s for s in self._stimuli if s.running] + valid
            self._workers = [(s, w) for s, w in self._workers if w.is_alive()]
            for st in valid:
                w = Thread(
                    target=self._stimulus_worker,
                    args=(st,),
                    daemon=True,
                    name=f"{type(self).__name__} stimulus {getattr(st, 'name', '')}",
                )
                self._workers.append((st, w))
                w.start()

        if wait:
            self.wait_stimulus()

    def stop_stimulus(self, timeout: float | None = None) -> None:
        for st in [s for s in self._stimuli if s.running]:
            st.stop()

        for st in self._stimuli:
            if not st.wait_finished(timeout):
                LOGGER.warning(f"{type(self).__name__} _run_stimulus did not return after stop")

    def wait_stimulus(self, timeout: float | None = None) -> bool:
        finished = all(st.wait_finished(timeout) for st in self._stimuli)
        if finished:
            self._raise_pending_error()
        return finished

    def pause_stimulus(self, stimulus: BaseStimulus | None = None) -> bool:
        return self._apply(lambda s: s.pause(), stimulus)

    def resume_stimulus(self, stimulus: BaseStimulus | None = None) -> bool:
        return self._apply(lambda s: s.resume(), stimulus)

    def restart_stimulus(self, stimulus: BaseStimulus | None = None) -> bool:
        return self._apply(lambda s: s.restart(), stimulus)

    def delay_stimulus(self, ms: int, stimulus: BaseStimulus | None = None) -> bool:
        return self._apply(lambda s: s.delay(ms), stimulus)

    def _apply(self, fn: Callable[[BaseStimulus], bool], stimulus: BaseStimulus | None) -> bool:
        targets = [stimulus] if stimulus is not None else list(self._stimuli)
        return bool(targets) and all(fn(s) for s in targets)

    def _open(self) -> None:
        self._stimuli.clear()
        self._workers.clear()

    def _close(self) -> None:
        self.stop_stimulus(timeout=5.0)
        for _, w in self._workers:
            w.join(5.0)
        self._workers.clear()

    def _stimulus_worker(self, stimulus: BaseStimulus) -> None:
        try:
            self._execute(stimulus)
        except Exception as e:
            if not stimulus.stopped:
                LOGGER.exception(f"{type(self).__name__} Stimulus execution failed")
                self._error = e
        finally:
            try:
                self._cleanup_stimulus(stimulus)
            except Exception as e:
                LOGGER.exception(f"{type(self).__name__} Stimulus cleanup failed")
                self._error = e
            finally:
                stimulus.stop()

    def _execute(self, stimulus: BaseStimulus) -> None:
        while (phase := stimulus.next()) is not None:
            if phase is StimulusState.ACTIVE:
                self._run_stimulus(stimulus)
            stimulus.wait_state_end()
