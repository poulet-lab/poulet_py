try:
    from abc import ABC, abstractmethod
    from threading import Condition, Event, Thread
    from time import monotonic_ns
    from types import TracebackType
    from typing import Self

    from numpy import ndarray, zeros
    from pydantic import BaseModel, Field, PrivateAttr

    from poulet_py import LOGGER, AcquisitionType
    from poulet_py.stimulus.common import BaseStimulus
except ImportError as e:
    raise ImportError("""
Missing 'hardware' module. Install options:
- Module:       pip install poulet_py[hardware]
- Full:         pip install poulet_py[all]
""") from e


class BaseHardware(BaseModel, ABC):
    acquisition_type: AcquisitionType = Field(
        default=AcquisitionType.FINITE, description="Type of data acquisition, continuous or finite"
    )
    buffer_size: int = Field(default=100, description="Size of the internal sampling queue", ge=1)

    _is_open: bool = PrivateAttr(default=False)

    _buffer_idx: int = PrivateAttr(default=0)
    _buffer_needle: int = PrivateAttr(default=0)
    _buffer: ndarray = PrivateAttr()

    _acquisition_thread: Thread = PrivateAttr()
    _stop_acquisition_event: Event = PrivateAttr(default_factory=Event)
    _acquisition_condition: Condition = PrivateAttr(default_factory=Condition)
    _wake_at: int = PrivateAttr(1)
    _error: Exception | None = PrivateAttr(None)

    @abstractmethod
    def _get_sample_spec(self) -> list[tuple[str, str] | tuple[str, str, tuple[int, ...]]]: ...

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

    def stimulate(self, stimulus: BaseStimulus, *, wait: bool = False) -> None:
        "optional if hardware can stimulate"
        pass

    def stimulate_wait(self, timeout: float | None = None) -> bool:
        "optional stimulate wait mechanism"
        return False

    @property
    def is_open(self) -> bool:
        return self._is_open

    def open(self) -> None:
        if self._is_open:
            return

        self._is_open = True

        try:
            self._open()
            self._set_buffer()

            if self.acquisition_type == AcquisitionType.CONTINUOUS:
                self._start_capture()
                self._start_acquisition_thread()
        except Exception as e:
            self.close()
            raise RuntimeError(f"{type(self).__name__} Failed to open") from e

    def close(self) -> None:
        if not self._is_open:
            return

        self._is_open = False

        with self._acquisition_condition:
            self._acquisition_condition.notify_all()

        try:
            if self.acquisition_type == AcquisitionType.CONTINUOUS:
                self._stop_acquisition_thread()
                self._stop_capture()
        finally:
            self._close()
            self._release_buffer()

    def read_sample(self, timeout: float | None = None) -> ndarray | None:
        self._ensure_open()

        if self.acquisition_type == AcquisitionType.FINITE:
            self._start_capture()
            try:
                item = self._acquire_samples()
            finally:
                self._stop_capture()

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

        deadline = monotonic_ns() + int(timeout * 1e9) if timeout >= 0 else None

        if self.acquisition_type == AcquisitionType.FINITE:
            if n < 0 and timeout < 0:
                raise ValueError(
                    f"{type(self).__name__} For finite acquisition, "
                    "either n or timeout must be specified."
                )

            acquired = 0
            self._start_capture()
            try:
                while (n < 0 or acquired < n) and (deadline is None or monotonic_ns() < deadline):
                    item = self._acquire_samples()
                    if item is None:
                        break

                    self._samples_to_buffer(item[1], item[0])
                    acquired += 1
            finally:
                self._stop_capture()

        elif self.acquisition_type == AcquisitionType.CONTINUOUS:
            need = min(n if n > 0 else (1 if timeout >= 0 else 0), self.buffer_size - 1)
            with self._acquisition_condition:
                self._wake_at = max(need, 1)
                self._acquisition_condition.wait_for(
                    lambda: not self._is_open or self._buffer_idx - self._buffer_needle >= need,
                    timeout=timeout if timeout >= 0 else None,
                )

        with self._acquisition_condition:
            avail = self._buffer_idx - self._buffer_needle
            if avail <= 0:
                return 0

            count = avail if n < 0 else min(avail, n)

            size = self.buffer_size
            buffer = self._buffer
            needle = self._buffer_needle

            if count > size:
                needle = self._buffer_idx - size
                count = size

            count: int = min(count, len(data))

            start = needle % size
            end = start + count

            if end <= size:
                data[:count] = buffer[start:end]
            else:
                first = size - start
                data[:first] = buffer[start:]
                data[first:count] = buffer[: count - first]

            self._buffer_needle = needle + count

            return count

    def _ensure_open(self) -> None:
        if not self._is_open:
            if self._error is not None:
                raise RuntimeError(f"{type(self).__name__} Connection crashed") from self._error
            raise RuntimeError(f"{type(self).__name__} connection is not open. Call open() first.")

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
            # TODO
            if self._buffer_idx - self._buffer_needle >= self._wake_at:
                self._acquisition_condition.notify()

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
            LOGGER.exception(e)
            self._error = e
            self._is_open = False
            with self._acquisition_condition:
                self._acquisition_condition.notify_all()
            self._close()
            self._release_buffer()

    def __enter__(self) -> Self:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
