try:
    from abc import ABC, abstractmethod
    from enum import StrEnum
    from threading import Event, Lock
    from time import monotonic_ns
    from typing import Any, Self

    from pydantic import BaseModel, Field, PrivateAttr, model_validator
except ImportError as e:
    raise ImportError("""
Missing 'stim' module. Install options:
- Module:       pip install poulet_py[stim]
- Full:         pip install poulet_py[all]
""") from e

_MS = 1_000_000


def _new_set_event() -> Event:
    e = Event()
    e.set()
    return e


class StimulusState(StrEnum):
    STOPPED = "stopped"
    STARTED = "started"
    PRE_DELAY = "pre_delay"
    POST_DELAY = "post_delay"


class BaseStimulus(BaseModel, ABC):
    name: str | None = Field(default=None, description="Optional name of the stimulus")
    duration: int = Field(..., gt=0, description="Duration in ms")
    pre_delay: int = Field(default=0, ge=0, description="Pre-delay in ms")
    post_delay: int = Field(default=0, ge=0, description="Post-delay in ms")

    _state: StimulusState = PrivateAttr(default=StimulusState.STOPPED)
    _stop_event: Event = PrivateAttr(default_factory=Event)
    _idle: Event = PrivateAttr(default_factory=_new_set_event)
    _lock: Lock = PrivateAttr(default_factory=Lock)
    _t0_ns: int = PrivateAttr(default=0)

    @model_validator(mode="after")
    def _validate_name(self) -> Self:
        if not self.name:
            self.name = type(self).__name__

        return self

    @abstractmethod
    def build(self, *args: Any, **kwargs: Any) -> Any: ...

    @property
    def state(self) -> StimulusState:
        return self._state

    @property
    def is_running(self) -> bool:
        return not self._idle.is_set()

    @property
    def stopped(self) -> bool:
        return self._stop_event.is_set()

    @property
    def onset_ns(self) -> int:
        return self._t0_ns + self.pre_delay * _MS

    @property
    def offset_ns(self) -> int:
        return self.onset_ns + self.duration * _MS

    @property
    def end_ns(self) -> int:
        return self.offset_ns + self.post_delay * _MS

    def arm(self) -> None:
        with self._lock:
            if not self._idle.is_set():
                raise RuntimeError(f"{type(self).__name__} is already running")
            self._stop_event.clear()
            self._idle.clear()
            self._t0_ns = monotonic_ns()

    def stop(self) -> None:
        with self._lock:
            self._stop_event.set()

    def finish(self) -> None:
        with self._lock:
            self._state = StimulusState.STOPPED
        self._idle.set()

    def wait_finished(self, timeout: float | None = None) -> bool:
        return self._idle.wait(timeout)

    def enter(self, state: StimulusState) -> bool:
        with self._lock:
            if self._stop_event.is_set():
                return False
            self._state = state
            return True

    def wait_until(self, deadline_ns: int, spin_ns: int = 2 * _MS) -> bool:
        coarse = (deadline_ns - spin_ns - monotonic_ns()) / 1e9
        if coarse > 0 and self._stop_event.wait(coarse):
            return True
        while monotonic_ns() < deadline_ns:
            if self._stop_event.is_set():
                return True
        return self._stop_event.is_set()


class EmptyStimulus(BaseStimulus):
    def build(self, *args: Any, **kwargs: Any) -> None:
        return None
