try:
    from abc import ABC, abstractmethod
    from enum import StrEnum
    from threading import Condition, Event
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
    PRE_DELAY = "pre_delay"
    ACTIVE = "active"
    POST_DELAY = "post_delay"

    @property
    def next(self) -> "StimulusState":
        order = list(type(self))
        return order[(order.index(self) + 1) % len(order)]


class BaseStimulus(BaseModel, ABC):
    name: str | None = Field(default=None, description="Optional name of the stimulus")
    duration: int = Field(..., gt=0, description="Duration in ms")
    pre_delay: int = Field(default=0, ge=0, description="Pre-delay in ms")
    post_delay: int = Field(default=0, ge=0, description="Post-delay in ms")

    _state: StimulusState = PrivateAttr(default=StimulusState.STOPPED)
    _state_lengths: dict[StimulusState, int] = PrivateAttr(default_factory=dict)
    _idle: Event = PrivateAttr(default_factory=_new_set_event)
    _cond: Condition = PrivateAttr(default_factory=Condition)
    _t0_ns: int = PrivateAttr(default=0)
    _paused_at: int | None = PrivateAttr(default=None)
    _fresh: bool = PrivateAttr(default=True)
    _entered: bool = PrivateAttr(default=True)
    _changes: int = PrivateAttr(default=0)
    _seen: int = PrivateAttr(default=0)

    @model_validator(mode="after")
    def _validate(self) -> Self:
        if not self.name:
            self.name = type(self).__name__
        self._reset_lengths()
        return self

    @abstractmethod
    def build(self, *args: Any, **kwargs: Any) -> Any: ...

    @property
    def state(self) -> StimulusState:
        return self._state

    @state.setter
    def state(self, state: StimulusState) -> None:
        with self._cond:
            self._seek(state)

    @property
    def running(self) -> bool:
        return not self._idle.is_set()

    @property
    def stopped(self) -> bool:
        return self._state is StimulusState.STOPPED

    @property
    def paused(self) -> bool:
        return self._paused_at is not None

    @property
    def entered(self) -> bool:
        return self._entered

    @property
    def interrupted(self) -> bool:
        return self._changes != self._seen

    def start(self, state: StimulusState | None = None) -> None:
        with self._cond:
            if not self._idle.is_set():
                raise RuntimeError(f"{type(self).__name__} is already running")

            target = self._state if state is None else state
            if target is StimulusState.STOPPED:
                target = StimulusState.PRE_DELAY

            self._idle.clear()
            self._seek(target)

    def stop(self) -> None:
        with self._cond:
            self._state = StimulusState.STOPPED
            self._paused_at = None
            self._interrupt()
            self._idle.set()

    def delay(self, ms: int) -> bool:
        if ms < 0:
            raise ValueError(f"{type(self).__name__} ms must be >= 0")

        with self._cond:
            if self._state is not StimulusState.PRE_DELAY:
                return False

            self._state_lengths[StimulusState.PRE_DELAY] += ms * _MS
            self._interrupt()
            return True

    def pause(self) -> bool:
        with self._cond:
            if self._state is StimulusState.STOPPED or self._paused_at is not None:
                return False

            self._paused_at = monotonic_ns()
            self._interrupt()
            return True

    def resume(self) -> bool:
        with self._cond:
            if self._paused_at is None:
                return False

            self._t0_ns += monotonic_ns() - self._paused_at
            self._paused_at = None
            self._cond.notify_all()
            return True

    def next(self) -> StimulusState | None:
        with self._cond:
            self._cond.wait_for(lambda: self._paused_at is None)

            if self._state is StimulusState.STOPPED:
                self._idle.set()
                return None

            if self.interrupted:
                entered = self._fresh  # jump/start -> True; pause/delay -> False
            else:
                self._state = self._state.next
                entered = True

            while self._state is not StimulusState.STOPPED and not self._state_lengths[self._state]:
                self._state = self._state.next
                entered = True

            if self._state is StimulusState.STOPPED:
                self._idle.set()
                return None

            self._seen = self._changes
            self._fresh = False
            self._entered = entered
            return self._state

    def restart(self) -> bool:
        with self._cond:
            if self._state is StimulusState.STOPPED:
                return False

            self._seek(StimulusState.PRE_DELAY)
            return True

    def wait_finished(self, timeout: float | None = None) -> bool:
        return self._idle.wait(timeout)

    def wait_state_end(self, spin_ns: int = 2 * _MS) -> bool:
        if self._state is StimulusState.STOPPED:
            return True

        with self._cond:
            if self.interrupted:
                return True

            deadline = self._t0_ns
            for state, length in self._state_lengths.items():
                deadline += length

                if state is self._state:
                    break

            coarse = (deadline - spin_ns - monotonic_ns()) / 1e9
            if coarse > 0 and self._cond.wait_for(lambda: self.interrupted, coarse):
                return True

        while monotonic_ns() < deadline:
            if self.interrupted:
                return True

        return self.interrupted

    def _reset_lengths(self) -> None:
        self._state_lengths = {
            StimulusState.PRE_DELAY: self.pre_delay * _MS,
            StimulusState.ACTIVE: self.duration * _MS,
            StimulusState.POST_DELAY: self.post_delay * _MS,
        }

    def _seek(self, state: StimulusState) -> None:
        self._reset_lengths()
        self._paused_at = None
        self._state = state
        self._fresh = True

        elapsed = 0
        if state is not StimulusState.STOPPED:
            for s, length in self._state_lengths.items():
                if s is state:
                    break
                elapsed += length

        self._t0_ns = monotonic_ns() - elapsed
        self._interrupt()

    def _interrupt(self) -> None:
        self._changes += 1
        self._cond.notify_all()


class EmptyStimulus(BaseStimulus):
    def build(self) -> None:
        return None
