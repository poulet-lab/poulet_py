try:
    from abc import abstractmethod
    from collections.abc import Sequence
    from typing import Any

    from numpy import (
        arange,
        arcsin,
        asarray,
        concatenate,
        cumsum,
        deg2rad,
        float64,
        ones,
        pi,
        sin,
        uint32,
        zeros,
    )
    from numpy.random import default_rng
    from numpy.typing import NDArray
    from pydantic import Field

    from poulet_py.stimulus import BaseStimulus
except ImportError as e:
    raise ImportError("""
Missing 'stim' module. Install options:
- Dedicated:    pip install poulet_py[nidaq]
- Module:       pip install poulet_py[stim]
- Full:         pip install poulet_py[all]
""") from e


class _NIBaseStimulus(BaseStimulus):
    run_on_task: str | None = Field(default=None)
    run_on_channel: str | None = Field(
        default=None, description="Channel name to drive; None drives all channels of the task."
    )

    def build(self, rate: float) -> NDArray:
        if rate <= 0:
            raise ValueError(f"{type(self).__name__} Sampling rate must be positive")

        samples = int(self.duration * rate / 1000)
        if samples <= 0:
            raise ValueError(
                f"{type(self).__name__} Stimulus duration {self.duration} on sample rate {rate} "
                "produce less than one sample"
            )
        signal = self._generate(samples, rate)

        return signal.reshape((1, -1))

    @abstractmethod
    def _generate(self, samples: int, rate: float) -> NDArray: ...


class NIAnalogBaseStimulus(_NIBaseStimulus):
    pass


class NIConstantAnalogStimulus(NIAnalogBaseStimulus):
    amplitude: float = Field(1.0, description="", ge=0)

    def _generate(self, samples: int, rate: float) -> NDArray[float64]:
        y = ones(samples) * self.amplitude
        return y


class NISineAnalogStimulus(NIAnalogBaseStimulus):
    frequency: float = Field(..., gt=0)
    amplitude: float = Field(default=1.0, description="", ge=0)
    phase: float = Field(default=0.0)

    def _generate(self, samples: int, rate: float) -> NDArray[float64]:
        omega = 2 * pi * self.frequency
        y = arange(samples) / rate
        y = self.amplitude * sin(omega * y + deg2rad(self.phase))
        return y


class NISquareAnalogStimulus(NIAnalogBaseStimulus):
    frequency: float = Field(..., gt=0)
    amplitude: float = Field(default=1.0)
    duty_cycle: float = Field(default=0.5, ge=0, le=1)

    def _generate(self, samples: int, rate: float) -> NDArray[float64]:
        period = 1 / self.frequency
        y = arange(samples) / rate
        y = (self.amplitude * ((y % period) < (self.duty_cycle * period))).astype(float64)
        return y


class NITriangleAnalogStimulus(NIAnalogBaseStimulus):
    frequency: float = Field(..., gt=0)
    amplitude: float = Field(default=1.0)

    def _generate(self, samples: int, rate: float) -> NDArray[float64]:
        y = arange(samples) / rate
        y = self.amplitude * (2 / pi) * arcsin(sin(2 * pi * self.frequency * y))
        return y


class NISawAnalogStimulus(NIAnalogBaseStimulus):
    frequency: float = Field(..., gt=0)
    amplitude: float = Field(default=1.0)

    def _generate(self, samples: int, rate: float) -> NDArray[float64]:
        y = arange(samples) / rate
        y = self.amplitude * (2 * (y * self.frequency % 1) - 1)
        return y


class NIPulseAnalogStimulus(NIAnalogBaseStimulus):
    pulse_width: int = Field(..., gt=0)
    amplitude: float = Field(default=1.0)

    def _generate(self, samples: int, rate: float) -> NDArray[float64]:
        samples = int(self.pulse_width * rate / 1000)
        y = zeros(samples)
        y[:samples] = self.amplitude
        return y


class NIPulseTrainAnalogStimulus(NIAnalogBaseStimulus):
    pulse_width: int = Field(..., gt=0)
    pulse_interval: int = Field(..., gt=0)
    amplitude: float = Field(default=1.0)

    def _generate(self, samples: int, rate: float) -> NDArray[float64]:
        width = int(self.pulse_width * rate / 1000)
        interval = int(self.pulse_interval * rate / 1000)

        y = arange(samples)
        y = (y % interval) < width
        y = self.amplitude * y.astype(float)
        return y


class NIChirpAnalogStimulus(NIAnalogBaseStimulus):
    f_start: float = Field(..., gt=0)
    f_end: float = Field(..., gt=0)
    amplitude: float = Field(default=1.0)

    def _generate(self, samples: int, rate: float) -> NDArray[float64]:
        y = arange(samples) / rate

        dt = 1 / rate
        sweep = self.f_start + (self.f_end - self.f_start) * (y / y[-1])
        phase = 2 * pi * cumsum(sweep) * dt

        y = self.amplitude * sin(phase)
        return y


class NIWhiteNoiseAnalogStimulus(NIAnalogBaseStimulus):
    amplitude: float = Field(default=1.0)
    std: float = Field(default=0.1, ge=0)
    seed: int | None = Field(default=None)

    def _generate(self, samples: int, rate: float) -> NDArray[float64]:
        rng = default_rng(self.seed)
        return self.amplitude * rng.normal(0, self.std, samples)


class NIArbitraryAnalogStimulus(NIAnalogBaseStimulus):
    waveform: Sequence[float] = Field(...)

    def _generate(self, samples: int, rate: float) -> NDArray[float64]:
        waveform = asarray(self.waveform, dtype=float64)

        if waveform.size == 0:
            raise ValueError(f"{type(self).__name__} Waveform cannot be empty")

        y = waveform[arange(samples) % waveform.size]
        return y


class NISteppedAnalogStimulus(NIAnalogBaseStimulus):
    step_values: Sequence[float] = Field(...)
    step_durations: Sequence[int] = Field(...)

    def _generate(self, samples: int, rate: float) -> NDArray[float64]:
        y = zeros(samples, dtype=float64)

        cursor = 0
        for value, duration in zip(self.step_values, self.step_durations, strict=True):
            width = int(duration * rate / 1000)
            end = min(cursor + width, samples)

            y[cursor:end] = value
            cursor = end

            if cursor >= samples:
                break

        return y


class NIDigitalBaseStimulus(_NIBaseStimulus):
    pass


class NIConstantDigitalStimulus(NIDigitalBaseStimulus):
    active: bool = Field(default=True)

    def _generate(self, samples: int, rate: float) -> NDArray[uint32]:
        y = ones(samples, dtype=uint32) if self.active else zeros(samples, dtype=uint32)
        return y


class NIPulseDigitalStimulus(NIDigitalBaseStimulus):
    pulse_width: int = Field(..., description="in ms")

    def _generate(self, samples: int, rate: float) -> NDArray[uint32]:
        width_samples = int(self.pulse_width * rate / 1000)
        y = zeros(samples, dtype=uint32)
        y[:width_samples] = 1
        return y


class NIPulseTrainDigitalStimulus(NIDigitalBaseStimulus):
    pulse_width: int = Field(..., description="in ms")
    pulse_interval: int = Field(..., description="in ms")

    def _generate(self, samples: int, rate: float) -> NDArray[uint32]:
        width_samples = int(self.pulse_width * rate / 1000)
        interval_samples = int(self.pulse_interval * rate / 1000)
        period = width_samples + interval_samples
        y = arange(samples)
        y = ((y % period) < width_samples).astype(uint32)
        return y


type NIStimulusBound = NIAnalogBaseStimulus | NIDigitalBaseStimulus


class NICompositeStimulus[NIStimulusType: NIStimulusBound](_NIBaseStimulus):
    stimuli: Sequence[NIStimulusType] = Field(...)

    def model_post_init(self, context: Any, /) -> None:
        for stim in self.stimuli:
            stim.post_delay = self.post_delay
            stim.pre_delay = self.pre_delay
            stim.duration = self.duration

    def build(self, rate: float) -> NDArray:
        if rate <= 0:
            raise ValueError(f"{type(self).__name__} Sampling rate must be positive")

        return concatenate([stim.build(rate) for stim in self.stimuli], axis=0)

    def _generate(self, samples: int, rate: float) -> NDArray:
        pass
