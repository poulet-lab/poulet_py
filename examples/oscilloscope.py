"""Live oscilloscope fed with two synthetic signals.

Run it by hand from the repository root. It is not part of the test suite.
"""

from time import sleep

from numpy import arange, cos, empty, pi, sin

from poulet_py.utils.visualizers import Oscilloscope

_PACKETS = 100
_SAMPLES_PER_PACKET = 10
_SAMPLE_RATE = 100.0


def main() -> None:
    """Open a 10-second sweep and stream a sine and a cosine."""
    scope = Oscilloscope(
        title="Synthetic signals",
        duration=10.0,
        x_label="Time (s)",
        size=(960, 540),
        theme="dark",
    )
    scope.open()
    try:
        sample = 0
        sent = 0
        while scope.is_open and sent < _PACKETS:
            times = arange(sample, sample + _SAMPLES_PER_PACKET) / _SAMPLE_RATE
            packet = empty(
                times.size,
                dtype=[("t", "f8"), ("sine", "f4"), ("cosine", "f4")],
            )
            packet["t"] = times
            packet["sine"] = sin(2.0 * pi * times).astype("float32")
            packet["cosine"] = (0.5 * cos(2.0 * pi * 3.0 * times)).astype("float32")
            if not scope.add_data({"waves": packet}):
                break
            sample += _SAMPLES_PER_PACKET
            sent += 1
            sleep(0.05)
    finally:
        scope.close()


if __name__ == "__main__":
    main()
