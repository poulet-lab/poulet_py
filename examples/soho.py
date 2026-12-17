"""Read a few seconds of DSI SoHo telemetry from a Ponemah that is already streaming.

Run this on the rig, from an environment where ``poulet_py`` is installed.
It is not part of the test suite and it does not launch Ponemah.

    python examples/soho.py
"""

from time import sleep

from rich.console import Console

from poulet_py.hardware.sensor.soho import HOST, PORT, Soho

HOLD_S = 5.0


def main() -> None:
    """Connect to the default Ponemah endpoint and print what arrived."""
    console = Console()
    console.print(f"Connecting to Ponemah at {HOST}:{PORT} for {HOLD_S:.0f} s.")
    with Soho() as soho:
        sleep(HOLD_S)
        sample = soho.read_sample(timeout=1.0)
        if sample is None:
            console.print("No sample in the ring buffer.")
        else:
            console.print(sample["data"])
    frame = soho.data
    if frame is None or frame.empty:
        console.print("No rows saved from this connection.")
        return
    console.print(f"Rows: {len(frame)}")
    console.print(frame.head())


if __name__ == "__main__":
    main()
