"""Live viewer fed with synthetic frames.

Run it by hand from the repository root. It is not part of the test suite.
"""

from time import sleep

from numpy import zeros

from poulet_py.utils.visualizers import Viewer

_FRAMES = 300
_BAR_WIDTH = 4


def main() -> None:
    """Open a window and slide a bright bar across a dark frame."""
    viewer = Viewer(
        title="Synthetic frames",
        fps=30,
        size=(720, 480),
        theme="dark",
    )
    viewer.open()
    try:
        step = 0
        while viewer.is_open and step < _FRAMES:
            frame = zeros((96, 128), dtype="float32")
            column = step % frame.shape[1]
            frame[:, column : column + _BAR_WIDTH] = 1.0
            if not viewer.add_data({"camera": frame}):
                break
            step += 1
            sleep(1.0 / 30.0)
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
