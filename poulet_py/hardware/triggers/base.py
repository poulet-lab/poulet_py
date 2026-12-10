try:
    from abc import abstractmethod
    from typing import Any

    from pydantic import Field

    from poulet_py.config import BaseClass
except ImportError as e:
    raise ImportError("""
Missing 'triggers' module. Install options:
- Dedicated:    pip install poulet_py[triggers]
- Module:       pip install poulet_py[hardware]
- Full:         pip install poulet_py[all]
""") from e


class BaseTrigger(BaseClass):
    """Abstract base class for trigger devices."""

    name: str = Field(default="", description="Name of the trigger device")
    timeout: float | None = Field(default=None, description="Timeout in seconds for waiting")

    @abstractmethod
    def _init(self) -> None: ...

    @abstractmethod
    def _close(self) -> None: ...

    @abstractmethod
    def _wait(self) -> bool: ...

    def model_post_init(self, context: Any, /) -> None:
        self._init()

    def wait(self) -> bool:
        return self._wait()

    def open(self) -> None:
        pass

    def close(self) -> None:
        self._close()
