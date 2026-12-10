try:
    from abc import ABC, abstractmethod
    from types import TracebackType
    from typing import Self

    from pydantic import BaseModel, PrivateAttr
except ImportError as e:
    raise ImportError("""
Missing 'sources' module. Install options:
- Dedicated:    pip install poulet_py[sources]
- Module:       pip install poulet_py[io]
- Full:         pip install poulet_py[all]
""") from e


class BaseClass(BaseModel, ABC):
    _is_open: bool = PrivateAttr(default=False)
    _error: BaseException | None = PrivateAttr(default=None)

    @property
    def is_open(self) -> bool:
        return self._is_open

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    def _ensure_open(self) -> None:
        if not self._is_open:
            raise RuntimeError(f"{type(self).__name__} is not open. Call open() first.")
        self._raise_pending_error()

    def _raise_pending_error(self) -> None:
        err, self._error = self._error, None
        if err is not None:
            raise RuntimeError(f"{type(self).__name__} stimulus failed") from err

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
