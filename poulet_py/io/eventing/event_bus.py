try:
    from abc import abstractmethod
    from concurrent.futures import ThreadPoolExecutor

    from pydantic import Field, PrivateAttr

    from poulet_py.config import BaseClass
    from poulet_py.io import BaseEvent

except ImportError as e:
    raise ImportError("""
Missing 'event' module. Install options:
- Dedicated:    pip install poulet_py[event]
- Module:       pip install poulet_py[io]
- Full:         pip install poulet_py[all]
""") from e


class EventHandler(BaseClass):
    @abstractmethod
    def on_event(self, event: BaseEvent) -> None: ...


class EventBus(BaseClass):
    max_workers: int | None = Field(
        default=None, description="Maximum number of threads for handling events"
    )
    _subs: list[EventHandler] = PrivateAttr(default_factory=list)
    _executor: ThreadPoolExecutor = PrivateAttr()

    def subscribe(self, handler: EventHandler) -> None:
        self._ensure_open()
        self._subs.append(handler)

    def emit(self, event: BaseEvent) -> None:
        self._ensure_open()

        for handlers in self._subs:
            self._executor.submit(handlers.on_event, event)

    def open(self) -> None:
        if self._is_open:
            return

        self._executor = ThreadPoolExecutor(max_workers=self.max_workers)
        self._is_open = True

    def close(self) -> None:
        if not self._is_open:
            return

        self._executor.shutdown()
        del self._executor
        self._is_open = False
