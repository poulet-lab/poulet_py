try:
    from collections.abc import Sequence
    from time import monotonic_ns
    from types import TracebackType
    from typing import Any, Self

    from numpydantic import NDArray
    from pydantic import BaseModel, Field, IPvAnyAddress, PrivateAttr
    from zmq import PUB, PULL, XPUB, XSUB, Context, Socket, proxy

    from poulet_py import SETTINGS
    from poulet_py.config.logging import LOGGER

except ImportError as e:
    raise ImportError("""
Missing 'event' module. Install options:
- Dedicated:    pip install poulet_py[event]
- Module:       pip install poulet_py[io]
- Full:         pip install poulet_py[all]
""") from e


class Event(BaseModel):
    timestamp: int = Field(default_factory=monotonic_ns, description="Timestamp of the event")
    name: str = Field(..., description="Name of the data source")
    tags: Sequence[str] = Field(default_factory=list)
    payload: NDArray[Any, Any] = Field(..., description="Data as a numpy array")
    meta: dict[str, Any] | None = Field(
        default=None, description="Additional metadata for the data packet"
    )


class MQBroker(BaseModel):
    ip: IPvAnyAddress = Field(default=SETTINGS.zeromq.ip)
    pub_port: int = Field(default=SETTINGS.zeromq.pub_port)
    sub_port: int = Field(default=SETTINGS.zeromq.sub_port)

    _context: Context = PrivateAttr()
    _pub_socket: Socket = PrivateAttr()
    _sub_socket: Socket = PrivateAttr()

    def open(self) -> None:
        try:
            self._context = Context()
            self._pub_socket = self._context.socket(XSUB)
            self._pub_socket.bind(f"tcp://{str(self.ip)}:{self.pub_port}")
            self._sub_socket = self._context.socket(XPUB)
            self._sub_socket.bind(f"tcp://{str(self.ip)}:{self.sub_port}")

            proxy(self._pub_socket, self._sub_socket)
        except Exception as e:
            self.close()
            LOGGER.exception(e)

    def close(self) -> None:
        if hasattr(self, "_pub_socket"):
            self._pub_socket.close()
        if hasattr(self, "_sub_socket"):
            self._sub_socket.close()
        if hasattr(self, "_context"):
            self._context.term()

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


class MQPublisher(BaseModel):
    ip: IPvAnyAddress = Field(default=SETTINGS.zeromq.ip)
    port: int = Field(default=SETTINGS.zeromq.pub_port)

    _context: Context = PrivateAttr()
    _socket: Socket = PrivateAttr()

    def open(self) -> None:
        self._context = Context()
        self._socket = self._context.socket(PUB)
        self._socket.connect(f"tcp://{str(self.ip)}:{self.port}")

    def close(self) -> None:
        if hasattr(self, "_socket"):
            self._socket.close()
        if hasattr(self, "_context"):
            self._context.term()

    def publish(self, event: Event) -> None:
        self._socket.send_json(event.model_dump_json())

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


class MQSubscriber(BaseModel):
    ip: IPvAnyAddress = Field(default=SETTINGS.zeromq.ip)
    port: int = Field(default=SETTINGS.zeromq.sub_port)

    _context: Context = PrivateAttr(default_factory=Context)
    _socket: Socket = PrivateAttr()

    def open(self) -> None:
        self._context = Context()

        self._socket = self._context.socket(PULL)
        self._socket.connect(f"tcp://{str(self.ip)}:{self.port}")

    def close(self) -> None:
        if hasattr(self, "_socket"):
            self._socket.close()
        if hasattr(self, "_context"):
            self._context.term()

    def receive(self) -> Event:
        data = self._socket.recv_json()
        event = Event.model_validate(data)
        return event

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


BROKER = MQBroker(
    ip=SETTINGS.zeromq.ip, pub_port=SETTINGS.zeromq.pub_port, sub_port=SETTINGS.zeromq.sub_port
)
