"""Local TCP server that replays Ponemah length-prefixed frames."""

import socket
from struct import pack
from threading import Event, Lock, Thread
from time import sleep


def encode_frame(payload: str) -> bytes:
    """Prefix ``payload`` with its 2-byte big-endian length."""
    body = payload.encode("ascii")
    return pack(">H", len(body)) + body


class FakePonemah:
    """Accept localhost clients and send frames appended with ``add``.

    Each connection sends the current queue, then any frames appended while
    it stays open. ``drop_clients`` closes those sockets and keeps listening.
    ``close`` stops the listener.
    """

    def __init__(self) -> None:
        """Bind an ephemeral localhost port and start accepting."""
        self._pending: list[bytes] = []
        self._clients: list[socket.socket] = []
        self._generation = 0
        self._lock = Lock()
        self._closed = Event()
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(8)
        self._listener.settimeout(0.2)
        self.port = int(self._listener.getsockname()[1])
        self._thread = Thread(target=self._accept_loop, name="FakePonemah", daemon=True)
        self._thread.start()

    def add(self, payload: str) -> None:
        """Queue one ASCII payload."""
        with self._lock:
            self._pending.append(encode_frame(payload))

    def clear(self) -> None:
        """Drop frames that have not been copied to a connection yet."""
        with self._lock:
            self._pending.clear()
            self._generation += 1

    def drop_clients(self) -> None:
        """Close accepted sockets without stopping the listener."""
        with self._lock:
            clients = list(self._clients)
        for conn in clients:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def close(self) -> None:
        """Stop accepting connections."""
        self._closed.set()
        self.drop_clients()
        try:
            self._listener.close()
        except OSError:
            pass

    def _accept_loop(self) -> None:
        while not self._closed.is_set():
            try:
                conn, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn: socket.socket) -> None:
        sent = 0
        generation = 0
        with self._lock:
            self._clients.append(conn)
        try:
            with conn:
                while not self._closed.is_set():
                    with self._lock:
                        if generation != self._generation:
                            generation = self._generation
                            sent = 0
                        pending = self._pending[sent:]
                        sent = len(self._pending)
                    if not pending:
                        sleep(0.02)
                        continue
                    for packet in pending:
                        conn.sendall(packet)
        except OSError:
            return
        finally:
            with self._lock:
                if conn in self._clients:
                    self._clients.remove(conn)
