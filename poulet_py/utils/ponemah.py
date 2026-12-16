"""
Launch DSI Ponemah and probe its remote-connection handshake.

These helpers are not part of the SoHo sample stream. ``Soho`` re-exports
them so existing ``poulet_py.hardware.sensor.soho`` imports keep working.
"""

try:
    import socket
    from importlib import import_module
    from os.path import basename, exists
    from re import sub
    from subprocess import Popen, run
    from time import sleep
    from typing import Any

    from rich.console import Console

    from poulet_py import LOGGER
except ImportError as e:
    raise ImportError("""
Missing 'soho' helpers. Install options:
- Dedicated:    pip install poulet_py[soho]
- Module:       pip install poulet_py[hardware]
- Full:         pip install poulet_py[all]
""") from e

HOST = "localhost"
PORT = 6732
PONEMAH_EXECUTABLE = r"C:\\Ponemah\\PPP3.exe"

console = Console()

try:
    psutil_module: Any = import_module("psutil")
except ImportError:
    psutil_module = None


def test_ponemah_connection(host: str, port: int) -> bool:
    """
    Retry a Ponemah remote-connection test until the handshake matches.

    Parameters
    ----------
    host : str
        Ponemah address.
    port : int
        Ponemah TCP port.

    Returns
    -------
    bool
        True once the reply contains ``;;0`` or ``0;;``.
    """
    console.print("Testing remote connection with PONEMAH")
    while True:
        try:
            with socket.create_connection((host, port), timeout=1) as sock:
                sock.settimeout(1)
                raw = sock.recv(1024).decode("ascii", errors="ignore")
                clean = sub(r"[^ -~]", "", raw).strip()
                if ";;0" in clean or "0;;" in clean:
                    console.print("[bold green]Response successful[/bold green]")
                    return True
                console.print(f"[red]Unexpected response:[/red] {clean!r}")
        except OSError:
            console.print(
                "[red]Connection refused, start test in setup remote connection test[/red]"
            )
        sleep(1)


def open_ponemah(
    executable: str = PONEMAH_EXECUTABLE,
    wait_seconds: float = 4.0,
    *,
    run_as_admin: bool = True,
) -> bool:
    """
    Launch Ponemah when it is not already running.

    Parameters
    ----------
    executable : str
        Path to ``PPP3.exe``.
    wait_seconds : float
        Pause after a successful launch so the UI can open.
    run_as_admin : bool
        When true, launch with PowerShell ``Start-Process -Verb RunAs``.

    Returns
    -------
    bool
        True if Ponemah is already running or the launch succeeds.
    """
    name = basename(executable)
    if psutil_module is not None:
        for proc in psutil_module.process_iter(["name"]):
            if proc.info["name"] == name:
                console.print("[bold green]Ponemah already running.[/bold green]")
                return True

    if not exists(executable):
        message = f"Ponemah executable not found: {executable}"
        LOGGER.error(message)
        console.print(f"[red]{message}[/red]")
        return False

    try:
        if run_as_admin:
            run(  # noqa: S603
                [  # noqa: S607
                    "powershell",
                    "-Command",
                    f'Start-Process "{executable}" -Verb RunAs',
                ],
                check=True,
            )
        else:
            Popen(executable)  # noqa: S603
        LOGGER.info("Ponemah launched successfully")
        console.print("[bold green]Ponemah launched.[/bold green]")
        sleep(wait_seconds)
        return True
    except OSError as err:
        message = f"Failed to open Ponemah: {err}"
        LOGGER.error(message)
        console.print(f"[red]{message}[/red]")
        return False


__all__ = [
    "HOST",
    "PONEMAH_EXECUTABLE",
    "PORT",
    "open_ponemah",
    "test_ponemah_connection",
]
