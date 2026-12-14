"""Run the prototype with all network connections blocked inside Python.

Proves the pipeline needs no internet after setup: any attempt to open a
non-local socket raises immediately and fails the run.

Usage: uv run python scripts/run_offline.py INPUT [prototype options...]
"""

import socket
import sys
from pathlib import Path

_real_connect = socket.socket.connect
_attempts = []


def _guarded_connect(self, address):
    host = address[0] if isinstance(address, tuple) else str(address)
    if host not in ("127.0.0.1", "::1", "localhost"):
        _attempts.append(host)
        raise ConnectionRefusedError(f"EchoLingo offline guard blocked a connection to {address}")
    return _real_connect(self, address)


socket.socket.connect = _guarded_connect
socket.create_connection = lambda address, *a, **k: _guarded_connect(socket.socket(), address)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from echolingo.prototype import main  # noqa: E402

code = main(sys.argv[1:])
print(f"\nOffline guard: {len(_attempts)} blocked connection attempt(s) {sorted(set(_attempts))}")
sys.exit(code)
