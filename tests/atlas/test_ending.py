"""A program that ends while the index is still reading: it ends, soon, and keeps what it could finish."""

import http.server
import subprocess
import sys
import textwrap
import threading

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from agentmap.atlas import remote

# What street does: ask in a daemon thread, wait a moment, go on without the answer.
PROGRAM = """
import sys, threading, time
import httpx, pyarrow.parquet as pq
from pathlib import Path
from agentmap.atlas import remote
from agentmap.core import AgentMapError

remote.GRACE_S = float(sys.argv[3])

def ask():
    try:
        with remote.at_work():
            file = remote.RemoteFile(sys.argv[1], httpx.Client(trust_env=False, timeout=60))
            def read(group):
                return pq.ParquetFile(file, pre_buffer=True).read_row_group(group).num_rows
            Path(sys.argv[2]).write_text(str(sum(remote.each(read, [0], 2))))
    except AgentMapError as e:
        print(e, file=sys.stderr, flush=True)

threading.Thread(target=ask, daemon=True).start()
time.sleep(0.6)
print("answered", flush=True)
"""


@pytest.fixture
def slow(tmp_path):
    """A server that hands out a Parquet file, waiting `slow.wait` seconds before every range."""
    pq.write_table(pa.table({"a": np.random.default_rng(1).random(200_000)}), tmp_path / "f.parquet")
    body = (tmp_path / "f.parquet").read_bytes()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self):  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()

        def do_GET(self):  # noqa: N802
            server.over.wait(server.wait)
            a, b = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
            self.send_response(206)
            self.send_header("Content-Length", str(b + 1 - a))
            self.end_headers()
            self.wfile.write(body[a : b + 1])

        def log_message(self, *a):
            pass

    class Server(http.server.ThreadingHTTPServer):
        daemon_threads = True

        def handle_error(self, *a):  # the program hangs up in the middle; that is the point
            pass

    server = Server(("127.0.0.1", 0), Handler)
    server.over = threading.Event()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.over.set()
    server.shutdown()
    server.server_close()


def run(server, out, grace):
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(PROGRAM), f"http://127.0.0.1:{server.server_port}/f", str(out), str(grace)],
        capture_output=True, text=True, timeout=50,
    )  # fmt: skip


def test_a_reading_that_takes_too_long_does_not_hold_the_program(slow, tmp_path):
    slow.wait = 45
    done = run(slow, tmp_path / "kept", 0.5)
    assert done.returncode == 0 and done.stdout == "answered\n"
    assert "the program is ending" in done.stderr and not (tmp_path / "kept").exists()


def test_a_reading_that_is_nearly_done_is_kept(slow, tmp_path):
    slow.wait = 0.7
    done = run(slow, tmp_path / "kept", 40)
    assert done.returncode == 0 and (tmp_path / "kept").read_text() == "200000"


def test_each_keeps_the_order_and_raises_the_first_error():
    assert remote.each(lambda n: n * 2, range(9), 4) == [n * 2 for n in range(9)]
    with pytest.raises(ZeroDivisionError):
        remote.each(lambda n: 1 / n, [2, 1, 0], 2)
