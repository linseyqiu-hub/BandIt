"""
A stuck Chroma (alive, but it never answers) must not hold a request forever.

No real Chroma needed: a small fake server answers the calls the client makes
when it connects, then never answers a collection request.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from conftest import closed_port_url, make_app
from core.chroma import get_collections
from core.lifespan import _connect_chroma

TIMEOUT_S = 0.5


@pytest.fixture
def stuck_chroma_port():
    release = threading.Event()               # lets waiting requests end after the test

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if "/collections" in self.path:
                release.wait(20)              # stuck: no answer
                return
            if "identity" in self.path:
                body = {"user_id": "", "tenant": "default_tenant",
                        "databases": ["default_database"]}
            elif "heartbeat" in self.path:
                body = {"nanosecond heartbeat": 1}
            else:                             # tenant and database checks
                body = {"id": "00000000-0000-0000-0000-000000000000",
                        "name": "default_database", "tenant": "default_tenant"}
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    release.set()
    server.shutdown()
    server.server_close()


@pytest.mark.anyio
async def test_stuck_chroma_stops_at_the_time_limit(stuck_chroma_port):
    app = make_app(closed_port_url())
    app.state.chroma_client = await _connect_chroma("127.0.0.1", stuck_chroma_port, TIMEOUT_S)

    start = time.perf_counter()
    with pytest.raises(httpx.TimeoutException):
        get_collections(app.state)            # the first Chroma call in /feedback
    waited = time.perf_counter() - start

    await app.state.redis.aclose()
    assert TIMEOUT_S * 0.9 <= waited < 5      # it waited, then gave up


@pytest.mark.anyio
async def test_ready_503_and_no_row_count_when_heartbeat_fails():
    class StuckChroma:
        asked_for_rows = False

        def heartbeat(self):
            raise httpx.ReadTimeout("no answer")

        def get_collection(self, name, embedding_function=None):
            self.asked_for_rows = True

    app = make_app(closed_port_url())
    app.state.chroma_client = chroma = StuckChroma()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        r = await c.get("/ready")
    await app.state.redis.aclose()

    assert r.status_code == 503
    assert r.json()["checks"]["chroma"] is False
    assert r.json()["checks"]["chroma_data"] is False
    assert chroma.asked_for_rows is False
