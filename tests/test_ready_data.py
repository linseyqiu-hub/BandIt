"""
/ready must check that Chroma holds our data, not only that it answers,
and accepted requests must log the hashed client (to count users).

No Redis and no Chroma needed: Redis is a closed port, Chroma is a fake.
"""

import logging

import httpx
import pytest

from conftest import ESSAY, MIN_ROWS, QUESTION, closed_port_url, make_app
from scripts.ingest import wrong_counts

IP = "203.0.113.7"


async def get_ready(chroma_rows):
    app = make_app(closed_port_url(), chroma_rows=chroma_rows)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        response = await c.get("/ready")
    await app.state.redis.aclose()
    return response


@pytest.mark.anyio
async def test_ready_200_when_both_collections_have_enough_rows():
    r = await get_ready({"essays": MIN_ROWS, "questions": MIN_ROWS})
    assert r.status_code == 200
    assert r.json()["checks"]["chroma_data"] is True


@pytest.mark.anyio
@pytest.mark.parametrize("rows", [
    {"essays": 0, "questions": 0},                       # empty
    {"essays": MIN_ROWS, "questions": MIN_ROWS - 1},     # ingest stopped halfway
    {"essays": MIN_ROWS},                                # "questions" was never created
    {},                                                  # ingest never ran
])
async def test_ready_503_when_data_is_missing(rows):
    r = await get_ready(rows)
    assert r.status_code == 503
    assert r.json()["checks"]["chroma"] is True          # Chroma itself is alive
    assert r.json()["checks"]["chroma_data"] is False


@pytest.mark.anyio
async def test_accepted_request_logs_hashed_client_never_the_ip(caplog):
    app = make_app(closed_port_url())                    # Redis down → /score fails open
    transport = httpx.ASGITransport(app=app, client=(IP, 1234))
    with caplog.at_level(logging.INFO):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            r = await c.post("/score", json={"question": QUESTION, "essay": ESSAY})
    await app.state.redis.aclose()

    assert r.status_code == 200
    lines = [m for m in caplog.messages if m.startswith("request accepted")]
    assert len(lines) == 1
    assert "route=score client=" in lines[0]
    assert len(lines[0].split("client=")[1]) == 8
    assert IP not in caplog.text


def test_ingest_finds_wrong_counts():
    assert wrong_counts(1430, {"essays": 1430, "questions": 1430}) == {}
    assert wrong_counts(1430, {"essays": 1430, "questions": 500}) == {"questions": 500}
