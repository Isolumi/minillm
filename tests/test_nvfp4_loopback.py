import pytest
from fastapi import FastAPI

from benchmarks.nvfp4.diagnostics.loopback import call, connection, summary


def test_local_requests_reuse_a_private_http_connection():
    app = FastAPI()
    seen = []

    @app.post("/v1/responses")
    def answer(data: dict):
        seen.append(data)
        return {"text": data["input"]}

    with connection(app) as client:
        body, ms = call(client, "test", "Hello", 8)
        assert body["text"] == "Hello" and ms > 0
        sock = client.sock
        assert sock is not None
        assert call(client, "test", "Next", 1)[0] == {"text": "Next"}
        assert client.sock is sock
    assert client.sock is None
    assert [item["max_output_tokens"] for item in seen] == [8, 1]
    assert all(item["store"] is False for item in seen)


def test_wall_time_includes_generation_and_charges_the_complete_reply():
    stats = summary(
        [
            {"visible_tokens": 1, "http_ms": 12, "generation_ms": 10},
            {"visible_tokens": 5, "http_ms": 18, "generation_ms": 15},
        ]
    )
    assert stats["http_tokens_s"] == 200
    assert stats["generation_tokens_s"] == 240
    assert stats["mean_overhead_ms"] == 2.5
    assert stats["overhead_fraction"] == pytest.approx(1 / 6)
