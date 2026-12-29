"""Exercise the HTTP boundary without loading a checkpoint during test collection."""
import asyncio
import importlib
import sys
from unittest.mock import Mock

import httpx
import pytest

from minillm.inference import ContextLimitExceeded, GenerationResult


@pytest.fixture
def api(monkeypatch):
    for key in ("MODEL_PATH", "MODEL_NAME", "BACKEND", "CONTEXT_LENGTH"):
        monkeypatch.delenv("MINILLM_" + key, raising=False)
    factory = Mock()
    monkeypatch.setattr("minillm.inference.InferenceEngine", factory)
    server = importlib.import_module("minillm.server")
    factory.assert_called_once_with("models/qwen3-8b", backend="minillm", capacity=None)

    def request(path, **payload):
        async def send():
            transport = httpx.ASGITransport(app=server.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                if payload:
                    return await client.post(path, json=payload)
                return await client.get(path)
        return asyncio.run(send())

    yield request, factory.return_value.generate
    sys.modules.pop("minillm.server", None)


def test_http_history_usage_and_storage(api):
    request, generate = api
    generate.return_value = GenerationResult("The NBA", 20, 2, "length")
    assert request("/health").json()["status"] == "ok"
    model = request("/v1/models").json()["data"][0]["id"]
    assert model == "qwen3-8b"
    path = "/v1/responses"
    first = request(path, model=model, input="Team?", instructions="Brief", max_output_tokens=2).json()
    assert first["usage"]["total_tokens"] == 22
    assert first["status"] == "incomplete"
    assert first["incomplete_details"]["reason"] == "max_output_tokens"
    assert request(f"{path}/{first['id']}").json() == first
    generate.return_value = GenerationResult("Raptors", 24, 3, "stop")
    second = request(path, model=model, previous_response_id=first["id"], input="Which?", store=False).json()
    assert second["status"] == "completed"
    assert generate.call_args.kwargs["messages"] == [
        {"role": "user", "content": "Team?"},
        {"role": "assistant", "content": "The NBA"},
        {"role": "user", "content": "Which?"},
    ]
    assert request(f"{path}/{second['id']}").status_code == 404


def test_http_errors(api):
    request, generate = api
    path = "/v1/responses"
    args = dict(model="qwen3-8b", input="Hi")
    assert request(path, model="missing", input="Hi").status_code == 404
    assert request(path, **args, stream=True).status_code == 400
    assert request(path, **args, temperature=1).status_code == 400
    assert request(path, **args, max_output_tokens=0).status_code == 422
    generate.assert_not_called()
    generate.side_effect = ContextLimitExceeded
    assert request(path, **args).status_code == 400
