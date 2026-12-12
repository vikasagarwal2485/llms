import json
import logging

import httpx
import pytest

from classifier_model.llm_backend import LLMBackend, LLMConfig
from classifier_model.routing import RoutingError, validate_answer
from classifier_model.taxonomy import DEFAULT_PATH, load_taxonomy

TAX = load_taxonomy(DEFAULT_PATH)
GOOD = {"intent": "generation", "label": "draft", "difficulty": 0.4,
        "confidence": {"intent": 0.9, "label": 0.8, "difficulty": 0.7}}


def _completion(content):
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def fake(replies, seen=None, status=200, error=None):
    """A chat-completions endpoint answering `replies` in turn; records each request body in `seen`."""
    replies = list(replies)

    def handler(request):
        if seen is not None:
            seen.append({"url": str(request.url), "headers": dict(request.headers), "body": json.loads(request.content)})
        if status != 200:
            return httpx.Response(status, json={"error": error or {"type": "error"}})
        reply = replies.pop(0)
        return httpx.Response(200, json=_completion(reply if isinstance(reply, str) else json.dumps(reply)))

    return httpx.MockTransport(handler)


def backend(transport, **cfg):
    config = LLMConfig(**{"base_url": "http://ollama:11434", "model": "qwen3:8b", **cfg})
    return LLMBackend(config, TAX, transport=transport)


def test_chat_model_answer():
    seen = []
    answer = backend(fake([GOOD], seen)).route_one("Draft release notes for v2")
    validate_answer(TAX, answer)
    assert answer.intent.value == "generation" and answer.label.value == "draft"
    assert answer.difficulty.value == "moderate" and answer.difficulty.score == 0.4
    assert answer.source.backend == "llm" and answer.source.model == "qwen3:8b"
    body = seen[0]["body"]
    assert seen[0]["url"] == "http://ollama:11434/v1/chat/completions"
    assert body["temperature"] == 0 and body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"]["properties"]["intent"]["enum"] == list(TAX.intents)


def test_text_replies_are_parsed():
    reply = "<think>it is a draft</think>\n```json\n" + json.dumps(GOOD) + "\n```"
    assert backend(fake([reply])).route_one("x").label.value == "draft"


def test_off_taxonomy_reply_repaired():
    seen = []
    answer = backend(fake([{**GOOD, "intent": "math"}, GOOD], seen)).route_one("x")
    assert answer.intent.value == "generation"
    assert len(seen) == 2 and "intent 'math'" in seen[1]["body"]["messages"][-1]["content"]


@pytest.mark.parametrize("bad, field", [
    ({**GOOD, "intent": "math"}, "intent 'math'"),
    ({**GOOD, "intent": "chat"}, "not allowed for intent 'chat'"),
    ({**GOOD, "difficulty": 3}, "difficulty"),
    ({k: v for k, v in GOOD.items() if k != "confidence"}, "confidence"),
    ("I think it is a draft.", "not a JSON object"),
])
def test_off_taxonomy_reply_not_repaired(bad, field):
    with pytest.raises(RoutingError) as err:
        backend(fake([bad, bad])).route_one("x")
    assert err.value.status == 502 and field in err.value.message


def test_reasoning_model():
    seen = []
    answer = backend(fake([GOOD], seen), base_url="https://api.openai.com/v1", model="o3-mini",
                     reasoning=True).route_one("x")
    body = seen[0]["body"]
    assert "temperature" not in body and "max_tokens" not in body and body["max_completion_tokens"] > 0
    assert seen[0]["url"] == "https://api.openai.com/v1/chat/completions"
    assert answer.source.model == "o3-mini"


def test_timeout_is_504():
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(RoutingError) as err:
        backend(httpx.MockTransport(handler), timeout=0.5).route_one("x")
    assert err.value.status == 504


def test_config_spec_parsing():
    cfg = LLMConfig.parse("https://api.openai.com/v1#o3-mini#reasoning", api_key_env="OPENAI_API_KEY")
    assert (cfg.base_url, cfg.model, cfg.reasoning, cfg.api_key_env) == (
        "https://api.openai.com/v1", "o3-mini", True, "OPENAI_API_KEY")
    assert LLMConfig.parse("http://localhost:11434#qwen3:8b#effort=none").reasoning_effort == "none"
    with pytest.raises(ValueError):
        LLMConfig.parse("qwen3:8b")


def test_reasoning_effort_is_sent_when_set():
    seen = []
    backend(fake([GOOD], seen), reasoning_effort="none").route_one("x")
    assert seen[0]["body"]["reasoning_effort"] == "none"
    seen.clear()
    backend(fake([GOOD], seen)).route_one("x")
    assert "reasoning_effort" not in seen[0]["body"]


# ------------------------------------------------------------------ 3.2 credentials stay private
def test_key_never_echoed(monkeypatch, caplog):
    secret = "sk-test-very-secret-123"
    monkeypatch.setenv("ROUTE_TEST_KEY", secret)
    seen = []
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(RoutingError) as err:
            backend(fake([], seen, status=401, error={"type": "invalid_api_key", "message": f"bad key {secret}"}),
                    api_key_env="ROUTE_TEST_KEY").route_one("x")
    assert seen[0]["headers"]["authorization"] == f"Bearer {secret}"  # the key was sent...
    assert "authentication failed" in err.value.message and "401" in err.value.message
    assert secret not in err.value.message and secret not in caplog.text  # ...but never echoed


def test_missing_key_variable_is_503(monkeypatch):
    monkeypatch.delenv("ROUTE_UNSET_KEY", raising=False)
    with pytest.raises(RoutingError) as err:
        backend(fake([GOOD]), api_key_env="ROUTE_UNSET_KEY").route_one("x")
    assert err.value.status == 503 and "ROUTE_UNSET_KEY" in err.value.message
