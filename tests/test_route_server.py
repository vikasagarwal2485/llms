"""`GET /taxonomy` and `POST /route` (request-routing spec)."""

import copy
import json

import httpx
import pytest
import torch
from fastapi.testclient import TestClient

from common import GPTModel
from classifier_model.bundle import save_bundle
from classifier_model.llm_backend import LLMConfig
from classifier_model.routing import RoutingAnswer
from classifier_model.server import create_app
from classifier_model.taxonomy import DEFAULT_PATH, load_taxonomy

TAX = load_taxonomy(DEFAULT_PATH)
LLM_REPLY = {"intent": "generation", "label": "translate", "difficulty": 0.2,
             "confidence": {"intent": 0.9, "label": 0.9, "difficulty": 0.8}}


def _bundle(artifacts, base, cfg, task, labels, seed):
    torch.manual_seed(seed)
    model = copy.deepcopy(base)
    model.out_head = torch.nn.Linear(cfg["emb_dim"], len(labels))
    label_map = [{"id": i, "value": n, "name": n} for i, n in enumerate(labels)]
    save_bundle(artifacts, task, model, label_map, cfg, 32, 50256, {"task": task, "trainable": {"last_blocks": 1}}, {})


@pytest.fixture
def artifacts(tmp_path, tiny_config):
    torch.manual_seed(0)
    base = GPTModel(tiny_config)
    _bundle(tmp_path, base, tiny_config, "intent", list(TAX.intents), 1)
    _bundle(tmp_path, base, tiny_config, "label", list(TAX.labels), 2)
    _bundle(tmp_path, base, tiny_config, "difficulty", TAX.level_ids(), 3)
    _bundle(tmp_path, base, tiny_config, "spam", ["ham", "spam"], 4)
    return tmp_path


def _llm_transport():
    return httpx.MockTransport(lambda request: httpx.Response(
        200, json={"choices": [{"message": {"content": json.dumps(LLM_REPLY)}}]}))


@pytest.fixture
def client(artifacts):
    return TestClient(create_app(artifacts, "cpu", llm_config=LLMConfig("http://ollama:11434", "qwen3:8b"),
                                 llm_transport=_llm_transport()))


# ------------------------------------------------------------------ Taxonomy discovery
def test_read_the_taxonomy(client):
    body = client.get("/taxonomy").json()
    assert body["version"] == 2 and body["hash"] == TAX.hash()
    assert list(body["intents"]) == ["chat", "qa", "support", "reasoning", "generation", "classification"]
    assert body["intents"]["chat"]["allowed_labels"] == ["none", "spam"]
    assert [lv["id"] for lv in body["difficulty"]] == ["simple", "moderate", "complex"]


# ------------------------------------------------------------------ Routing answer
def test_classifier_answer(client):
    r = client.post("/route", json={"text": "Solve 2x + 3 = 11", "backend": "classifier"})
    assert r.status_code == 200
    answer = RoutingAnswer.model_validate(r.json()["result"])
    assert answer.source.backend == "classifier"
    assert TAX.is_allowed(answer.intent.value, answer.label.value)
    assert TAX.level_of(answer.difficulty.score) == answer.difficulty.value


def test_default_backend_is_the_classifier(client):
    assert client.post("/route", json={"text": "hi"}).json()["result"]["source"]["backend"] == "classifier"


def test_batch_answer(client):
    r = client.post("/route", json={"texts": ["hi there", "Translate this into French: good night"]})
    assert r.status_code == 200 and len(r.json()["results"]) == 2


@pytest.mark.parametrize("body", [
    {}, {"text": "a", "texts": ["b"]}, {"text": ""}, {"text": "  "}, {"texts": ["x"] * 65},
    {"text": "hi", "backend": "gpt"}, {"text": "hi", "min_confidence": 0.5},
])
def test_invalid_body(client, body):
    assert client.post("/route", json=body).status_code == 422


# ------------------------------------------------------------------ One contract for every backend
def test_same_shape(client):
    a = client.post("/route", json={"text": "Translate: good night", "backend": "classifier"}).json()["result"]
    b = client.post("/route", json={"text": "Translate: good night", "backend": "llm"}).json()["result"]
    RoutingAnswer.model_validate(a)
    RoutingAnswer.model_validate(b)
    assert set(a) == set(b) and b["source"]["backend"] == "llm" and b["source"]["model"] == "qwen3:8b"
    for field in ("intent", "label", "difficulty"):
        assert set(a[field]) == set(b[field])


# ------------------------------------------------------------------ errors
def test_backend_not_configured(artifacts):
    client = TestClient(create_app(artifacts, "cpu"))
    r = client.post("/route", json={"text": "hi", "backend": "llm"})
    assert r.status_code == 503 and "llm routing backend is not configured" in r.json()["detail"]


def test_heads_missing(artifacts):
    import shutil

    shutil.rmtree(artifacts / "label")
    client = TestClient(create_app(artifacts, "cpu"))
    r = client.post("/route", json={"text": "hi"})
    assert r.status_code == 503 and "label" in r.json()["detail"]
    assert client.post("/classify", json={"text": "hi"}).status_code == 200  # /classify is unaffected


def test_routing_unavailable_without_a_taxonomy(artifacts, tmp_path):
    client = TestClient(create_app(artifacts, "cpu", taxonomy_path=tmp_path / "missing.yaml"))
    assert client.get("/taxonomy").status_code == 503
    assert client.post("/route", json={"text": "hi"}).status_code == 503
    assert client.post("/classify", json={"text": "hi"}).status_code == 200


def test_classify_returns_the_routing_heads(client):
    results = client.post("/classify", json={"text": "hi"}).json()["results"]
    assert {"intent", "label", "difficulty", "spam"} <= set(results)
