import copy
import logging

import pytest
import torch
from pydantic import ValidationError

from common import GPTModel
from classifier_model.bundle import save_bundle
from classifier_model.multitask import MultiTaskClassifier
from classifier_model.routing import (
    ClassifierBackend, RoutingAnswer, RoutingError, coherent_label, difficulty_from_probs, validate_answer,
)
from classifier_model.taxonomy import DEFAULT_PATH, load_taxonomy

TAX = load_taxonomy(DEFAULT_PATH)


def _answer(**over):
    data = {
        "intent": {"value": "reasoning", "confidence": 0.9},
        "label": {"value": "arithmetic", "confidence": 0.8},
        "difficulty": {"value": "simple", "score": 0.2, "confidence": 0.7},
        "adjusted": [],
        "taxonomy_version": TAX.version,
        "source": {"backend": "classifier", "model": "classifier_model", "latency_ms": 3.0},
    }
    data.update(over)
    return RoutingAnswer.model_validate(data)


# ------------------------------------------------------------------ 2.1 the contract
def test_a_hand_written_answer_validates():
    assert validate_answer(TAX, _answer()).intent.value == "reasoning"


@pytest.mark.parametrize("over, message", [
    ({"intent": {"value": "math", "confidence": 0.9}}, "intent 'math'"),
    ({"label": {"value": "weather", "confidence": 0.9}}, "label 'weather'"),
    ({"label": {"value": "sports", "confidence": 0.9}}, "not allowed for intent 'reasoning'"),
    ({"difficulty": {"value": "simple", "score": 0.9, "confidence": 0.5}}, "outside level 'simple'"),
    ({"difficulty": {"value": "hard", "score": 0.9, "confidence": 0.5}}, "difficulty 'hard'"),
])
def test_off_taxonomy_or_incoherent_answers_are_rejected(over, message):
    with pytest.raises(ValueError, match=message):
        validate_answer(TAX, _answer(**over))


def test_the_shape_is_strict():
    with pytest.raises(ValidationError):
        _answer(extra_field=1)
    with pytest.raises(ValidationError):
        _answer(intent={"value": "chat", "confidence": 1.5})


# ------------------------------------------------------------------ 2.2 coherence and difficulty
def test_label_adjusted():
    probs = {lab: 0.0 for lab in TAX.labels} | {"sports": 0.6, "none": 0.3, "spam": 0.05, "world": 0.05}
    assert coherent_label(TAX, "chat", probs) == ("none", 0.3, True)


def test_spam_kept_with_any_intent():
    probs = {lab: 0.01 for lab in TAX.labels} | {"spam": 0.7}
    assert coherent_label(TAX, "reasoning", probs) == ("spam", 0.7, False)


def test_an_allowed_top_label_is_kept():
    probs = {lab: 0.01 for lab in TAX.labels} | {"arithmetic": 0.8}
    assert coherent_label(TAX, "reasoning", probs) == ("arithmetic", 0.8, False)


def test_score_follows_the_level():
    level, conf, score = difficulty_from_probs(TAX, {"simple": 0.5, "moderate": 0.3, "complex": 0.2})
    assert (level, conf) == ("simple", 0.5)
    assert 0 <= score < 0.35


def test_an_unclamped_score_is_the_weighted_anchor():
    level, _, score = difficulty_from_probs(TAX, {"simple": 0.1, "moderate": 0.8, "complex": 0.1})
    assert level == "moderate" and score == pytest.approx(0.1 * 0.15 + 0.8 * 0.55 + 0.1 * 0.85)


# ------------------------------------------------------------------ 2.3 the classifier backend on tiny bundles
@pytest.fixture
def base(tiny_config):
    torch.manual_seed(0)
    return GPTModel(tiny_config)


def _bundle(artifacts, base, cfg, task, labels, seed):
    torch.manual_seed(seed)
    model = copy.deepcopy(base)
    model.out_head = torch.nn.Linear(cfg["emb_dim"], len(labels))
    label_map = [{"id": i, "value": n, "name": n} for i, n in enumerate(labels)]
    save_bundle(artifacts, task, model, label_map, cfg, 32, 50256, {"task": task, "trainable": {"last_blocks": 1}}, {})


def _heads(artifacts, base, cfg, skip=(), intents=None):
    if "intent" not in skip:
        _bundle(artifacts, base, cfg, "intent", intents or list(TAX.intents), 1)
    if "label" not in skip:
        _bundle(artifacts, base, cfg, "label", list(TAX.labels), 2)
    if "difficulty" not in skip:
        _bundle(artifacts, base, cfg, "difficulty", TAX.level_ids(), 3)
    return MultiTaskClassifier.load(artifacts, "cpu")


def test_the_classifier_backend_answers_coherently(tmp_path, base, tiny_config):
    backend = ClassifierBackend(_heads(tmp_path, base, tiny_config), TAX)
    assert backend.unavailable is None
    answers = backend.route(["Solve 2x + 3 = 11", "hi there"])
    assert len(answers) == 2
    for a in answers:
        validate_answer(TAX, a)
        assert a.source.backend == "classifier"


def test_heads_missing(tmp_path, base, tiny_config):
    backend = ClassifierBackend(_heads(tmp_path, base, tiny_config, skip=("label",)), TAX)
    with pytest.raises(RoutingError) as err:
        backend.route(["hello"])
    assert err.value.status == 503 and "label" in err.value.message


def test_head_out_of_step_with_the_taxonomy(tmp_path, base, tiny_config, caplog):
    clf = _heads(tmp_path, base, tiny_config, intents=["chat", "math", "qa"])
    with caplog.at_level(logging.ERROR, logger="classifier_model.routing"):
        backend = ClassifierBackend(clf, TAX)
    assert "head 'intent'" in caplog.text and "math" in caplog.text
    with pytest.raises(RoutingError) as err:
        backend.route(["hello"])
    assert err.value.status == 503
