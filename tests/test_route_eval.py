"""Routing evaluation (routing-evaluation spec) on fixed fake backends."""

import json

import pytest

from classifier_model.route_eval import evaluate, markdown, write_report
from classifier_model.routing import RoutingAnswer, RoutingError
from classifier_model.taxonomy import DEFAULT_PATH, load_taxonomy

TAX = load_taxonomy(DEFAULT_PATH)
SCORES = {"simple": 0.15, "moderate": 0.55, "complex": 0.85}


def gold_rows(n=10):
    base = [("hi", "chat", "none", "simple"), ("What is 17*23?", "reasoning", "arithmetic", "simple"),
            ("Who won the cup?", "qa", "sports", "moderate"), ("Translate: hi", "generation", "translate", "simple"),
            ("Plan a 3-city trip and budget it", "reasoning", "planning", "complex")]
    rows = [dict(zip(("text", "intent", "label", "difficulty"), base[i % len(base)])) for i in range(n)]
    for i, r in enumerate(rows):
        r["text"] = f"{r['text']} #{i}"
    return rows


def answer(intent, label, level, conf=0.9, adjusted=()):
    return RoutingAnswer.model_validate({
        "intent": {"value": intent, "confidence": conf}, "label": {"value": label, "confidence": conf},
        "difficulty": {"value": level, "score": SCORES[level], "confidence": conf},
        "adjusted": list(adjusted), "taxonomy_version": TAX.version,
        "source": {"backend": "classifier", "model": "fake", "latency_ms": 1.0}})


class Fake:
    """Answers from a text -> (intent, label, level[, conf]) table; a text mapped to an int raises that status."""

    def __init__(self, table):
        self.table = table

    def route(self, texts):
        out = []
        for t in texts:
            v = self.table[t]
            if isinstance(v, int):
                raise RoutingError(v, "fail")
            out.append(answer(*v))
        return out


def perfect(gold):
    return Fake({g["text"]: (g["intent"], g["label"], g["difficulty"]) for g in gold})


def test_compare_three_backends():
    gold = gold_rows(10)
    backends = {"classifier": perfect(gold), "qwen3:8b": perfect(gold), "o3-mini": perfect(gold)}
    report = evaluate(TAX, gold, backends, gated=["classifier"])
    assert set(report["backends"]) == {"classifier", "qwen3:8b", "o3-mini"}
    assert len(report["agreement"]) == 3 and report["passed"]
    assert report["backends"]["classifier"]["fields"]["intent"]["macro_f1"] == pytest.approx(1.0)


def test_failed_requests_count_as_wrong_and_are_reported():
    gold = gold_rows(10)
    table = {g["text"]: (g["intent"], g["label"], g["difficulty"]) for g in gold}
    for g in gold[:3]:
        table[g["text"]] = 504
    rep = evaluate(TAX, gold, {"qwen3:8b": Fake(table)})["backends"]["qwen3:8b"]
    assert rep["failures"] == {"timeout": 3}
    assert rep["fields"]["intent"]["accuracy"] == pytest.approx(0.7)


def test_difficulty_within_one_level():
    gold = [{"text": "t", "intent": "reasoning", "label": "planning", "difficulty": "complex"}]
    rep = evaluate(TAX, gold, {"b": Fake({"t": ("reasoning", "planning", "moderate")})})["backends"]["b"]
    assert rep["difficulty"]["exact"] == 0 and rep["difficulty"]["within_one"] == 1
    assert rep["difficulty"]["mean_abs_score_error"] == pytest.approx(0.30)


def test_per_field_metrics_and_adjusted_share():
    gold = gold_rows(5)
    table = {g["text"]: (g["intent"], g["label"], g["difficulty"]) for g in gold}
    table[gold[0]["text"]] = ("qa", "none", "simple")  # wrong intent
    rep = evaluate(TAX, gold, {"b": Fake(table)})["backends"]["b"]
    intent = rep["fields"]["intent"]
    assert intent["accuracy"] == pytest.approx(0.8)
    assert {c["label"] for c in intent["per_class"]} == set(TAX.intents)
    assert "confusion_matrix" in intent and rep["adjusted_share"] == 0
    assert rep["latency_ms"]["p50"] is not None and rep["latency_ms"]["p95"] is not None


def test_threshold_table():
    gold = gold_rows(4)

    class Conf(Fake):
        def route(self, texts):
            i = [g["text"] for g in gold].index(texts[0])
            g = gold[i]
            return [answer(g["intent"], g["label"], g["difficulty"], conf=[0.55, 0.65, 0.85, 0.95][i])]

    rep = evaluate(TAX, gold, {"b": Conf({})})["backends"]["b"]
    table = {t["threshold"]: t for t in rep["thresholds"]["intent"]}
    assert set(table) == {0.5, 0.6, 0.7, 0.8, 0.9}
    assert table[0.5]["coverage"] == 1.0 and table[0.8]["coverage"] == 0.5 and table[0.9]["coverage"] == 0.25
    assert table[0.8]["accuracy"] == 1.0


def test_agreement_with_the_chat_model():
    gold = gold_rows(10)
    other = {g["text"]: (g["intent"], g["label"], g["difficulty"]) for g in gold}
    other[gold[0]["text"]] = ("qa", "none", "simple")
    report = evaluate(TAX, gold, {"classifier": perfect(gold), "qwen3:8b": Fake(other)})
    pair = report["agreement"][0]
    assert pair["fields"]["intent"] == pytest.approx(0.9)
    assert len(pair["examples"]) == 1 and pair["examples"][0]["gold"]["intent"] == "chat"


def test_classifier_below_target_fails_the_run():
    gold = gold_rows(10)
    table = {g["text"]: (g["intent"], g["label"], g["difficulty"]) for g in gold}
    for g in gold[:3]:
        table[g["text"]] = ("qa", "none", g["difficulty"])
    report = evaluate(TAX, gold, {"classifier": Fake(table)}, gated=["classifier"])
    assert not report["passed"]
    assert report["backends"]["classifier"]["gates"]["intent_macro_f1"]["met"] is False
    assert "MISSED" in markdown(report)


def test_targets_met_and_report_files(tmp_path):
    gold = gold_rows(10)
    report = evaluate(TAX, gold, {"classifier": perfect(gold)}, gated=["classifier"])
    assert report["passed"] and all(g["met"] for g in report["backends"]["classifier"]["gates"].values())
    md = write_report(report, tmp_path)
    assert md.is_file() and json.loads(md.with_suffix(".json").read_text())["passed"] is True
