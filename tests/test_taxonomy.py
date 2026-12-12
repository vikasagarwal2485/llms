import copy

import pytest
import yaml

from classifier_model.taxonomy import (
    DEFAULT_PATH, Taxonomy, TaxonomyError, answer_schema, load_taxonomy, prompt_hash, routing_prompt,
)


@pytest.fixture(scope="module")
def shipped():
    return load_taxonomy(DEFAULT_PATH)


@pytest.fixture
def raw():
    return yaml.safe_load(DEFAULT_PATH.read_text())


# ------------------------------------------------------------------ Versioned routing taxonomy
def test_valid_taxonomy_loads(shipped):
    assert shipped.version == 2
    assert list(shipped.intents) == ["chat", "qa", "support", "reasoning", "generation", "classification"]
    assert {"sports", "arithmetic", "none", "spam"} <= set(shipped.labels)
    assert shipped.level_ids() == ["simple", "moderate", "complex"]


def test_label_allowed_with_every_intent(shipped):
    for intent in shipped.intents:
        assert "spam" in shipped.allowed_labels(intent)
        assert "none" in shipped.allowed_labels(intent)


def test_unknown_label_reference(raw):
    raw["intents"]["qa"]["labels"].append("weather")
    with pytest.raises(TaxonomyError, match=r"intent 'qa'.*unknown label 'weather'"):
        Taxonomy(raw)


@pytest.mark.parametrize("change, message", [
    (lambda lv: lv[1].update({"from": 0.4}), "gap"),
    (lambda lv: lv[1].update({"from": 0.3}), "overlaps"),
    (lambda lv: lv[0].update({"from": 0.1}), "must start at 0"),
    (lambda lv: lv[2].update({"to": 0.9}), "must end at 1"),
    (lambda lv: lv[0].update({"anchor": 0.5}), "anchor"),
])
def test_levels_must_cover_the_score_range(raw, change, message):
    change(raw["difficulty"])
    with pytest.raises(TaxonomyError, match=message):
        Taxonomy(raw)


def test_duplicate_level_id(raw):
    raw["difficulty"][1]["id"] = "simple"
    with pytest.raises(TaxonomyError, match="duplicate level id 'simple'"):
        Taxonomy(raw)


@pytest.mark.parametrize("bad", ["Chat", "small talk"])
def test_malformed_id(raw, bad):
    raw["intents"][bad] = copy.deepcopy(raw["intents"]["chat"])
    with pytest.raises(TaxonomyError, match=repr(bad)):
        Taxonomy(raw)


def test_duplicate_label_under_an_intent(raw):
    raw["intents"]["qa"]["labels"].append("world")
    with pytest.raises(TaxonomyError, match="twice"):
        Taxonomy(raw)


def test_version_must_be_positive(raw):
    raw["version"] = 0
    with pytest.raises(TaxonomyError, match="version"):
        Taxonomy(raw)


# ------------------------------------------------------------------ Initial routing vocabulary
def test_shipped_vocabulary(shipped):
    expected = {
        "chat": ["none", "spam"],
        "qa": ["world", "sports", "business", "sci-tech", "none", "spam"],
        "support": ["product", "none", "spam"],
        "reasoning": ["arithmetic", "algebra", "geometry", "probability", "logic", "code", "planning", "none", "spam"],
        "generation": ["summarise", "draft", "rewrite", "translate", "none", "spam"],
        "classification": ["none", "spam"],
    }
    assert {i: list(shipped.allowed_labels(i)) for i in shipped.intents} == expected
    assert len(shipped.labels) == 18
    assert [(lv.id, lv.from_, lv.to) for lv in shipped.levels] == [
        ("simple", 0.0, 0.35), ("moderate", 0.35, 0.75), ("complex", 0.75, 1.0)]


def test_chat_has_no_subject_labels(shipped):
    assert list(shipped.allowed_labels("chat")) == ["none", "spam"]


def test_level_of_and_clamp(shipped):
    assert shipped.level_of(0.0) == "simple" and shipped.level_of(0.35) == "moderate"
    assert shipped.level_of(1.0) == "complex"
    assert shipped.level_of(shipped.clamp_to_level(0.5, "simple")) == "simple"
    assert shipped.clamp_to_level(1.0, "complex") == 1.0


def test_hash_is_stable_and_content_sensitive(shipped, raw):
    assert shipped.hash() == load_taxonomy(DEFAULT_PATH).hash()
    raw["labels"]["world"]["description"] = "Changed."
    assert Taxonomy(raw).hash() != shipped.hash()


# ------------------------------------------------------------------ 1.3 generated prompt and schema
def test_prompt_and_schema_are_deterministic(shipped):
    again = load_taxonomy(DEFAULT_PATH)
    assert routing_prompt(shipped) == routing_prompt(again)
    assert answer_schema(shipped) == answer_schema(again)
    assert prompt_hash(shipped) == prompt_hash(again)


def test_schema_enums_are_the_taxonomy_ids(shipped):
    props = answer_schema(shipped)["properties"]
    assert props["intent"]["enum"] == list(shipped.intents)
    assert props["label"]["enum"] == list(shipped.labels)
    assert props["difficulty"] == {"type": "number", "minimum": 0, "maximum": 1}


def test_prompt_names_every_value(shipped):
    prompt = routing_prompt(shipped)
    for value in [*shipped.intents, *shipped.labels, *shipped.level_ids()]:
        assert value in prompt
