"""The routing dataset build (routing-taxonomy spec: validation, per-head splits, gold, imports, teacher, coverage)."""

import csv
from collections import Counter

import pytest

from classifier_model.config import config_from_dict
from classifier_model.routing_data import (
    BuildError, CellCache, build, cells, check, drop_leaks_and_duplicates, generate_rows, import_ag_news,
    import_spam, row,
)
from classifier_model.taxonomy import DEFAULT_PATH, load_taxonomy

TAX = load_taxonomy(DEFAULT_PATH)


def _write(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path


@pytest.fixture
def sources(tmp_path):
    ag = tmp_path / "ag_news"
    _write(ag / "train.csv", ["text", "label"], [("Stocks rally on rate cut hopes", "Business"),
                                                 ("Probe lands on comet", "Sci/Tech")])
    _write(ag / "val.csv", ["text", "label"], [("Team wins the cup final", "Sports")])
    sp = tmp_path / "spam"
    _write(sp / "sms_spam_collection_train.csv", ["Label", "Text"], [("1", "WIN a free prize now"), ("0", "see you at 5")])
    _write(sp / "sms_spam_collection_validation.csv", ["Label", "Text"], [("1", "Claim your cash reward")])
    return ag, sp


def _gold(path, rows):
    return _write(path, ["text", "intent", "label", "difficulty"], rows)


GOLD = [("hello!", "chat", "none", "simple"), ("What is 17 * 23?", "reasoning", "arithmetic", "simple"),
        ("Who won the 2022 World Cup?", "qa", "sports", "simple")]


def _generated(n_per_value):
    """Pool rows covering every value of every head n times (all coherent)."""
    rows = []
    i = 0
    for intent in TAX.intents:
        for label in TAX.allowed_labels(intent):
            for level in TAX.level_ids():
                for _ in range(n_per_value):
                    rows.append(row(f"req {i} {intent} {label} {level}", intent, label, level, source="teacher:t"))
                    i += 1
    return rows


# ------------------------------------------------------------------ imports (5.1)
def test_ag_news_mapping(sources):
    rows = import_ag_news(sources[0])
    assert row("Probe lands on comet", label="sci-tech", source="ag_news") in rows
    assert {r["label"] for r in rows} == {"business", "sci-tech", "sports"}
    assert all(r["intent"] == "" and r["difficulty"] == "" for r in rows)


def test_spam_import_maps_spam_and_samples_ham_as_none(sources):
    rows = import_spam(sources[1])
    assert [(r["text"], r["label"], r["source"]) for r in rows] == [
        ("WIN a free prize now", "spam", "sms_spam"), ("Claim your cash reward", "spam", "sms_spam"),
        ("see you at 5", "none", "sms_ham")]
    assert all(r["intent"] == "" and r["difficulty"] == "" for r in rows)
    assert [r["label"] for r in import_spam(sources[1], ham_rows=0)] == ["spam", "spam"]


def test_partial_row_is_kept_for_the_label_head_only():
    r = row("WIN a free prize now", label="spam", source="sms_spam")
    assert check(TAX, r) is None


# ------------------------------------------------------------------ validation (5.2)
@pytest.mark.parametrize("r, reason", [
    (row("x", "math", "none", "simple"), "unknown_intent"),
    (row("x", "chat", "arithmetic", "simple"), "label_not_allowed_for_intent"),
    (row("x", "chat", "weather", "simple"), "unknown_label"),
    (row("x", "chat", "none", "hard"), "unknown_difficulty"),
    (row("", "chat", "none", "simple"), "empty_text"),
    (row("x"), "no_value"),
])
def test_invalid_rows_are_excluded_with_a_reason(r, reason):
    assert check(TAX, r) == reason


def test_leak_prevented():
    gold = [row("What is 17 * 23?", "reasoning", "arithmetic", "simple", split="gold")]
    pool = [row("  what is 17 *   23? ", "reasoning", "arithmetic", "simple"), row("hi", "chat", "none", "simple"),
            row("HI", "chat", "none", "simple")]
    excluded = Counter()
    kept = drop_leaks_and_duplicates(pool, gold, excluded)
    assert [r["text"] for r in kept] == ["hi"]
    assert excluded == {"duplicates_gold": 1, "duplicate": 1}


def test_gold_is_the_test_split_and_splits_are_reproducible(tmp_path, sources):
    gold = _gold(tmp_path / "gold.csv", GOLD)
    kwargs = dict(gold_path=gold, ag_news_dir=sources[0], spam_dir=sources[1], generated=_generated(3), min_train=1)
    build(TAX, out_dir=tmp_path / "a", **kwargs)
    build(TAX, out_dir=tmp_path / "b", **kwargs)
    for head in ("intent", "label", "difficulty"):
        for split in ("train", "val", "test"):
            assert (tmp_path / "a" / head / f"{split}.csv").read_bytes() == (tmp_path / "b" / head / f"{split}.csv").read_bytes()
    test_texts = [r[0] for r in csv.reader((tmp_path / "a" / "intent" / "test.csv").open())][1:]
    assert test_texts == [g[0] for g in GOLD]
    train_texts = {r[0] for r in csv.reader((tmp_path / "a" / "intent" / "train.csv").open())}
    assert not train_texts & set(test_texts)
    label_train = {r[1] for r in csv.reader((tmp_path / "a" / "label" / "train.csv").open())}
    assert {"spam", "sports", "business"} <= label_train  # imported rows reach the label head only
    intent_texts = train_texts | {r[0] for r in csv.reader((tmp_path / "a" / "intent" / "val.csv").open())}
    assert "WIN a free prize now" not in intent_texts


def _pairs(path):
    return [tuple(r) for r in csv.reader(path.open())][1:]


def test_train_and_val_also_carry_the_casual_form_of_each_request(tmp_path):
    """Lower case, no closing `?.!`: the heads must not key on how tidily the teacher writes."""
    gold = _gold(tmp_path / "gold.csv", [*GOLD, ("how do i reset my password", "support", "product", "simple")])
    generated = [*_generated(2), row("How do I reset my password?", "support", "product", "simple", source="teacher:t"),
                 row("Translate ‘good night’ into French.", "generation", "translate", "simple",
                     source="teacher:t")]
    report = build(TAX, out_dir=tmp_path / "o", gold_path=gold, generated=generated, min_train=1)
    folder = tmp_path / "o" / "intent"
    texts = {t for split in ("train", "val") for t, _ in _pairs(folder / f"{split}.csv")}
    assert "req 0 chat none simple" in texts  # already casual: written once
    assert {"Translate ‘good night’ into French.", "WIN a free prize now"} & texts == {
        "Translate ‘good night’ into French."}
    assert texts & {"translate 'good night' into french", "translate good night into french"}
    # a casual form equal to a gold request would leak the test split: it is left out and counted
    assert "how do i reset my password" not in texts and "How do I reset my password?" in texts
    assert report["excluded"]["casual_duplicates_gold"] == 3  # once per head: intent, label and difficulty
    # the coverage report counts distinct requests; the written rows include the casual forms
    assert report["coverage"]["intent"]["train"]["generation"] < report["written"]["intent"]["train"]
    # a request and its casual form stay in the same split
    train = {t for t, _ in _pairs(folder / "train.csv")}
    assert ("Translate ‘good night’ into French." in train) == bool(
        train & {"translate 'good night' into french", "translate good night into french"})


def test_casual_forms_can_be_turned_off(tmp_path):
    gold = _gold(tmp_path / "gold.csv", GOLD)
    generated = [*_generated(1), row("How do I add a teammate?", "support", "product", "simple", source="teacher:t")]
    report = build(TAX, out_dir=tmp_path / "o", gold_path=gold, generated=generated, min_train=1, casual=False)
    texts = {t for split in ("train", "val") for t, _ in _pairs(tmp_path / "o" / "intent" / f"{split}.csv")}
    assert "how do i add a teammate" not in texts and "How do I add a teammate?" in texts
    assert "casual_duplicates_gold" not in report["excluded"]


def test_invalid_rows_are_counted_in_the_report(tmp_path):
    gold = _gold(tmp_path / "gold.csv", GOLD)
    bad = [row("x1", "math", "none", "simple"), row("x2", "chat", "arithmetic", "simple")]
    report = build(TAX, out_dir=tmp_path / "o", gold_path=gold, generated=_generated(2) + bad, min_train=1)
    assert report["excluded"]["unknown_intent"] == 1
    assert report["excluded"]["label_not_allowed_for_intent"] == 1


def test_missing_gold_fails_clearly(tmp_path):
    with pytest.raises(BuildError, match="gold file"):
        build(TAX, out_dir=tmp_path / "o", gold_path=tmp_path / "nope.csv", generated=_generated(1), min_train=1)


def test_trainable_output(tmp_path):
    gold = _gold(tmp_path / "gold.csv", GOLD)
    build(TAX, out_dir=tmp_path / "o", gold_path=gold, generated=_generated(3), min_train=1)
    folder = tmp_path / "o" / "intent"
    cfg = config_from_dict({"task": "intent", "train": str(folder / "train.csv"), "val": str(folder / "val.csv"),
                            "test": str(folder / "test.csv"), "text_column": "text", "label_column": "label",
                            "model_size": "124M"})
    assert cfg.task == "intent"
    classes = {r[1] for r in csv.reader((folder / "train.csv").open())} - {"label"}
    assert classes == set(TAX.intents)


# ------------------------------------------------------------------ teacher (5.3)
class FakeTeacher:
    def __init__(self, answers):
        self.answers = answers  # text -> (intent, label, level)
        self.generate_calls = 0
        self.classify_calls = 0

    def generate(self, cell, k):
        self.generate_calls += 1
        return list(self.answers)[:k]

    def classify(self, text):
        self.classify_calls += 1
        return self.answers[text]


def _run(tmp_path, teacher, cell, regenerate=False):
    excluded = Counter()
    rows = generate_rows(TAX, [cell], 5, generate=teacher.generate, classify=teacher.classify, teacher="qwen3:8b",
                         checker="qwen3:8b", cache=CellCache(tmp_path / "cache.jsonl", regenerate=regenerate),
                         excluded=excluded)
    return rows, excluded


def test_intent_agreement_keeps_the_checkers_label_and_level(tmp_path):
    teacher = FakeTeacher({"What is 17 * 23?": ("reasoning", "arithmetic", "simple"),
                           "What is the capital of Peru?": ("qa", "world", "simple"),
                           "Solve x^2 = 9 for x and justify each step": ("reasoning", "algebra", "moderate"),
                           "WIN a FREE cruise, reply YES": ("reasoning", "spam", "simple")})
    relabelled = Counter()
    excluded = Counter()
    rows = generate_rows(TAX, [("reasoning", "arithmetic", "simple")], 5, generate=teacher.generate,
                         classify=teacher.classify, teacher="qwen3:8b", checker="qwen3:8b",
                         cache=CellCache(tmp_path / "cache.jsonl"), excluded=excluded, relabelled=relabelled)
    assert [(r["text"], r["intent"], r["label"], r["difficulty"], r["source"]) for r in rows] == [
        ("What is 17 * 23?", "reasoning", "arithmetic", "simple", "teacher:qwen3:8b"),
        ("Solve x^2 = 9 for x and justify each step", "reasoning", "algebra", "moderate", "teacher:qwen3:8b")]
    assert excluded == {"teacher_disagrees": 1, "teacher_spam": 1}
    assert relabelled == {"label": 1, "difficulty": 1}


def test_extra_batches_top_up_a_label_and_keep_the_first_batch_cached(tmp_path):
    answers = {"What is 17 * 23?": ("reasoning", "arithmetic", "simple")}
    cell = ("reasoning", "arithmetic", "simple")
    _run(tmp_path, FakeTeacher(answers), cell)
    again = FakeTeacher(answers)
    rows = generate_rows(TAX, [cell], 5, generate=again.generate, classify=again.classify, teacher="qwen3:8b",
                         checker="qwen3:8b", cache=CellCache(tmp_path / "cache.jsonl"), excluded=Counter(),
                         extra_batches={"arithmetic": 2})
    assert again.generate_calls == 2  # batch 0 came from the cache; batches 1 and 2 are new
    assert len(rows) == 3  # the same text three times; duplicates are dropped later by the build


def test_a_second_run_makes_no_teacher_calls(tmp_path):
    answers = {"What is 17 * 23?": ("reasoning", "arithmetic", "simple")}
    first = FakeTeacher(answers)
    _run(tmp_path, first, ("reasoning", "arithmetic", "simple"))
    second = FakeTeacher(answers)
    rows, _ = _run(tmp_path, second, ("reasoning", "arithmetic", "simple"))
    assert len(rows) == 1 and second.generate_calls == 0 and second.classify_calls == 0
    third = FakeTeacher(answers)
    _run(tmp_path, third, ("reasoning", "arithmetic", "simple"), regenerate=True)
    assert third.generate_calls == 1 and third.classify_calls == 1


def test_a_new_taxonomy_version_checks_cached_requests_again(tmp_path):
    import yaml

    from classifier_model.taxonomy import Taxonomy

    answers = {"What is 17 * 23?": ("reasoning", "arithmetic", "simple")}
    cell = ("reasoning", "arithmetic", "simple")
    _run(tmp_path, FakeTeacher(answers), cell)
    raw = yaml.safe_load(DEFAULT_PATH.read_text())
    raw["version"] += 1
    raw["labels"]["world"]["description"] += " Including travel."  # changes the hash, not this cell's prompt
    newer = Taxonomy(raw)
    again = FakeTeacher(answers)
    generate_rows(newer, [cell], 5, generate=again.generate, classify=again.classify, teacher="qwen3:8b",
                  checker="qwen3:8b", cache=CellCache(tmp_path / "cache.jsonl"), excluded=Counter())
    assert again.generate_calls == 0 and again.classify_calls == 1


def test_cells_cover_every_allowed_combination_except_spam():
    cs = cells(TAX)
    assert ("chat", "none", "simple") in cs and ("qa", "sports", "complex") in cs
    assert not any(label == "spam" for _, label, _ in cs)
    assert ("chat", "sports", "simple") not in cs
    # labels without spam: chat 1 (none), qa 5, support 2, reasoning 8, generation 5, classification 1; x 3 levels
    assert ("support", "product", "moderate") in cs and ("qa", "product", "simple") not in cs
    assert len(cs) == (1 + 5 + 2 + 8 + 5 + 1) * 3


# ------------------------------------------------------------------ coverage (5.4)
def test_under_covered_value(tmp_path):
    gold = _gold(tmp_path / "gold.csv", GOLD)
    generated = [r for r in _generated(3) if r["intent"] != "classification"]
    generated += [row(f"classify {i}", "classification", "none", "simple") for i in range(12)]
    with pytest.raises(BuildError, match=r"intent=classification \(\d+\)"):
        build(TAX, out_dir=tmp_path / "o", gold_path=gold, generated=generated, min_train=20)
    assert "Under-covered" in (tmp_path / "o" / "report.md").read_text()  # the report is still written


# ------------------------------------------------------------------ rows from the eval platform
def test_platform_rows_join_the_pool_and_are_kept_first_when_a_value_is_capped(tmp_path):
    from classifier_model.routing_data import import_platform_rows

    path = _write(tmp_path / "platform.csv", ["text", "intent", "label", "difficulty", "source"], [
        ("my promo code isnt working", "support", "product", "simple", "platform:reviewed"),
        ("who won the world cup", "qa", "sports", "", "agreed"),          # a bare origin is prefixed
        ("What is 17 * 23?", "reasoning", "arithmetic", "simple", "platform:agreed"),  # duplicates gold
    ])
    rows = import_platform_rows(path)
    assert [r["source"] for r in rows] == ["platform:reviewed", "platform:agreed", "platform:agreed"]
    gold = _gold(tmp_path / "gold.csv", GOLD)
    teacher = [row(f"support req {i}", "support", "product", "simple", source="teacher:t") for i in range(10)]
    report = build(TAX, out_dir=tmp_path / "o", gold_path=gold, generated=_generated(1) + teacher + rows,
                   min_train=1, max_per_value=3, casual=False)
    assert report["excluded"]["duplicates_gold"] == 1
    texts = {t for split in ("train", "val") for t, _ in _pairs(tmp_path / "o" / "intent" / f"{split}.csv")}
    assert "my promo code isnt working" in texts  # kept although `support` was capped at 3 of 11 rows
    assert report["sources"]["platform:reviewed"] == 1


def test_platform_rows_need_the_build_columns(tmp_path):
    from classifier_model.routing_data import import_platform_rows

    path = _write(tmp_path / "p.csv", ["text", "intent"], [("hi", "chat")])
    with pytest.raises(BuildError, match="lacks column"):
        import_platform_rows(path)
