"""The routing dataset (routing-taxonomy spec; design D7): import the repository's labelled data, generate the rest with
a teacher chat model, validate every row against the taxonomy, keep the hand-checked gold file out of training, and
write train / validation / test CSVs per head (`intent`, `label`, `difficulty`) that `classifier_model.train` uses
as-is. Used by `examples/prepare_routing.py`.
"""

import csv
import hashlib
import io
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import httpx
import pandas as pd

from classifier_model.routing import RoutingError

COLUMNS = ("text", "intent", "label", "difficulty", "source", "split")
HEADS = ("intent", "label", "difficulty")
AG_NEWS_LABELS = {"World": "world", "Sports": "sports", "Business": "business", "Sci/Tech": "sci-tech"}
GENERATED_EXCLUDED_LABELS = ("spam",)  # spam comes from the SMS data; it has no meaningful intent or difficulty


class BuildError(ValueError):
    pass


def normalize(text):
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def row(text, intent="", label="", difficulty="", source="", split="pool"):
    return {"text": (text or "").strip(), "intent": intent or "", "label": label or "",
            "difficulty": difficulty or "", "source": source, "split": split}


# ------------------------------------------------------------------ imported sources
def import_ag_news(folder):
    """AG News topics -> labels world / sports / business / sci-tech, label head only."""
    rows = []
    for name in ("train.csv", "val.csv"):
        path = Path(folder) / name
        if not path.is_file():
            continue
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        for text, topic in zip(df["text"], df["label"]):
            if topic in AG_NEWS_LABELS:
                rows.append(row(text, label=AG_NEWS_LABELS[topic], source="ag_news"))
    return rows


def import_spam(folder, *, ham_rows=300, seed=123):
    """SMS rows for the label head only: spam -> `spam`, and a seeded sample of `ham_rows` ham messages -> `none`.

    Without ham, SMS spam is the only short casual text the label head sees, so it learns "casual means spam" and
    calls greetings spam. Ham's intent is unknown, so it trains the label head only. The sample is small so that
    ham does not crowd out the teacher's intent-aware `none` rows under the per-value cap."""
    rows, ham = [], []
    for name in ("sms_spam_collection_train.csv", "sms_spam_collection_validation.csv"):
        path = Path(folder) / name
        if not path.is_file():
            continue
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        for text, value in zip(df["Text"], df["Label"]):
            if value.strip() in ("1", "spam"):
                rows.append(row(text, label="spam", source="sms_spam"))
            elif value.strip() in ("0", "ham") and text.strip():
                ham.append(row(text, label="none", source="sms_ham"))
    return rows + random.Random(f"{seed}:ham").sample(ham, min(ham_rows, len(ham)))


def import_platform_rows(path):
    """Training rows the eval platform exported from live router traffic (its classifier improvement loop): columns
    `text,intent,label,difficulty,source`, any of the three labels may be empty. `source` keeps the platform's origin
    (`platform:agreed`, `platform:reviewed`, `platform:audit`); a bare origin is prefixed. They are validated, and
    dropped when they duplicate gold, like every other row. The platform's own gold set is never imported here - it
    stays the platform's release test set."""
    path = Path(path)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in ("text", "intent", "label", "difficulty", "source") if c not in df.columns]
    if missing:
        raise BuildError(f"{path} lacks column(s): {', '.join(missing)}")
    out = []
    for r in df.to_dict("records"):
        source = r["source"].strip() or "platform"
        out.append(row(r["text"], r["intent"], r["label"], r["difficulty"],
                       source=source if source.startswith("platform") else f"platform:{source}"))
    return out


def read_gold(path):
    path = Path(path)
    if not path.is_file():
        return None
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in ("text", "intent", "label", "difficulty") if c not in df.columns]
    if missing:
        raise BuildError(f"{path} lacks column(s): {', '.join(missing)}")
    return [row(r["text"], r["intent"], r["label"], r["difficulty"], source="gold", split="gold")
            for r in df.to_dict("records")]


# ------------------------------------------------------------------ validation
def check(tax, r):
    """The exclusion reason for row `r`, or None when it is valid."""
    if not r["text"]:
        return "empty_text"
    if not (r["intent"] or r["label"] or r["difficulty"]):
        return "no_value"
    if r["intent"] and r["intent"] not in tax.intents:
        return "unknown_intent"
    if r["label"] and r["label"] not in tax.labels:
        return "unknown_label"
    if r["difficulty"] and r["difficulty"] not in tax.level_ids():
        return "unknown_difficulty"
    if r["intent"] and r["label"] and not tax.is_allowed(r["intent"], r["label"]):
        return "label_not_allowed_for_intent"
    return None


def validate(tax, rows, excluded):
    kept = []
    for r in rows:
        reason = check(tax, r)
        if reason:
            excluded[reason] += 1
        else:
            kept.append(r)
    return kept


def drop_leaks_and_duplicates(pool, gold, excluded):
    """Pool rows whose normalised text equals a gold row's (`duplicates_gold`) or an earlier pool row's
    (`duplicate`) are dropped."""
    gold_keys = {normalize(g["text"]) for g in gold}
    seen, kept = set(), []
    for r in pool:
        key = normalize(r["text"])
        if key in gold_keys:
            excluded["duplicates_gold"] += 1
        elif key in seen:
            excluded["duplicate"] += 1
        else:
            seen.add(key)
            kept.append(r)
    return kept


# ------------------------------------------------------------------ per-head splits
def head_splits(pool, gold, head, *, seed=123, val_fraction=0.1, max_per_value=400):
    """(train, val, test) lists of (text, value) for `head`: the pool rows with a value for it, capped per value and
    split stratified by value; test is the gold rows with a value for it."""
    by_value = defaultdict(list)
    for r in pool:
        if r[head]:
            by_value[r[head]].append((r["text"], r["source"].startswith("platform")))
    rng = random.Random(f"{seed}:{head}")
    train, val = [], []
    for value in sorted(by_value):
        entries = list(by_value[value])
        rng.shuffle(entries)
        # rows from real traffic are kept first when a value is capped: they are scarce and closest to what users send
        entries.sort(key=lambda e: not e[1])
        texts = [t for t, _ in entries[:max_per_value]]
        n_val = int(round(len(texts) * val_fraction)) if len(texts) > 1 else 0
        val += [(t, value) for t in texts[:n_val]]
        train += [(t, value) for t in texts[n_val:]]
    rng.shuffle(train)
    rng.shuffle(val)
    test = [(g["text"], g[head]) for g in gold if g[head]]
    return train, val, test


def casual_form(text, rng):
    """How people type into a chat box: lower case, no closing punctuation, straight (sometimes dropped) apostrophes.

    The teacher writes tidy sentences; without these forms the heads key on capitals and `?` (taxonomy v2 eval: "how
    do i change my email address" -> classification, "What is the capital of Spain?" fine but "what is the capital of
    spain" -> generation)."""
    t = text.replace("’", "'").replace("‘", "'").strip()
    t = re.sub(r"[?.!]+$", "", t).lower()
    return t.replace("'", "") if rng.random() < 0.5 else t


def with_casual(pairs, gold_keys, rng, excluded):
    """`pairs` plus the casual form of each (text, value) that differs from its text. A form whose normalised text is
    a gold row's is left out (reason `casual_duplicates_gold`), so the variants never leak the test split."""
    out = list(pairs)
    for text, value in pairs:
        c = casual_form(text, rng)
        if c == text:
            continue
        if normalize(c) in gold_keys:
            excluded["casual_duplicates_gold"] += 1
            continue
        out.append((c, value))
    rng.shuffle(out)
    return out


def _csv(pairs):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["text", "label"])
    writer.writerows(pairs)
    return buf.getvalue()


def write_head_files(out_dir, head, train, val, test):
    folder = Path(out_dir) / head
    folder.mkdir(parents=True, exist_ok=True)
    for name, pairs in (("train", train), ("val", val), ("test", test)):
        (folder / f"{name}.csv").write_text(_csv(pairs))


def write_combined(path, rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    Path(path).write_text(buf.getvalue())


# ------------------------------------------------------------------ coverage
def coverage(tax, splits):
    """{head: {split: {value: count}}} over every taxonomy value of the head (zeros included)."""
    out = {}
    for head, parts in splits.items():
        out[head] = {}
        for split, pairs in parts.items():
            counts = Counter(v for _, v in pairs)
            out[head][split] = {v: counts.get(v, 0) for v in tax.values(head)}
    return out


def coverage_failures(cov, min_train):
    return [(head, value, n) for head in cov for value, n in cov[head]["train"].items() if n < min_train]


# ------------------------------------------------------------------ teacher generation (D7 steps 2-3)
def cells(tax):
    """Every allowed (intent, label, level) cell the teacher writes requests for."""
    return [(i, lab, lv) for i in tax.intents for lab in tax.allowed_labels(i) if lab not in GENERATED_EXCLUDED_LABELS
            for lv in tax.level_ids()]


def generation_prompt(tax, cell, k):
    intent, label, level = cell
    lv = tax.level(level)
    about = ("with no particular subject" if label == "none"
             else f"about {label}: {tax.labels[label].description}")
    return (
        f"Write {k} different requests a user might send to an AI assistant.\n"
        f"Every request must be of type '{intent}' ({tax.intents[intent].description}), {about}, and of "
        f"{level} difficulty ({lv.description}; on a 0-1 scale between {lv.from_:g} and {lv.to:g}).\n"
        "Vary the length, tone and phrasing: casual and formal, short and long, with and without typos. When a request "
        "works on a text (summarise, rewrite, translate, classify), include that text in the request. Write only the "
        f"requests, not answers. Reply with one JSON object: {{\"requests\": [{k} strings]}}."
    )


class CellCache:
    """A JSON-lines cache: generated requests per (cell, teacher, prompt hash) and check answers per
    (checker, text), so a re-run calls no model unless asked to regenerate."""

    def __init__(self, path, regenerate=False):
        self.path = Path(path)
        self.data = {}
        if self.path.is_file() and not regenerate:
            for line in self.path.read_text().splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self.data[entry["key"]] = entry["value"]

    def get(self, key):
        return self.data.get(key)

    def put(self, key, value):
        self.data[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps({"key": key, "value": value}) + "\n")


def _key(*parts):
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def generate_rows(tax, cell_list, k, *, generate, classify, teacher, checker, cache, excluded, progress=None,
                  relabelled=None, extra_batches=None):
    """Teacher rows for each cell. The checker classifies every request without seeing the cell; a request is kept
    when the checker agrees on the intent, and it takes the checker's label and level, which judge the text as
    written (the generator often drifts from its cell). Requests the checker calls `spam` are dropped: spam rows
    come from the SMS import only.

    `generate(cell, k) -> [str]` and `classify(text) -> (intent, label, level)` call the models.
    `relabelled` (a Counter) counts kept rows whose label or level differ from the cell's; `extra_batches` maps a
    label to extra generation batches for its cells, to top up a value the cross-check leaves short."""
    kept = []
    for n, cell in enumerate(cell_list, 1):
        prompt_hash = hashlib.sha256(generation_prompt(tax, cell, k).encode()).hexdigest()
        requests = []
        for batch in range(1 + (extra_batches or {}).get(cell[1], 0)):
            # Batch 0 keeps the original key, so caches written before batches existed still hit.
            gen_key = _key("gen", *cell, teacher, prompt_hash, *([str(batch)] if batch else []))
            batch_requests = cache.get(gen_key)
            if batch_requests is None:
                batch_requests = [t for t in generate(cell, k) if isinstance(t, str) and t.strip()][:k]
                cache.put(gen_key, batch_requests)
            requests += batch_requests
        for text in requests:
            # The checker answers in the taxonomy's vocabulary, so a new taxonomy version checks every request again.
            check_key = _key("check", checker, *([] if tax.version == 1 else [tax.hash()]), normalize(text))
            answer = cache.get(check_key)
            if answer is None:
                try:
                    answer = list(classify(text))
                except RoutingError:
                    answer = ["", "", ""]
                cache.put(check_key, answer)
            intent, label, level = cell
            got_intent, got_label, got_level = answer
            if not got_intent:
                excluded["teacher_failed"] += 1
                continue
            if got_intent != intent:
                excluded["teacher_disagrees"] += 1
                continue
            if got_label == "spam":
                excluded["teacher_spam"] += 1
                continue
            if relabelled is not None:
                relabelled["label"] += got_label != label
                relabelled["difficulty"] += got_level != level
            kept.append(row(text, got_intent, got_label, got_level, source=f"teacher:{teacher}"))
        if progress:
            progress(n, len(cell_list), cell)
    return kept


def llm_generate_fn(config, tax, *, transport=None, temperature=0.9):
    """A `generate` function writing a cell's requests with an OpenAI-compatible chat model."""
    from classifier_model.llm_backend import LLMBackend, _parse_json

    helper = LLMBackend(config, tax, transport=transport)

    def generate(cell, k):
        body = {"model": config.model,
                "messages": [{"role": "user", "content": generation_prompt(tax, cell, k)}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "requests", "schema": {
                    "type": "object", "properties": {"requests": {"type": "array", "items": {"type": "string"}}},
                    "required": ["requests"]}}}}
        if config.reasoning:
            body["max_completion_tokens"] = 8000
        else:
            body["temperature"] = temperature
            body["max_tokens"] = 4000
        if config.reasoning_effort:
            body["reasoning_effort"] = config.reasoning_effort
        url = config.base_url.rstrip("/")
        url += "/chat/completions" if url.endswith("/v1") else "/v1/chat/completions"
        with httpx.Client(timeout=max(config.timeout, 300), transport=transport) as client:
            resp = client.post(url, json=body, headers=helper._headers())
        if resp.status_code >= 400:
            raise RoutingError(502, f"teacher request failed (HTTP {resp.status_code})")
        data = _parse_json(resp.json()["choices"][0]["message"].get("content") or "")
        return list(data.get("requests") or []) if isinstance(data, dict) else []

    return generate


def llm_classify_fn(config, tax, *, transport=None):
    """A `classify` function answering through the routing contract (the cross-check)."""
    from classifier_model.llm_backend import LLMBackend

    backend = LLMBackend(config, tax, transport=transport)

    def classify(text):
        a = backend.route_one(text)
        return a.intent.value, a.label.value, a.difficulty.value

    return classify


def gold_candidates(generated, per_intent, seed=123):
    """Teacher drafts for a person to review into gold.csv: up to `per_intent` per intent, spread over labels and
    levels."""
    rng = random.Random(seed)
    by_intent = defaultdict(list)
    for r in generated:
        by_intent[r["intent"]].append(r)
    out = []
    for intent in sorted(by_intent):
        rows = by_intent[intent][:]
        rng.shuffle(rows)
        rows.sort(key=lambda r: (r["label"], r["difficulty"]))  # stable: interleave cells below
        buckets = defaultdict(list)
        for r in rows:
            buckets[(r["label"], r["difficulty"])].append(r)
        picked = []
        while len(picked) < per_intent and any(buckets.values()):
            for key in sorted(buckets):
                if buckets[key] and len(picked) < per_intent:
                    picked.append(buckets[key].pop())
        out += picked
    return out


# ------------------------------------------------------------------ the build
def build(tax, *, out_dir, gold_path, ag_news_dir=None, spam_dir=None, generated=(), seed=123, val_fraction=0.1,
          max_per_value=400, min_train=50, prior_excluded=None, ham_rows=300, casual=True):
    """Validate, de-duplicate and split; write routing.csv, the per-head files and the coverage report.

    Returns the report dict. Raises BuildError when the gold file is missing or a head value is under-covered
    (after writing the report, so the gap can be read)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    excluded = Counter(prior_excluded or {})  # e.g. the teacher step's teacher_disagrees
    gold_raw = read_gold(gold_path)
    if gold_raw is None:
        raise BuildError(f"The gold file {gold_path} does not exist. Review gold_candidates.csv by hand and copy the "
                         "checked rows (text,intent,label,difficulty) into it.")
    gold = validate(tax, gold_raw, Counter())  # an invalid gold row is a hand-editing mistake: report it separately
    gold_invalid = len(gold_raw) - len(gold)
    imported = (import_ag_news(ag_news_dir) if ag_news_dir else []) + (import_spam(spam_dir, ham_rows=ham_rows, seed=seed) if spam_dir else [])
    pool = validate(tax, imported + list(generated), excluded)
    pool = drop_leaks_and_duplicates(pool, gold, excluded)

    splits, written = {}, {}
    gold_keys = {normalize(g["text"]) for g in gold}
    for head in HEADS:
        train, val, test = head_splits(pool, gold, head, seed=seed, val_fraction=val_fraction,
                                       max_per_value=max_per_value)
        splits[head] = {"train": train, "val": val, "test": test}  # coverage counts distinct requests
        if casual:  # added per split after splitting, so a request and its casual form never straddle train/val
            rng = random.Random(f"{seed}:{head}:casual")
            train, val = with_casual(train, gold_keys, rng, excluded), with_casual(val, gold_keys, rng, excluded)
        written[head] = {"train": len(train), "val": len(val)}
        write_head_files(out_dir, head, train, val, test)
    write_combined(out_dir / "routing.csv", pool + gold)

    cov = coverage(tax, splits)
    failures = coverage_failures(cov, min_train)
    report = {
        "taxonomy_version": tax.version, "taxonomy_hash": tax.hash(),
        "rows": {"pool": len(pool), "gold": len(gold), "gold_invalid": gold_invalid},
        "sources": dict(sorted(Counter(r["source"] for r in pool).items())),
        "excluded": dict(sorted(excluded.items())),
        "coverage": cov, "min_train": min_train, "casual": casual, "written": written,
        "under_covered": [{"head": h, "value": v, "train": n} for h, v, n in failures],
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (out_dir / "report.md").write_text(report_markdown(report))
    if gold_invalid:
        raise BuildError(f"{gold_invalid} gold row(s) are not valid against the taxonomy; fix {gold_path}")
    if failures:
        listed = ", ".join(f"{h}={v} ({n})" for h, v, n in failures)
        raise BuildError(f"Under-covered head values (fewer than {min_train} training rows): {listed}")
    return report


def report_markdown(report):
    lines = [f"# Routing dataset report (taxonomy v{report['taxonomy_version']})", "",
             f"Pool rows: {report['rows']['pool']}; gold rows: {report['rows']['gold']}.", "",
             "Sources: " + ", ".join(f"{k} {v}" for k, v in report["sources"].items()), "",
             "Excluded: " + (", ".join(f"{k} {v}" for k, v in report["excluded"].items()) or "none"), ""]
    if report.get("casual"):
        lines += ["Casual forms added to train and val (counts below are distinct requests; rows written: "
                  + ", ".join(f"{h} {w['train']}/{w['val']}" for h, w in report["written"].items()) + ").", ""]
    for head, parts in report["coverage"].items():
        lines += [f"## {head}", "", "| value | train | val | test (gold) |", "|---|---|---|---|"]
        for value in parts["train"]:
            lines.append(f"| {value} | {parts['train'][value]} | {parts['val'][value]} | {parts['test'][value]} |")
        lines.append("")
    if report["under_covered"]:
        lines += [f"**Under-covered** (fewer than {report['min_train']} training rows): "
                  + ", ".join(f"{u['head']}={u['value']} ({u['train']})" for u in report["under_covered"]), ""]
    return "\n".join(lines)
