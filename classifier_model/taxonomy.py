"""The routing taxonomy: intents, the labels each intent may carry, and difficulty levels (tasks/routing/taxonomy.yaml).

Also generates, deterministically, the chat-model routing prompt and the JSON schema of its answer, so a taxonomy
version fully determines what every routing backend may say.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_PATH = Path("tasks/routing/taxonomy.yaml")
ID_RE = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
DIMENSIONS = ("intent", "label", "difficulty")


class TaxonomyError(ValueError):
    pass


@dataclass(frozen=True)
class Intent:
    id: str
    description: str
    examples: tuple
    labels: tuple  # the labels listed under this intent (not the any-intent ones)


@dataclass(frozen=True)
class Label:
    id: str
    description: str
    any_intent: bool


@dataclass(frozen=True)
class Level:
    id: str
    from_: float
    to: float
    anchor: float
    description: str


def _check_id(kind, value):
    if not isinstance(value, str) or not ID_RE.match(value):
        raise TaxonomyError(f"{kind} id {value!r} must be lowercase letters, digits, '-' or '_'")


def _mapping(data, key):
    value = data.get(key)
    if not isinstance(value, dict) or not value:
        raise TaxonomyError(f"'{key}' must be a non-empty mapping")
    return value


class Taxonomy:
    def __init__(self, data):
        if not isinstance(data, dict):
            raise TaxonomyError("The taxonomy must be a mapping")
        self.raw = data
        version = data.get("version")
        if not isinstance(version, int) or isinstance(version, bool) or version < 1:
            raise TaxonomyError("'version' must be a positive integer")
        self.version = version

        self.labels = {}
        for lid, spec in _mapping(data, "labels").items():
            _check_id("label", lid)
            spec = spec or {}
            if not isinstance(spec.get("description"), str) or not spec["description"].strip():
                raise TaxonomyError(f"label '{lid}' needs a description")
            self.labels[lid] = Label(lid, spec["description"], bool(spec.get("any_intent", False)))

        self.intents = {}
        for iid, spec in _mapping(data, "intents").items():
            _check_id("intent", iid)
            spec = spec or {}
            if not isinstance(spec.get("description"), str) or not spec["description"].strip():
                raise TaxonomyError(f"intent '{iid}' needs a description")
            labels = spec.get("labels") or []
            if len(set(labels)) != len(labels):
                raise TaxonomyError(f"intent '{iid}' lists a label twice")
            for lid in labels:
                if lid not in self.labels:
                    raise TaxonomyError(f"intent '{iid}' lists unknown label '{lid}'")
            self.intents[iid] = Intent(iid, spec["description"], tuple(spec.get("examples") or ()), tuple(labels))

        levels = data.get("difficulty")
        if not isinstance(levels, list) or not levels:
            raise TaxonomyError("'difficulty' must be a non-empty list of levels")
        seen = set()
        parsed = []
        for spec in levels:
            if not isinstance(spec, dict):
                raise TaxonomyError("each difficulty level must be a mapping")
            lid = spec.get("id")
            _check_id("level", lid)
            if lid in seen:
                raise TaxonomyError(f"duplicate level id '{lid}'")
            seen.add(lid)
            try:
                lo, hi, anchor = float(spec["from"]), float(spec["to"]), float(spec["anchor"])
            except (KeyError, TypeError, ValueError):
                raise TaxonomyError(f"level '{lid}' needs numeric 'from', 'to' and 'anchor'") from None
            if not 0 <= lo < hi <= 1:
                raise TaxonomyError(f"level '{lid}' has an empty or out-of-range score range [{lo:g}, {hi:g})")
            parsed.append(Level(lid, lo, hi, anchor, spec.get("description") or ""))
        parsed.sort(key=lambda lv: lv.from_)
        if parsed[0].from_ != 0:
            raise TaxonomyError(f"level '{parsed[0].id}' must start at 0 (the levels leave [0, {parsed[0].from_:g}) uncovered)")
        if parsed[-1].to != 1:
            raise TaxonomyError(f"level '{parsed[-1].id}' must end at 1 (the levels leave [{parsed[-1].to:g}, 1] uncovered)")
        for a, b in zip(parsed, parsed[1:]):
            if b.from_ > a.to:
                raise TaxonomyError(f"level '{b.id}' leaves a gap [{a.to:g}, {b.from_:g}) after level '{a.id}'")
            if b.from_ < a.to:
                raise TaxonomyError(f"level '{b.id}' overlaps level '{a.id}'")
        for i, lv in enumerate(parsed):
            last = i == len(parsed) - 1
            if not (lv.from_ <= lv.anchor < lv.to or (last and lv.anchor == lv.to)):
                raise TaxonomyError(f"level '{lv.id}' anchor {lv.anchor:g} lies outside its range")
        self.levels = parsed

    # ------------------------------------------------------------------ queries
    def allowed_labels(self, intent):
        """The labels `intent` may carry, in taxonomy order: its own, then the any-intent ones."""
        own = self.intents[intent].labels
        return tuple(own) + tuple(lid for lid, lab in self.labels.items() if lab.any_intent and lid not in own)

    def is_allowed(self, intent, label):
        return intent in self.intents and label in self.allowed_labels(intent)

    def level_ids(self):
        return [lv.id for lv in self.levels]

    def level(self, level_id):
        for lv in self.levels:
            if lv.id == level_id:
                return lv
        raise KeyError(level_id)

    def level_of(self, score):
        """The level whose range holds `score` (the last level is closed at 1)."""
        for lv in self.levels:
            if lv.from_ <= score < lv.to:
                return lv.id
        return self.levels[-1].id

    def clamp_to_level(self, score, level_id):
        """`score` moved into `level_id`'s range; the upper bound stays exclusive except for the last level."""
        lv = self.level(level_id)
        if lv is self.levels[-1]:
            return min(max(score, lv.from_), lv.to)
        return min(max(score, lv.from_), lv.to - 1e-6)

    def values(self, dimension):
        if dimension == "intent":
            return list(self.intents)
        if dimension == "label":
            return list(self.labels)
        if dimension == "difficulty":
            return self.level_ids()
        raise KeyError(dimension)

    # ------------------------------------------------------------------ identity
    def normalized(self):
        return {
            "version": self.version,
            "intents": {i.id: {"description": i.description, "examples": list(i.examples), "labels": list(i.labels)}
                        for i in self.intents.values()},
            "labels": {lab.id: {"description": lab.description, "any_intent": lab.any_intent}
                       for lab in self.labels.values()},
            "difficulty": [{"id": lv.id, "from": lv.from_, "to": lv.to, "anchor": lv.anchor,
                            "description": lv.description} for lv in self.levels],
        }

    def hash(self):
        canonical = json.dumps(self.normalized(), sort_keys=True, separators=(",", ":"))
        return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()

    def describe(self):
        """The `GET /taxonomy` body."""
        body = self.normalized()
        body["hash"] = self.hash()
        for iid, spec in body["intents"].items():
            spec["allowed_labels"] = list(self.allowed_labels(iid))
        return body


def load_taxonomy(path=DEFAULT_PATH):
    path = Path(path)
    if not path.is_file():
        raise TaxonomyError(f"Taxonomy file does not exist: {path}")
    return Taxonomy(yaml.safe_load(path.read_text()))


# ------------------------------------------------------------------ chat-model contract
def answer_schema(tax):
    """JSON schema of a chat model's routing answer; enums come only from the taxonomy."""
    conf = {"type": "number", "minimum": 0, "maximum": 1}
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "intent": {"type": "string", "enum": list(tax.intents)},
            "label": {"type": "string", "enum": list(tax.labels)},
            "difficulty": {"type": "number", "minimum": 0, "maximum": 1},
            "confidence": {
                "type": "object",
                "additionalProperties": False,
                "properties": {d: conf for d in DIMENSIONS},
                "required": list(DIMENSIONS),
            },
        },
        "required": ["intent", "label", "difficulty", "confidence"],
    }


def routing_prompt(tax):
    """The system prompt telling a chat model how to classify a request against the taxonomy."""
    lines = [
        "You route requests for an AI agent platform. Classify the user's request; do not answer, solve or comment "
        "on it. Reply with one JSON object only, with these fields:",
        "- intent: what is being asked, exactly one intent id from the list below.",
        "- label: what it is about, one label id allowed for that intent.",
        "- difficulty: how hard the request is to answer well, a number from 0 to 1.",
        "- confidence: your confidence (0 to 1) in each of intent, label and difficulty. Say how sure you really are.",
        "",
        "Intents (with the labels each may carry):",
    ]
    for intent in tax.intents.values():
        line = f"- {intent.id}: {intent.description}"
        if intent.examples:
            line += " Examples: " + "; ".join(json.dumps(e) for e in intent.examples) + "."
        line += " Labels: " + ", ".join(tax.allowed_labels(intent.id)) + "."
        lines.append(line)
    lines += ["", "Labels:"]
    lines += [f"- {lab.id}: {lab.description}" for lab in tax.labels.values()]
    lines += ["", "Difficulty levels (score ranges):"]
    for i, lv in enumerate(tax.levels):
        bracket = "]" if i == len(tax.levels) - 1 else ")"
        lines.append(f"- {lv.id} [{lv.from_:g}, {lv.to:g}{bracket}: {lv.description}".rstrip(": "))
    return "\n".join(lines)


def prompt_hash(tax):
    material = routing_prompt(tax) + "\n" + json.dumps(answer_schema(tax), sort_keys=True)
    return "sha256:" + hashlib.sha256(material.encode()).hexdigest()[:16]
