"""The routing answer (`POST /route`) and the classifier backend.

Every backend returns the same `RoutingAnswer`: an intent, a label allowed for that intent and a difficulty level with a
0-1 score inside the level's range, each with a confidence; plus the fields changed for coherence, the taxonomy
version and where the answer came from. `validate_answer` checks an answer against the taxonomy, so a backend can
never hand out an off-taxonomy or incoherent value.
"""

import logging
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger("classifier_model.routing")

HEADS = ("intent", "label", "difficulty")
CLASSIFIER_MODEL_ID = "classifier_model"


class RoutingError(Exception):
    """A routing failure carrying the HTTP status it maps to."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


# ------------------------------------------------------------------ the contract
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Scored(_Strict):
    value: str
    confidence: float = Field(ge=0, le=1)


class ScoredDifficulty(Scored):
    score: float = Field(ge=0, le=1)


class Source(_Strict):
    backend: Literal["classifier", "llm"]
    model: str
    latency_ms: float = Field(ge=0)
    prompt_hash: str | None = None


class RoutingAnswer(_Strict):
    intent: Scored
    label: Scored
    difficulty: ScoredDifficulty
    adjusted: list[Literal["intent", "label", "difficulty"]] = []
    taxonomy_version: int
    source: Source


def validate_answer(tax, answer):
    """Raise ValueError naming the field and value when `answer` is off-taxonomy or incoherent."""
    if answer.taxonomy_version != tax.version:
        raise ValueError(f"taxonomy_version {answer.taxonomy_version} is not {tax.version}")
    if answer.intent.value not in tax.intents:
        raise ValueError(f"intent {answer.intent.value!r} is not a taxonomy intent")
    if answer.label.value not in tax.labels:
        raise ValueError(f"label {answer.label.value!r} is not a taxonomy label")
    if not tax.is_allowed(answer.intent.value, answer.label.value):
        raise ValueError(f"label {answer.label.value!r} is not allowed for intent {answer.intent.value!r}")
    if answer.difficulty.value not in tax.level_ids():
        raise ValueError(f"difficulty {answer.difficulty.value!r} is not a taxonomy level")
    if tax.level_of(answer.difficulty.score) != answer.difficulty.value:
        raise ValueError(f"difficulty score {answer.difficulty.score:g} lies outside level {answer.difficulty.value!r}")
    return answer


# ------------------------------------------------------------------ coherence and difficulty (design D3, D4)
def coherent_label(tax, intent, label_probs):
    """(label, confidence, adjusted): the top label when it is allowed for `intent`, else the most probable allowed
    one, reported with its own probability."""
    top = max(label_probs, key=label_probs.get)
    if tax.is_allowed(intent, top):
        return top, float(label_probs[top]), False
    allowed = [lid for lid in tax.allowed_labels(intent) if lid in label_probs]
    if not allowed:  # the head knows none of this intent's labels
        return "none", 0.0, True
    best = max(allowed, key=label_probs.get)
    return best, float(label_probs[best]), True


def difficulty_from_probs(tax, level_probs):
    """(level, confidence, score): the most probable level, and the probability-weighted mean of the level anchors
    clamped into that level's range, so level and score never contradict."""
    level = max(level_probs, key=level_probs.get)
    total = sum(level_probs.values()) or 1.0
    weighted = sum(tax.level(lid).anchor * p for lid, p in level_probs.items()) / total
    return level, float(level_probs[level]), round(tax.clamp_to_level(weighted, level), 6)


# ------------------------------------------------------------------ the classifier backend
class ClassifierBackend:
    """Answers from the loaded `intent`, `label` and `difficulty` heads (design D9)."""

    name = "classifier"

    def __init__(self, classifier, tax):
        self.classifier = classifier
        self.tax = tax
        self.unavailable = None
        tasks = classifier.tasks if classifier is not None else {}
        missing = [h for h in HEADS if h not in tasks]
        if missing:
            self.unavailable = f"classifier routing heads not loaded: {', '.join(missing)}"
            logger.warning("%s", self.unavailable)
            return
        problems = []
        for head in HEADS:
            off = [c for c in tasks[head].label_names if c not in tax.values(head)]
            if off:
                problems.append(f"head '{head}' has classes not in taxonomy v{tax.version}: {', '.join(map(str, off))}")
        if problems:
            self.unavailable = "; ".join(problems)
            logger.error("Classifier routing backend unavailable: %s", self.unavailable)

    def route(self, texts):
        if self.unavailable:
            raise RoutingError(503, self.unavailable)
        start = time.perf_counter()
        results = self.classifier.predict(list(texts))
        latency = (time.perf_counter() - start) * 1000 / max(len(texts), 1)
        return [self._answer(r, latency) for r in results]

    def _answer(self, result, latency_ms):
        tax = self.tax
        intent = result["intent"]
        label, label_conf, adjusted = coherent_label(tax, intent["label"], result["label"]["probabilities"])
        level, level_conf, score = difficulty_from_probs(tax, result["difficulty"]["probabilities"])
        answer = RoutingAnswer(
            intent=Scored(value=intent["label"], confidence=float(intent["confidence"])),
            label=Scored(value=label, confidence=label_conf),
            difficulty=ScoredDifficulty(value=level, confidence=level_conf, score=score),
            adjusted=["label"] if adjusted else [],
            taxonomy_version=tax.version,
            source=Source(backend="classifier", model=CLASSIFIER_MODEL_ID, latency_ms=round(latency_ms, 3)),
        )
        return validate_answer(tax, answer)
