"""The chat-model routing backend (design D6): one OpenAI-compatible chat-completions endpoint - Ollama serving
`qwen3:8b` or `gemma3`, OpenAI serving `o3-mini`, any compatible server - answering the routing contract.

The model gets a system prompt and a JSON schema generated only from the taxonomy. Its reply is parsed (structured
output, or JSON written in the text: `<think>` blocks and code fences are stripped), validated against the taxonomy,
and retried once with the validation error. The API key is read from an environment variable named in the
configuration and never appears in a response, log line or error message.
"""

import json
import logging
import os
import re
import time
from dataclasses import dataclass

import httpx

from classifier_model.routing import RoutingAnswer, RoutingError, Scored, ScoredDifficulty, Source, validate_answer
from classifier_model.taxonomy import answer_schema, prompt_hash, routing_prompt

logger = logging.getLogger("classifier_model.llm_backend")

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
MAX_TOKENS = 512


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    model: str
    api_key_env: str | None = None  # the NAME of the environment variable holding the key, never the key
    timeout: float = 60.0
    reasoning: bool = False  # a reasoning model (o3-mini): no sampling parameters, max_completion_tokens
    # Sent as `reasoning_effort` when set: "none" turns off qwen3's thinking on Ollama (much faster), and
    # "low" / "medium" / "high" tune o3-mini.
    reasoning_effort: str | None = None

    @classmethod
    def parse(cls, spec, *, api_key_env=None, timeout=60.0):
        """`<base_url>#<model>[#reasoning][#effort=<value>]`, as used by route_eval's `--backend llm:<spec>`."""
        parts = spec.split("#")
        if len(parts) < 2 or not parts[0] or not parts[1]:
            raise ValueError(f"llm backend spec {spec!r} must be <base_url>#<model>[#reasoning][#effort=<value>]")
        effort = next((p.split("=", 1)[1] for p in parts[2:] if p.startswith("effort=")), None)
        return cls(parts[0], parts[1], api_key_env, timeout, reasoning="reasoning" in parts[2:], reasoning_effort=effort)


class _InvalidReply(ValueError):
    pass


def _parse_json(text):
    text = _THINK_RE.sub("", text or "").strip()
    for candidate in [*_FENCE_RE.findall(text), text]:
        candidate = candidate.strip()
        try:
            return json.loads(candidate)
        except ValueError:
            start, end = candidate.find("{"), candidate.rfind("}")
            if 0 <= start < end:
                try:
                    return json.loads(candidate[start:end + 1])
                except ValueError:
                    pass
    raise _InvalidReply("the reply is not a JSON object")


def _num(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise _InvalidReply(f"{field} must be a number from 0 to 1, got {value!r}")
    return float(value)


class LLMBackend:
    name = "llm"

    def __init__(self, config, tax, *, transport=None):
        self.config = config
        self.tax = tax
        self.prompt = routing_prompt(tax)
        self.schema = answer_schema(tax)
        self.prompt_hash = prompt_hash(tax)
        self._transport = transport

    # ------------------------------------------------------------------ public
    def route(self, texts):
        return [self.route_one(t) for t in texts]

    def route_one(self, text):
        messages = [{"role": "system", "content": self.prompt}, {"role": "user", "content": text}]
        start = time.perf_counter()
        with httpx.Client(timeout=self.config.timeout, transport=self._transport) as client:
            reply = self._call(client, messages)
            try:
                return self._answer(reply, start)
            except _InvalidReply as first:
                messages += [{"role": "assistant", "content": reply},
                             {"role": "user", "content": f"That answer is invalid: {first}. Reply again with one JSON "
                                                         "object that uses only the listed values."}]
                reply = self._call(client, messages)
                try:
                    return self._answer(reply, start)
                except _InvalidReply as second:
                    raise RoutingError(502, f"{self.config.model} gave an invalid routing answer twice: {second}") from None

    # ------------------------------------------------------------------ the endpoint
    def _body(self, messages):
        body = {
            "model": self.config.model,
            "messages": messages,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "route", "strict": True, "schema": self.schema}},
        }
        if self.config.reasoning:
            body["max_completion_tokens"] = MAX_TOKENS * 8  # reasoning tokens count against it
        else:
            body["temperature"] = 0
            body["max_tokens"] = MAX_TOKENS
        if self.config.reasoning_effort:
            body["reasoning_effort"] = self.config.reasoning_effort
        return body

    def _headers(self):
        headers = {"Content-Type": "application/json"}
        if self.config.api_key_env:
            key = os.environ.get(self.config.api_key_env)
            if not key:
                raise RoutingError(503, f"environment variable {self.config.api_key_env} (the llm API key) is not set")
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _call(self, client, messages):
        url = self.config.base_url.rstrip("/") + "/v1/chat/completions"
        if self.config.base_url.rstrip("/").endswith("/v1"):
            url = self.config.base_url.rstrip("/") + "/chat/completions"
        try:
            resp = client.post(url, json=self._body(messages), headers=self._headers())
        except httpx.TimeoutException:
            raise RoutingError(504, f"{self.config.model} did not answer within {self.config.timeout:g}s") from None
        except httpx.HTTPError as exc:
            raise RoutingError(502, f"could not reach the llm endpoint: {type(exc).__name__}") from None
        if resp.status_code >= 400:
            # Built from the status and the endpoint's error type only - never from request headers.
            kind = ""
            try:
                err = resp.json().get("error")
                kind = (err.get("type") or err.get("code") or "") if isinstance(err, dict) else ""
            except ValueError:
                pass
            what = "authentication failed" if resp.status_code in (401, 403) else "request failed"
            message = f"llm endpoint {what} (HTTP {resp.status_code}{', ' + str(kind) if kind else ''})"
            logger.warning("%s for model %s", message, self.config.model)
            raise RoutingError(502, message)
        try:
            choice = resp.json()["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise RoutingError(502, "the llm endpoint returned no chat completion") from None
        content = choice.get("content")
        if not content and choice.get("tool_calls"):  # some servers answer a schema request through a tool call
            content = choice["tool_calls"][0].get("function", {}).get("arguments")
        return content or ""

    # ------------------------------------------------------------------ the answer
    def _answer(self, reply, start):
        tax = self.tax
        data = _parse_json(reply)
        if not isinstance(data, dict):
            raise _InvalidReply("the reply is not a JSON object")
        intent, label = data.get("intent"), data.get("label")
        if intent not in tax.intents:
            raise _InvalidReply(f"intent {intent!r} is not one of {', '.join(tax.intents)}")
        if label not in tax.labels:
            raise _InvalidReply(f"label {label!r} is not one of {', '.join(tax.labels)}")
        if not tax.is_allowed(intent, label):
            raise _InvalidReply(f"label {label!r} is not allowed for intent {intent!r}; "
                                f"use one of {', '.join(tax.allowed_labels(intent))}")
        score = _num(data.get("difficulty"), "difficulty")
        conf = data.get("confidence")
        if not isinstance(conf, dict):
            raise _InvalidReply("confidence must be an object with intent, label and difficulty")
        answer = RoutingAnswer(
            intent=Scored(value=intent, confidence=_num(conf.get("intent"), "confidence.intent")),
            label=Scored(value=label, confidence=_num(conf.get("label"), "confidence.label")),
            difficulty=ScoredDifficulty(value=tax.level_of(score), score=score,
                                        confidence=_num(conf.get("difficulty"), "confidence.difficulty")),
            adjusted=[],
            taxonomy_version=tax.version,
            source=Source(backend="llm", model=self.config.model,
                          latency_ms=round((time.perf_counter() - start) * 1000, 3), prompt_hash=self.prompt_hash),
        )
        return validate_answer(tax, answer)
