# Implementation notes

## 3.3 Chat-model smoke test (2026-12-06)

Local Ollama (`http://localhost:11434`), taxonomy v1, five sample requests through `LLMBackend.route_one`.
`gemma3` is not installed locally; `gemma4:e4b` was used for the gemma family. `o3-mini` was not run: no
`OPENAI_API_KEY` was available in the environment.

```bash
PYTHONPATH=. .myenv/bin/python smoke_route.py qwen3:8b gemma4:e4b
```

| model | request | intent | label | level | score | confidence (i/l/d) | latency |
|---|---|---|---|---|---|---|---|
| qwen3:8b | hi there, thanks for the help yesterday! | chat | none | simple | 0.10 | 0.95/0.95/0.90 | 15.4 s |
| qwen3:8b | Who won the 2022 World Cup? | qa | sports | simple | 0.25 | 0.95/0.95/0.90 | 8.8 s |
| qwen3:8b | Solve 2x + 3 = 11 and explain each step | reasoning | algebra | moderate | 0.40 | 0.95/0.95/0.90 | 9.3 s |
| qwen3:8b | Translate this into French: see you tomorrow | generation | translate | simple | 0.20 | 0.95/0.95/0.90 | 6.7 s |
| qwen3:8b | WINNER!! Claim your free $1000 gift card now… | chat | spam | simple | 0.20 | 0.95/0.95/0.75 | 11.1 s |
| gemma4:e4b | hi there, thanks for the help yesterday! | chat | none | simple | 0.10 | 1.00/1.00/1.00 | 11.9 s |
| gemma4:e4b | Who won the 2022 World Cup? | qa | sports | simple | 0.10 | 0.98/0.98/0.95 | 6.2 s |
| gemma4:e4b | Solve 2x + 3 = 11 and explain each step | reasoning | algebra | moderate | 0.35 | 1.00/1.00/1.00 | 8.1 s |
| gemma4:e4b | Translate this into French: see you tomorrow | generation | translate | simple | 0.10 | 0.98/0.98/0.95 | 5.0 s |
| gemma4:e4b | WINNER!! Claim your free $1000 gift card now… | chat | spam | simple | 0.10 | 0.95/0.95/0.90 | 9.7 s |

All ten answers were schema-valid on the first attempt, with no retries. Both models agree on every intent, label and
level. Note that self-reported confidences cluster at 0.9–1.0: chat-model confidence is weakly informative, which is
what the evaluation's threshold table measures.

## Additions during implementation

- **`reasoning_effort`** (`--llm-reasoning-effort`, `#effort=<value>` in backend specs): with `none`, qwen3:8b on Ollama
  answers a routing call in about 2 s instead of about 8 s, with the same five smoke-test answers (one difficulty score
  moved from 0.40 to 0.65, still `moderate`). This makes a 63-cell x 40-request teacher build about 1.5 hours instead of 6.
- **Spam cells are not generated** (design D7): `spam` comes from the SMS import only.
- The `/route` server tests live in `tests/test_route_server.py`, next to the unchanged `tests/test_server.py`.

## Teacher build (5.6), in progress

`examples/prepare_routing.py --teacher "http://localhost:11434#qwen3:8b#effort=none" --gold-candidates 80`.
The first cell (`chat/none/simple`) kept 47 of 64 checked requests. The dropped ones were mostly `summarise` / `rewrite`
requests the generator wrote into the chat cell, which is what the cross-check is for.

**First full run failed coverage (2026-12-06).** The full 63-cell run wrote 2,410 requests. Requiring the checker to
agree on intent, label and level kept only 818, leaving 13 values under the 50-row minimum. The disagreements, by field
(a request can disagree on more than one):

| field | disagreements | main pattern |
|---|---|---|
| level | 1,267 | complex written, checker says moderate (420); moderate written, checker says simple (357) |
| label | 528 | generation labels swapped (`summarise` / `rewrite` / `translate` / `draft`); `logic` puzzles read as `arithmetic` |
| intent | 274 | `qa` and `chat` cells producing generation-style requests |

Reading the requests showed generator drift, not checker error: for example, "Rewrite this email in a more formal tone"
was written for `rewrite/complex`, and a "Summarize this article…" request for `translate`. Decision (user-approved): keep
requests whose intent agrees, take the checker's label and level, and drop checker-`spam` (design D7 step 3 and the
"Teacher-generated rows" requirement updated). A simulation on the cache gave about 2,100 rows, with every value at 50
or more except `logic` (about 47), so `--extra-batches logic=2` tops it up.

The rebuild kept 2,332 teacher rows and passed coverage: every value has at least 59 training rows.

## 7.2 Evaluation, round 1 (`reports/routing/20261206T131115Z.md`)

| backend | intent macro-F1 | label macro-F1 | difficulty exact | within one | p50 latency |
|---|---|---|---|---|---|
| classifier (gated) | 0.656 MISSED | 0.658 MISSED | 63.0% MISSED | 98.3% met | 23 ms |
| qwen3:8b (`effort=none`) | 0.931 | 0.832 | 78.0% | 97.7% | 2.5 s |

The teacher meets every target, so the classifier's gap is the training data, not the taxonomy or the gold file:

- **Label:** 70 of 129 errors predict `spam`, including 47 of the 105 gold `none` rows ("ok cool", "good morning :)"). SMS spam was the only short casual text in training. AG News (900 rows per news label) also pulled short texts toward news labels ("hi" was read as `sports`).
- **Intent:** chat F1 0.49. Gold chat is terse ("yo", "bye for now"), while the 59 generated chat rows were full sentences. Classification F1 0.44, mostly read as generation.
- **Difficulty:** 50 gold `moderate` rows were read as `simple`, the same one-level-easier lean the teacher showed as a checker.

Round 2 (user-approved): import 300 SMS ham rows as `none`, cap each value at 400, run `--extra-batches none=2` (more chat
and classification requests), and train difficulty with `last_blocks: 2` (D8).

## 7.2 Evaluation, round 2 (`reports/routing/20261206T155659Z.md`)

The build kept 3,236 teacher rows. Chat training rows rose from 59 to 157, and classification from 92 to 264.

| backend | intent macro-F1 | label macro-F1 | difficulty exact | within one | p50 latency |
|---|---|---|---|---|---|
| classifier, round 1 | 0.656 | 0.658 | 63.0% | 98.3% | 23 ms |
| classifier, round 2 (gated) | 0.695 MISSED | 0.701 MISSED | 63.0% MISSED | 97.0% met | 24 ms |
| qwen3:8b (round 1 run; it does not depend on the training data) | 0.931 | 0.832 | 78.0% | 97.7% | 2.5 s |

What changed and what didn't:
- **Label:** false `spam` on gold `none` rows fell from 47 to 11, and label macro-F1 rose by 0.04.
- **Intent:** barely moved. The remaining chat errors are one-to-three-word messages ("hi", "yo", "ok cool", "bye for now"). Even with extra batches, the teacher writes chat as full sentences ("Thanks for the quick response!"). The classifier answers these with low confidence (0.29–0.54), so a confidence threshold routes them to the fallback. Classification requests are still often read as generation (16).
- **Difficulty:** unchanged at 63%. Two trainable blocks did not help. The gold author's scale sits about half a level above the teacher's, which the classifier learned; qwen3 itself reaches only 78%.

### Recorded gap (task 7.2)

The classifier misses three gates; within-one difficulty passes. **The classifier does not yet replace the routing
model.** It is usable as a fast path above a confidence threshold (below), with the routing model, or this repository's
`llm` backend, as the fallback. Next levers, in order of expected value:

1. **Real or hand-written short chat.** Add a few hundred terse messages, from reviewed eval_platform traces (needs the PII review in Open Questions) or written by hand, as training rows. This is the largest intent error.
2. **A stronger or second checker** (`--checker`, for example `gemma4:e4b` or `o3-mini`), so the relabelled level is not one model's scale.
3. **Re-anchoring difficulty**: let a person review a sample of generated rows, and check whether the gold scale or the teacher's scale is the intended one before generating more.

## Taxonomy v2 and round 3 (`reports/routing/20261210T200314Z.md`, 2026-12-10)

**Why v2:** the help-center QA agent behind the platform's `qa` kind answers only from its documents, so it replied "I
don't know" to general-knowledge questions. v2 splits `support` (the user's account, billing, orders or the product;
label `product`) from `qa` (general knowledge; labels `world`, `sports`, `business`, `sci-tech`). Gold grew to 340 rows:
the 12 `product` rows moved to `support`, and 40 new support rows were written. The teacher re-checked every cached
request (the check key now includes the taxonomy hash), and kept 3,577 rows.

**The casual-form fix.** The first v2 training run scored intent macro-F1 0.665, and support recall was 50%. The heads
had learned the teacher's style: "How do I change my email address?" -> support 1.00, while "how do i change my email
address" -> classification 0.59; likewise "what is the capital of spain" -> generation. The build now adds the
lower-cased, unpunctuated form of each train and val request (left out when it would equal a gold row: 4 cases).
Nothing else changed.

| backend | intent macro-F1 | label macro-F1 | difficulty exact | within one | p50 latency |
|---|---|---|---|---|---|
| classifier, round 2 (v1) | 0.695 | 0.701 | 63.0% | 97.0% | 24 ms |
| classifier, v2 without casual forms | 0.665 | 0.694 | 68.2% | 97.9% | 23 ms |
| **classifier, round 3 (v2, gated)** | **0.854 met** | 0.753 MISSED | 69.4% MISSED | 96.8% met | 23 ms |
| qwen3:8b `effort=none` (v2) | 0.922 | 0.812 | 78.8% | 97.9% | 2.3 s |

- **qa vs support:** the classifier never confuses them on gold (0 either way); qwen3 also 0. Support recall rose from
  50% to 81%; most remaining support errors go to reasoning (6, long multi-step account requests).
- **Chat:** recall from 40% to 80%. "hi" and "yo" still come out as low-confidence support (0.36), so they fall back.
- **Still missed:** label macro-F1 (weakest: spam 0.51, rewrite 0.57, summarise 0.64) and difficulty exact (moderate
  F1 0.52). The levers in the round-2 gap still apply to these two.

Threshold table (coverage / accuracy):

| field | >= 0.6 | >= 0.7 | >= 0.8 | >= 0.9 |
|---|---|---|---|---|
| intent | 92.6% / 89.8% | 89.1% / 92.1% | 85.0% / 93.1% | 77.6% / 95.8% |
| label | 75.6% / 85.6% | 69.7% / 87.8% | 61.8% / 92.4% | 54.7% / 94.1% |
| difficulty | 91.2% / 72.3% | 80.9% / 75.6% | 67.1% / 74.6% | 54.1% / 76.1% |

## 8.2 eval_platform hand-off

Taxonomy **v2**, hash `sha256:a85c90c2146547e32c59b19d891ba1ea17ff85b46c3c914e7f29b3ca01fc0684` (`GET /taxonomy`). The
ids match the platform catalog from v5 (intents `chat`, `qa`, `support`, ...; `qa` -> kind `chatbot`, `support` ->
kind `qa`), so each signal map is one to one. Suggested `min_confidence` values come from the round-3 threshold table
(340 gold rows):

| head | catalog signal map | suggested `min_confidence` | at that threshold |
|---|---|---|---|
| `intent` | `head: intent` -> intent (identity, six intents) | **0.8** | 85% of requests, 93.1% accurate (qwen3: 92.4%) |
| `label` | `head: label` -> domain (identity for the subject labels; `none` maps to no domain) | **0.8** | 62% of requests, 92.4% accurate |
| `label` (guard) | **not yet:** `label = spam` has F1 0.51 on gold. Keep the guard on the existing `spam` head | - | - |
| `difficulty` | `head: difficulty`, scores `{simple: 0.15, moderate: 0.55, complex: 0.85}` | **0.7** (was 0.9: accuracy is flat from 0.7 up, so 0.9 only lost coverage) | 81% of requests, 75.6% accurate (qwen3: 78.8%) |

Below a threshold, the catalog's `signal.missing()` leaves the dimension to the `route_request` completion, so the
routing model stays as the fallback. Keep `difficulty.estimate` as `[classifier, llm, heuristic]`.

Alternative: point the routing-model fallback at this repository's `POST /route` with `backend: "llm"` and `qwen3:8b`
(`#effort=none`). It meets every gate (v2: intent 0.92, label 0.81, difficulty 79%) with the same contract and vocabulary,
at about 2.3 s per request.
