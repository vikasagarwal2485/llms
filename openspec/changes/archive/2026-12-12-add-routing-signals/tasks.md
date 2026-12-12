# Tasks

## 0. Prerequisite

- [x] 0.1 Archive `task-agnostic-classify` (`openspec archive task-agnostic-classify`), and verify that `openspec/specs/classifier-serving/spec.md` describes `POST /classify` and no longer describes `POST /classify/{task}`

## 1. Routing taxonomy

- [x] 1.1 Write `tasks/routing/taxonomy.yaml` with the shipped vocabulary: version 1; five intents with descriptions, examples and allowed labels; 16 subject labels, plus `none` and `spam`, both allowed with every intent; levels `simple`, `moderate` and `complex` with ranges and anchors 0.15, 0.55 and 0.85. Verify every id matches the eval_platform catalog v2 intents, domains and bands
- [x] 1.2 Implement `classifier_model/taxonomy.py`: load and validate (ids, label references, contiguous level coverage, anchors inside ranges, duplicates); allowed labels per intent; level for a score; content hash. Verify with `tests/test_taxonomy.py`, which covers every scenario of the "Versioned routing taxonomy" and "Initial routing vocabulary" requirements
- [x] 1.3 Generate the routing JSON schema and system prompt from the taxonomy, deterministically, with a prompt hash. Verify by a test that the same taxonomy gives byte-identical output, and that the schema's enums equal the taxonomy's ids

## 2. Routing contract and classifier backend

- [x] 2.1 Define the routing response model (intent, label and difficulty with value, confidence and score; `adjusted`; `taxonomy_version`; `source`) in `classifier_model/routing.py`. Verify that a test validates a hand-written answer and rejects an off-taxonomy one
- [x] 2.2 Implement label coherence masking (D3) and the clamped anchor-weighted difficulty score (D4). Verify with tests for the "Label adjusted", "Spam kept with any intent" and "Score follows the level" scenarios
- [x] 2.3 Implement the classifier backend on top of `MultiTaskClassifier.predict`, including the startup check of head classes against the taxonomy and the unavailable state. Verify with tests on tiny fake bundles for "Heads missing" and "Head out of step with the taxonomy"

## 3. Chat-model backend

- [x] 3.1 Implement `classifier_model/llm_backend.py`, the OpenAI-compatible adapter over `httpx`:
  - JSON-schema `response_format`;
  - `<think>`, fence and bare-JSON parsing;
  - validation against the taxonomy;
  - one corrective retry;
  - 502, 504 and 503 errors;
  - `--llm-reasoning` handling (no `temperature`, `max_completion_tokens`).

  Verify with tests against an `httpx.MockTransport` for the scenarios "Chat model answer", "Off-taxonomy reply repaired", "Off-taxonomy reply not repaired", "Reasoning model" and "Backend not configured"
- [x] 3.2 Read the API key only from the configured environment variable name, and build error messages without request headers. Verify with a test that triggers a 401 and asserts the key is absent from the response body and the captured logs
- [x] 3.3 Run a manual smoke test against local Ollama `qwen3:8b` and `gemma3`, and, if a key is available, OpenAI `o3-mini`. Verify that each returns a schema-valid answer for five sample requests, and record the commands and outputs in the change notes

## 4. HTTP endpoints

- [x] 4.1 Add `GET /taxonomy` and `POST /route` (`text` or `texts`, at most 64; optional `backend`; configured default) to `classifier_model/server.py`, plus the `--taxonomy`, `--route-default-backend` and `--llm-*` flags. Verify with `tests/test_server.py` cases for every scenario of "Taxonomy discovery", "Routing answer" and "One contract for every backend" (same-schema check across a fake classifier and a mocked llm)
- [x] 4.2 Confirm `/classify` is unchanged. Verify that the existing `tests/test_server.py` and `tests/test_multitask.py` pass without edits

## 5. Routing dataset

- [x] 5.1 Implement import in `examples/prepare_routing.py`: AG News to `world`, `sports`, `business` and `sci-tech`, and SMS spam to `spam`, label head only, with `source` set. Verify with a test on small fixture CSVs for the "AG News mapping" and "Partial row" scenarios
- [x] 5.2 Implement row validation with exclusion reasons, gold-leak removal, the per-value cap, stratified seeded splits and per-head file output. Verify with tests for "Off-taxonomy value", "Label not allowed for intent", "Leak prevented", "Gold is the test split" and "Reproducible splits" (byte-identical files over two runs)
- [x] 5.3 Implement teacher generation per allowed cell, an independent cross-check classification through the llm backend (optionally with a second teacher), and a cache keyed by (cell, teacher, prompt hash, index). Verify with mocked-teacher tests for "Agreeing request kept" and "Disagreeing request dropped", and that a second run makes no teacher calls without `--regenerate`
- [x] 5.4 Implement the coverage report and the minimum-coverage failure. Verify with a test for "Under-covered value"
- [x] 5.5 Add the `gold_candidates.csv` helper, then hand-review and write `datasets/routing/gold.csv`: at least 300 rows, at least 40 per intent, every level for every intent that can have it. Verify that the build's report shows the gold counts, and that the build never modifies `gold.csv`
- [x] 5.6 Run the full build with `qwen3:8b` as the teacher. Verify that it exits 0, that the coverage report meets the minimum for every head value, and commit the report

## 6. Train the heads

- [x] 6.1 Add `tasks/intent.yaml`, `tasks/label.yaml` and `tasks/difficulty.yaml` (D8 settings, each with a description). Verify that `config_from_dict` accepts all three
- [x] 6.2 Train the three tasks. Verify that each writes a bundle under `artifacts/`, that the server logs them in the shared-trunk group, and that `GET /tasks` lists their labels as taxonomy ids
- [x] 6.3 Verify the "Trainable output" scenario: each head's classes equal the taxonomy values present in its training split, and the classifier backend starts as available

## 7. Routing evaluation

- [x] 7.1 Implement `classifier_model/route_eval.py`:
  - per-field metrics, difficulty exact and within-one-level accuracy, and score error;
  - adjusted share, latency p50 and p95;
  - confidence threshold tables;
  - pairwise agreement with examples;
  - failures by type;
  - gates and exit code;
  - JSON and Markdown output.

  Verify with tests on fixed fake backends for every scenario of the routing-evaluation spec
- [x] 7.2 Run the evaluation with the classifier gated and `qwen3:8b` (and `o3-mini` if available) ungated. Verify that the report is written under `reports/routing/`. If a gate is missed, apply D8's next lever and re-run until the gates pass, or record the gap in the change notes

## 8. Documentation and hand-off

- [x] 8.1 Add a README "Routing" section: the taxonomy, the dataset build, training the heads, `/route` and `/taxonomy` with example requests and responses, the llm backend flags (key by environment variable name), and `route_eval`. Verify that every command in the section runs as written
- [x] 8.2 Write the eval_platform hand-off note in the change notes, using the anchors and the thresholds chosen from the report:
  - catalog signal maps `head: intent`, `head: label` (a guard `spam` plus a domain map) and `head: difficulty` (`{simple: 0.15, moderate: 0.55, complex: 0.85}`);
  - suggested `min_confidence` per head;
  - the taxonomy version and hash.

  Verify that the note's values match the trained heads and the report
- [x] 8.3 Run the full test suite (`pytest`), and run `openspec validate add-routing-signals --strict`. Verify that both pass
