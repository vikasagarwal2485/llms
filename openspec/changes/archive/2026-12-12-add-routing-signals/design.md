# Design

## Context

- `classifier_model` fine-tunes GPT-2 (124M) into one single-label classifier per task config, and writes a self-contained bundle to `artifacts/<task>/`.
- `classifier_model.server` loads every bundle and serves `POST /classify`, which runs all tasks in one batch. Tasks whose frozen layers are identical share one pass through those layers (`multitask.py`), so another task with the default scope costs one transformer block per request.
- Labelled data exists only for SMS spam (`datasets/spam`) and AG News (`datasets/ag_news`, 4 × 1,000 training rows). There is no data for intent or difficulty.
- The eval_platform task catalog (v2) defines:
  - intents `chat`, `qa`, `reasoning`, `generation` and `classification`;
  - per-intent domains, which this change calls *labels*;
  - a `spam` guard;
  - difficulty bands `simple` [0, 0.35), `moderate` [0.35, 0.75) and `complex` [0.75, 1].

  Its custom-classifier integration reads `/classify` heads through signal maps: a head label maps to a guard, an intent, a domain or a difficulty score. This change keeps those ids so the maps are one-to-one. See proposal.md for why.
- `task-agnostic-classify` is implemented but not archived, so the main `classifier-serving` spec still describes the removed `POST /classify/{task}`.

## Goals / Non-Goals

**Goals:**
- Train intent, label and difficulty heads with the existing pipeline, unchanged.
- Give classifier and chat-model routing one contract, one vocabulary and one evaluation.
- Make the build of the training data repeatable from the repository, plus a teacher model and a hand-checked gold file.

**Non-Goals:**
- Better training algorithms (larger models, multi-label heads, calibration fitting). The report shows whether they are needed.
- Serving the chat model for answering. The `llm` backend only routes.
- Reading the eval_platform catalog at runtime.

## Decisions

### D1. Three independent heads, not one joint head
Intent, label and difficulty are three ordinary tasks (`tasks/intent.yaml`, `tasks/label.yaml`, `tasks/difficulty.yaml`).
- A joint head over (intent × label × level) would have about 60 sparse classes and need rows labelled on every dimension.
- Independent heads let each head train on the rows that have its value, so AG News and spam rows can train the label head alone. They reuse training, bundles and shared-trunk serving as they are, and map one-to-one to the platform's signal maps.

The cost is that independent heads can disagree with each other. D3 handles that.

**Alternative:** a label head per intent, so the label is conditioned on the intent. That needs one more task per intent, adds a dependency in serving, and only covers three intents with labels. Masking (D3) gets the same coherence from one head.

### D2. One flat label head, with `none` and `spam` in its vocabulary
- The label head's classes are every taxonomy label: 16 subject labels, plus `none` and `spam`.
- `none` covers `chat` and `classification`, and any request with no listed subject.
- `spam` is a label, not a separate guard field, so the contract stays at three fields. The platform maps `label = spam` to its `spam` guard with one signal map (`head: label, guard: spam, label: spam`) and maps the other labels to domains with a second one.

The existing `spam` task stays. Retiring it is a later decision based on the evaluation report.

**Alternative:** a `guards` object in the contract. It was rejected because there is one guard today, and a second classifier output for it would duplicate the `spam` task.

### D3. Coherence by masking at `/route`, never in `/classify`
- `/classify` keeps returning each head's raw answer, unchanged, so the platform's signal maps see true head outputs.
- `/route` applies the taxonomy: if the label head's top class is not allowed for the chosen intent, it takes the highest-probability allowed label and records `adjusted: ["label"]` (spec "Coherent label").
- The intent is never changed to fit the label. Intent picks the agent, so it is the more important answer, and its head is trained on more targeted data.

### D4. Difficulty as levels with score anchors
- The classifier predicts a level; that is what training data can be labelled with reliably.
- The contract also carries a 0–1 score, because the platform's bands and model tiers are defined on scores.
  - Classifier score: the probability-weighted mean of the anchors (0.15, 0.55, 0.85), clamped into the top level's range, so level and score never contradict.
  - Chat-model score: the model returns a score, and the level is derived from the taxonomy ranges.
- The anchors are the values the platform's `difficulty` signal map should use, so a level maps to the same score on both sides.

### D5. The taxonomy is owned here, aligned by id, and identified by version and hash
- `tasks/routing/taxonomy.yaml` is a copy of the platform catalog's values, not a live dependency. The llms repo stays independent of eval_platform.
- `GET /taxonomy` returns a version and a content hash, so the platform can detect drift.
- When the catalog adds an intent or domain, the taxonomy gets a new version, the data is rebuilt, and the heads are retrained.

**Alternative:** fetch the catalog from the platform at build time. That couples a model repo to a running platform, and makes builds depend on platform state.

### D6. Chat-model backend: OpenAI-compatible chat completions with JSON-schema output
- One adapter calls `POST {base_url}/v1/chat/completions` with `httpx`.
- It sends `response_format: {type: "json_schema", strict: true}`, with a schema whose enums are generated from the taxonomy: `intent`, `label`, `difficulty` (number 0–1) and `confidence.{intent,label,difficulty}`. Ollama (`qwen3:8b`, `gemma3`) and OpenAI (`o3-mini`) both accept this.
- Tool calling was rejected, because Ollama's `gemma3` has no tool support. JSON-schema output works on all three targets.
- The reply is parsed from `content`. `<think>…</think>` blocks and code fences are stripped before parsing, which also covers models that ignore `strict`.
- Validation checks the enums, intent–label coherence and the 0–1 ranges. On failure the adapter makes one retry that includes the validation message; if that fails, it returns 502.
- Configuration comes from server flags or environment: `--llm-base-url`, `--llm-model`, `--llm-api-key-env` (the variable's name, never its value), `--llm-timeout` (default 60 s) and `--llm-reasoning`.
  - With `--llm-reasoning` the adapter omits `temperature`, and sends `max_completion_tokens` instead of `max_tokens`. That is what `o3-mini` requires.
  - Without it, it sends `temperature: 0`.
  - `--llm-reasoning-effort` (optional) is sent as `reasoning_effort`. `none` turns off qwen3's thinking on Ollama, which takes a routing call from about 8 s to about 2 s with the same answers; `low`, `medium` and `high` tune `o3-mini`.
- The system prompt is generated deterministically from the taxonomy, using the descriptions, examples, allowed labels and level ranges. Its hash goes into `source`, so a report can tell prompt versions apart.

### D7. Building the dataset: import, generate with a teacher, cross-check, hand-checked gold
`examples/prepare_routing.py` writes `datasets/routing/routing.csv` (the combined file) and `datasets/routing/<head>/{train,val,test}.csv`. The steps:

1. **Import.** AG News maps to `world`, `sports`, `business` and `sci-tech`, SMS spam to `spam`, and a seeded sample of SMS ham (`--ham-rows`, default 300) to `none`. These rows train the label head only, because their intent is unknown. Ham was skipped at first; the first evaluation then showed the label head calling greetings `spam` (47 of 105 gold `none` rows), because spam was the only short casual text it had seen.
2. **Generate.** For each allowed (intent, label, level) cell, the teacher (D6 adapter) writes *k* requests at temperature 0.9. It gets the cell's descriptions and the level's meaning, and is told to vary length, register and phrasing. `none` cells for `qa`, `reasoning` and `generation` are included, so the label head learns `none` outside `chat`. `spam` cells are not generated: the label head learns `spam` from the SMS data, and a spam text has no meaningful intent or difficulty.
3. **Cross-check.** The same teacher, through the routing contract without seeing the cell, classifies each generated request. Rows whose intent disagrees are dropped (`teacher_disagrees`); rows the checker calls `spam` are dropped (`teacher_spam`).
   - Kept rows take the checker's label and level, not the cell's. The first full run (qwen3:8b, `effort=none`) showed why: requiring agreement on all three kept 818 of 2,410 requests, and the drops were generator drift, not checker error. Examples include a "Summarize this article…" request written for `translate`, and "Classify this as positive or negative" written for `complex`. The checker judges the text as written, so its answer is the better label; the cell only steers what gets written.
   - `--extra-batches LABEL=N` generates more batches for a label's cells, to top up a value that stays short.
   - A second teacher can be named to cross-check instead of the generator, to reduce self-agreement bias.
4. **Gold.** `datasets/routing/gold.csv` is written and checked by hand, and kept in git.
   - A helper writes `gold_candidates.csv` from teacher drafts, which a person edits; only reviewed rows are copied into `gold.csv`. The build never writes `gold.csv`.
   - Target size: at least 300 rows, at least 40 per intent, and every level present for every intent that can have it.
5. **Dedupe and split.**
   - Normalised-text duplicates of gold are dropped, then duplicates within the remaining rows.
   - Train and validation are split stratified, with seed 123.
   - Rows per value are capped (`--max-per-value`, default 400) so AG News does not dominate the label head. The first evaluation, with a cap of 1,000, had the label head reading "hi" as `sports`.
6. **Report.** Per head, split and value counts, plus excluded rows by reason. The build fails below the minimum coverage.

Generated rows are cached by a key of (cell, teacher, prompt hash, index). Re-running the build does not call the teacher again unless `--regenerate` is passed, so builds are repeatable and cheap.

### D8. Head training settings
- Each new task config uses `model_size: 124M`, `trainable: {last_blocks: 1}` (so it joins the shared trunk), `max_length: 128` and `epochs: 4`. `balance` is off, because D7's cap handles imbalance.
- After the first evaluation (difficulty exact 63% against a 70% target), `difficulty` uses `trainable: {last_blocks: 2}`, the lever below. It then shares the trunk up to block 9, which costs one more block per request.
- If difficulty misses its gate, the next step is `trainable: {last_blocks: 2}` or more data, not a bigger model. A bigger model would leave the shared trunk.

### D9. `/route` reuses `/classify`'s single pass
- The classifier backend calls `MultiTaskClassifier.predict` once and reads the `intent`, `label` and `difficulty` results.
- The other loaded tasks (`spam`, `ag_news`) run in the same batch. Leaving them in costs one block each and keeps a single code path.
- At startup the server checks each routing head's classes against the taxonomy (spec "Classifier backend") and marks the backend available or unavailable.

### D10. Evaluation runs the backends in-process
- `python -m classifier_model.route_eval --gold datasets/routing/gold.csv --backend classifier --backend llm:<base_url>#<model>[#reasoning] --gate classifier`
- It builds the same backend objects the server uses, so it needs no running server, and measures latency per call.
- It writes `reports/routing/<timestamp>.{json,md}`, and exits non-zero when a gated backend misses a target.

## Risks / Trade-offs

- **[Synthetic data does not look like real traffic]** Gold is written by hand to resemble real requests; the threshold table shows what accuracy each confidence level gives; and the platform keeps its routing model as the fallback below its `min_confidence` until the report supports removing it.
- **[The classifier inherits the teacher's biases]** It is measured only against human gold, never against the teacher; a second teacher can cross-check; and cross-backend agreement is reported next to accuracy.
- **[Difficulty is subjective, and GPT-2 124M may not separate the levels well]** The gate includes within-one-level accuracy, the score is anchored and clamped so a near-miss lands in the adjacent band, and D8 names the next lever to pull.
- **[A text that is spam also has a subject; a flat label head must choose]** For routing, spam short-circuits whatever the subject, so losing the topic of a spam text has no effect. The `spam` task also stays loaded as a second opinion.
- **[Taxonomy drift from the platform catalog]** The version and hash are exposed by `GET /taxonomy`. Startup checks catch heads trained on an older taxonomy. The platform follow-up compares hashes.
- **[Chat-model structured-output support varies by server version]** The adapter also parses fenced or bare JSON in `content`, retries once with the error, and returns a clear 502 rather than a guess.
- **[An API key leaking through errors]** The adapter builds its own error messages from the status code and the endpoint's error type, never echoes request headers, and tests assert that the key is absent from responses and logs.

## Migration Plan

1. Archive `task-agnostic-classify`, so the main serving spec describes `POST /classify`.
2. Land the taxonomy, dataset build, `/route`, `/taxonomy`, the llm backend and the evaluation. This is additive: `/classify` is unchanged, and the server starts without the new heads (the classifier backend then reports 503).
3. Write `gold.csv`, build the dataset, and train the three heads. Run `route_eval` with the classifier and at least one chat model. Iterate until the gates pass.
4. Restart the server; `/classify` now also returns `intent`, `label` and `difficulty`.
5. eval_platform follow-up:
   - catalog signal maps for the three heads;
   - `difficulty.estimate` stays `[classifier, llm, heuristic]`;
   - the routing model stays as the fallback, below each signal's `min_confidence` (chosen from the threshold table).

Rollback: delete `artifacts/{intent,label,difficulty}` and restart. `/classify` returns to the two original heads, and the platform falls back to its routing model on its own.

## Open Questions

- Whether gold candidates may be drawn from real eval_platform traces. That would need a PII review before anything enters git. The design works either way; it changes only where the candidate requests come from.
- The per-cell generation count *k* (start at 40) and the coverage minimum (50). Both are flags, set by the first coverage report.
