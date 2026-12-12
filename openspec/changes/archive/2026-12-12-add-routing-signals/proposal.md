# Proposal

## Why

An agent platform that routes requests (the eval_platform task catalog) needs three facts about every request: **what is asked** (intent: `chat`, `qa`, `reasoning`, `generation`, `classification`), **what it is about** (a label such as `sports`, `world`, `arithmetic`, `translate`, or `spam`), and **how hard it is** (a difficulty level). Today the local classifier only answers `spam`/`ham` and an AG News topic. The platform therefore asks a chat model (`qwen3:8b`) for the intent and the difficulty on every turn. That costs a model call, adds seconds of latency, and gives non-deterministic routing.

If the local classifier produces all three, the routing model is no longer needed on the common path. Chat models (qwen3:8b, gemma, o3-mini) still need to return exactly the same answer shape, so that:
- they can be used where no classifier is trained;
- they can label the training data;
- the two can be compared on the same test set.

## What Changes

- **Routing taxonomy.** Add one versioned file, `tasks/routing/taxonomy.yaml`, as the single source of the routing vocabulary:
  - the intents, with descriptions and examples;
  - the labels, each with the intents it may go with (`spam` may go with any intent);
  - the difficulty levels `simple`, `moderate` and `complex`, each with a 0–1 score anchor.
  Its values match the eval_platform task catalog ids, so the platform's signal maps are one-to-one.
- **Routing dataset.** Add a preparation command that builds labelled data for three heads (`intent`, `label`, `difficulty`). It draws from:
  - the existing AG News and SMS spam data, mapped through the taxonomy;
  - a teacher chat model that writes and labels prompts for the uncovered intent/label/difficulty cells;
  - a hand-checked gold test split.
  Rows are validated against the taxonomy.
- **Three new classifier tasks.** Add `tasks/intent.yaml`, `tasks/label.yaml` and `tasks/difficulty.yaml`, trained with the existing training pipeline. `POST /classify` then returns `intent`, `label` and `difficulty` heads next to `spam` and `ag_news`. `/classify` needs no API change; it already returns every loaded task.
- **`POST /route`.** Add one consolidated, coherent answer per request: `{intent, label, difficulty, guards, source}`.
  - Each field has a value and a confidence. Difficulty also has a 0–1 score.
  - The label is constrained to the chosen intent's allowed labels.
  - It is produced by the selected **backend**:
    - `classifier`: the trained heads;
    - `llm`: any OpenAI-compatible chat model, such as Ollama `qwen3:8b` or `gemma3`, or OpenAI `o3-mini`, called with a JSON schema generated from the taxonomy and validated against it.
  - Both backends return an identical shape.
- **`GET /taxonomy`.** Serves the taxonomy and its version, so callers can check vocabulary alignment.
- **Routing evaluation command.** Runs one or more backends over the gold test set and reports:
  - per-field accuracy and macro-F1;
  - adjacent-level difficulty accuracy;
  - agreement between backends;
  - latency.
  This is the evidence for retiring the platform's routing call.

Non-goals:
- Changing the training algorithm or the `/classify` contract.
- Removing the existing `spam` and `ag_news` tasks.
- Multi-intent requests; each request gets one intent.
- Any change inside eval_platform. The catalog signal maps, and making a missing domain not trigger a routing call, are a follow-up change there.

## Capabilities

### New Capabilities
- `routing-taxonomy`: the versioned routing vocabulary (intents, labels and their allowed intents, difficulty levels with score anchors), and the routing dataset built and validated from it.
- `request-routing`: the `POST /route` and `GET /taxonomy` contract. It covers coherent intent, label and difficulty from the classifier heads, and the same contract from an OpenAI-compatible chat-model backend.
- `routing-evaluation`: comparing routing backends on the gold test set (per-field metrics, agreement, latency).

### Modified Capabilities
<!-- None. The new heads are ordinary tasks under the existing training and serving requirements; /classify is unchanged. -->

## Impact

- **Code**:
  - new modules `classifier_model/taxonomy.py`, `classifier_model/routing.py` (coherence and the classifier backend), `classifier_model/llm_backend.py` and `classifier_model/route_eval.py`;
  - `classifier_model/server.py` gains `/route` and `/taxonomy`;
  - new `examples/prepare_routing.py`;
  - new task configs under `tasks/`, plus `tasks/routing/taxonomy.yaml`;
  - tests for each module;
  - a README section.
- **Data**:
  - `datasets/routing/` holds a combined labelled CSV and the per-head train/val/test splits;
  - the gold test split is hand-checked and kept in git;
  - teacher-generated rows record their source model.
- **Dependencies**: none new. The chat-model backend uses `httpx` (already pinned) against OpenAI-compatible `/v1/chat/completions`. API keys come from environment variables and are never logged.
- **Resources**: three more heads cost about 28 MB and one transformer block each per request, using the shared-trunk serving from `task-agnostic-classify`.
- **Sequencing**: `task-agnostic-classify` is complete but not archived. The main `classifier-serving` spec still describes `POST /classify/{task}`. Archive it before this change.
- **eval_platform follow-up**, out of scope here:
  - map the `intent`, `label` and `difficulty` heads in catalog signals;
  - keep the routing model only as a low-confidence fallback;
  - optionally point a chat-model classifier at the same taxonomy.
