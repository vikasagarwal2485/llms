# request-routing Specification

## Purpose

Gives a caller, such as an agent platform's router, one coherent routing answer per request: intent, label and difficulty, each with a confidence. The answer has the same shape whether the trained classifier heads produce it or an OpenAI-compatible chat model does.

## Requirements

### Requirement: Taxonomy discovery
The HTTP service SHALL provide `GET /taxonomy`. It SHALL return:
- the loaded taxonomy's version;
- a content hash of the taxonomy;
- the intents, with descriptions, examples and allowed labels;
- the labels, with descriptions;
- the difficulty levels, with ranges and anchors.

#### Scenario: Read the taxonomy
- **WHEN** a client sends `GET /taxonomy`
- **THEN** the response status is 200 and contains the version, the hash, the six intents with their allowed labels, and the three levels

### Requirement: Routing answer
The HTTP service SHALL provide `POST /route`. It SHALL accept a JSON body with either a `text` string or a `texts` list of at most 64 strings, and an optional `backend` of `classifier` or `llm`. When `backend` is omitted, the service's configured default backend SHALL be used.

For each input, the response SHALL contain:
- `intent`: `value`, an intent id, and `confidence`, 0–1;
- `label`: `value`, a label id allowed for that intent, and `confidence`;
- `difficulty`: `value`, a level id, `score`, 0–1 and inside that level's range, and `confidence`;
- `adjusted`: the list of fields changed to keep the answer coherent;
- `taxonomy_version`;
- `source`: the backend, the model identifier and the latency in milliseconds.

With `text`, `result` SHALL be that object. With `texts`, `results` SHALL be a list of them in input order.

#### Scenario: Classifier answer
- **WHEN** a client posts `{"text": "Solve 2x + 3 = 11", "backend": "classifier"}`
- **THEN** the response status is 200 and `result` has an intent, a label allowed for that intent, a difficulty level with a score inside the level's range, each with a confidence, and `source.backend` equal to `classifier`

#### Scenario: Batch answer
- **WHEN** a client posts `{"texts": ["hi there", "Translate this into French: good night"]}`
- **THEN** `results` has two answers in input order

#### Scenario: Invalid body
- **WHEN** the body has neither or both of `text` and `texts`, an empty or whitespace-only text, more than 64 texts, or a `backend` other than `classifier` or `llm`
- **THEN** the response status is 422 with a message describing the problem

### Requirement: One contract for every backend
Answers from the `classifier` backend and from the `llm` backend SHALL validate against the same response schema. They SHALL use only taxonomy values, and SHALL differ only in values and in `source`.

#### Scenario: Same shape
- **WHEN** the same text is routed once with `backend: classifier` and once with `backend: llm`
- **THEN** both answers validate against the routing response schema and contain the same set of fields

### Requirement: Classifier backend
The classifier backend SHALL answer from the loaded `intent`, `label` and `difficulty` heads:
- the intent is the intent head's top class, with its probability as the confidence;
- the difficulty level is the difficulty head's top class, with its probability as the confidence;
- the difficulty score is the probability-weighted mean of the level anchors, clamped into the chosen level's range.

At startup, each head's label set SHALL be checked against the taxonomy. A head whose labels are not taxonomy values of that dimension SHALL make the classifier backend unavailable, and an error naming the head and values SHALL be logged.

#### Scenario: Score follows the level
- **WHEN** the difficulty head gives `simple` 0.5, `moderate` 0.3 and `complex` 0.2
- **THEN** the difficulty value is `simple`, its confidence is 0.5, and its score lies in `[0, 0.35)`

#### Scenario: Heads missing
- **WHEN** the `label` head is not loaded and a client routes with the classifier backend
- **THEN** the response status is 503 with a message naming the missing head

#### Scenario: Head out of step with the taxonomy
- **WHEN** the intent head was trained with a class `math` that the taxonomy does not declare
- **THEN** the classifier backend is unavailable, the startup log names head `intent` and value `math`, and classifier routing returns 503

### Requirement: Coherent label
The label SHALL be allowed for the chosen intent. When the label head's top class is not allowed, the answer SHALL use the allowed label with the highest probability, report that probability as the label confidence, and list `label` in `adjusted`.

#### Scenario: Label adjusted
- **WHEN** the intent is `chat` and the label head's top class is `sports` (0.6), with `none` at 0.3 and `spam` at 0.05
- **THEN** the label is `none` with confidence 0.3, and `adjusted` contains `label`

#### Scenario: Spam kept with any intent
- **WHEN** the intent is `reasoning` and the label head's top class is `spam`
- **THEN** the label is `spam`, and `adjusted` is empty

### Requirement: Chat-model backend
The `llm` backend SHALL route a request with one configured OpenAI-compatible chat-completions endpoint, such as Ollama serving `qwen3:8b` or `gemma3`, or OpenAI serving `o3-mini`. It SHALL:
- give the model instructions and a structured-output schema generated only from the taxonomy;
- require from the model an intent, a label, a difficulty score in 0–1, and a confidence for each;
- accept only taxonomy values, and only a label allowed for the intent;
- take the difficulty level from the score using the taxonomy's ranges.

When the reply is missing, malformed or off-taxonomy, the backend SHALL retry once with the validation error. If it still fails, the request SHALL fail with status 502, naming the problem. If the endpoint does not answer within the configured timeout, the request SHALL fail with status 504.

#### Scenario: Chat model answer
- **WHEN** the llm backend is configured for `qwen3:8b` and a client routes "Draft release notes for v2"
- **THEN** the answer has intent `generation`, a label allowed for `generation`, a difficulty level derived from the returned score, and `source.model` equal to `qwen3:8b`

#### Scenario: Off-taxonomy reply repaired
- **WHEN** the model first returns intent `math` and, after the retry, returns `reasoning`
- **THEN** the request succeeds with intent `reasoning`

#### Scenario: Off-taxonomy reply not repaired
- **WHEN** the model returns an off-taxonomy or incoherent value twice
- **THEN** the response status is 502, and the message names the field and value

#### Scenario: Reasoning model
- **WHEN** the backend is configured for a reasoning model that rejects sampling parameters, such as `o3-mini`
- **THEN** the request is sent without those parameters and the answer is returned in the same shape

#### Scenario: Backend not configured
- **WHEN** no chat-model endpoint is configured and a client routes with `backend: llm`
- **THEN** the response status is 503 with a message stating that the llm backend is not configured

### Requirement: Credentials stay private
A chat-model endpoint's API key SHALL be read from an environment variable named in the configuration. The key SHALL NOT appear in any response, log line or report.

#### Scenario: Key never echoed
- **WHEN** the llm backend fails with a 401 from the endpoint
- **THEN** the error returned to the client and the log line describe the authentication failure without containing the key
