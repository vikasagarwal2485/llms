# routing-evaluation Specification

## Purpose

Measures the routing backends (the trained classifier heads and chat models) on the same hand-checked gold test set. It produces the evidence needed to decide when a caller can stop asking a routing model and rely on the classifier.

## Requirements

### Requirement: Backend comparison run
The system SHALL provide a command that routes every row of the gold test set with each selected backend and writes a report in JSON and Markdown. Each backend is either the classifier or a chat model named by its endpoint and model. A request that fails SHALL count as wrong for every field it would have produced, and SHALL also be reported separately by error type.

#### Scenario: Compare three backends
- **WHEN** the command runs with the classifier, `qwen3:8b` and `o3-mini` on the gold set
- **THEN** the report contains one section per backend and a cross-backend section, and the command exits 0

#### Scenario: Failed requests
- **WHEN** a chat-model backend times out on 3 of 300 rows
- **THEN** those rows count as wrong, and the report lists 3 timeouts for that backend

### Requirement: Per-field metrics
For each backend, the report SHALL include:
- for intent and label: accuracy, macro-F1, per-class precision, recall and F1, and a confusion matrix;
- for difficulty: exact-level accuracy, within-one-level accuracy, a confusion matrix, and the mean absolute difference between the returned score and the gold level's anchor;
- the share of answers whose label was adjusted for coherence;
- p50 and p95 latency.

#### Scenario: Difficulty within one level
- **WHEN** a gold row is `complex` and the backend answers `moderate`
- **THEN** the row counts as wrong for exact-level accuracy and right for within-one-level accuracy

### Requirement: Confidence calibration
For each backend and field, the report SHALL show the coverage and accuracy at the confidence thresholds 0.5, 0.6, 0.7, 0.8 and 0.9:
- coverage is the share of rows with confidence at or above the threshold;
- accuracy is measured on those rows only.

This lets a caller choose a minimum confidence below which it falls back to another backend.

#### Scenario: Threshold table
- **WHEN** the report is written
- **THEN** every backend has a coverage and accuracy table per field for the five thresholds

### Requirement: Cross-backend agreement
When more than one backend is run, the report SHALL show, for each pair of backends and each field, the share of gold rows on which they agree. It SHALL also list up to 20 example disagreements per pair, with the text, both answers and the gold answer.

#### Scenario: Agreement with the chat model
- **WHEN** the classifier and `qwen3:8b` agree on the intent of 270 of 300 rows
- **THEN** the cross-backend section reports 0.90 intent agreement for that pair

### Requirement: Acceptance gates
The command SHALL accept minimum targets per field. The defaults are:
- intent macro-F1 0.85;
- label macro-F1 0.80;
- difficulty exact-level accuracy 0.70;
- difficulty within-one-level accuracy 0.95.

The report SHALL mark each target as met or missed for each backend. When a gated backend misses any target, the command SHALL exit non-zero.

#### Scenario: Classifier below target
- **WHEN** the classifier's intent macro-F1 is 0.81 and it is the gated backend
- **THEN** the report marks the intent target as missed, and the command exits non-zero

#### Scenario: Targets met
- **WHEN** every gated backend meets every target
- **THEN** the command exits 0, and the report marks every target as met
