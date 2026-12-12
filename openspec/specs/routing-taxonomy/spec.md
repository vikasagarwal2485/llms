# routing-taxonomy Specification

## Purpose

Defines the routing vocabulary (intents, the labels each intent may carry, and difficulty levels) in one versioned file. It also defines how the labelled routing dataset used to train the intent, label and difficulty classifiers is built and validated against that vocabulary.

## Requirements

### Requirement: Versioned routing taxonomy
The system SHALL read the routing vocabulary from one taxonomy file. The file SHALL declare:
- a positive integer `version`;
- intents, each with an id, a description, example requests and the label ids it may carry;
- labels, each with an id and a description, where a label MAY be marked as allowed with every intent;
- ordered difficulty levels, each with an id, a `[from, to)` score range and a score anchor inside that range.

The last level's range SHALL be closed at 1. Ids SHALL be lowercase letters, digits, `-` or `_`.

#### Scenario: Valid taxonomy loads
- **WHEN** the taxonomy declares intents `chat`, `qa`, `reasoning`, `generation` and `classification`, labels including `sports`, `arithmetic`, `none` and `spam`, and levels `simple`, `moderate` and `complex`
- **THEN** it loads, and exposes its version, the allowed labels per intent and the levels in score order

#### Scenario: Label allowed with every intent
- **WHEN** label `spam` is marked as allowed with every intent
- **THEN** `spam` is an allowed label for each of the six intents without being listed under each intent

#### Scenario: Unknown label reference
- **WHEN** an intent lists a label id that the taxonomy does not declare
- **THEN** loading fails with an error naming the intent and the label

#### Scenario: Levels do not cover the score range
- **WHEN** the difficulty levels leave a gap, overlap, do not start at 0 or do not end at 1, or a level's anchor lies outside its own range
- **THEN** loading fails with an error naming the offending level

#### Scenario: Duplicate or malformed id
- **WHEN** two intents, two labels or two levels share an id, or an id contains an uppercase letter or a space
- **THEN** loading fails with an error naming the id

### Requirement: Initial routing vocabulary
The taxonomy shipped with this change SHALL use these values, which match the eval_platform task catalog ids:
- intents `chat`, `qa`, `support`, `reasoning`, `generation` and `classification` (version 2: `support` - the
  user's account, billing, orders or the product - split from `qa`, which is general knowledge);
- `qa` labels `world`, `sports`, `business` and `sci-tech`;
- `support` label `product`;
- `reasoning` labels `arithmetic`, `algebra`, `geometry`, `probability`, `logic`, `code` and `planning`;
- `generation` labels `summarise`, `draft`, `rewrite` and `translate`;
- `none`, allowed with every intent, for a request with no subject from that intent's labels;
- `spam`, allowed with every intent;
- difficulty levels `simple` `[0, 0.35)`, `moderate` `[0.35, 0.75)` and `complex` `[0.75, 1]`.

#### Scenario: Shipped vocabulary
- **WHEN** the shipped taxonomy is loaded
- **THEN** it has exactly the six intents, the listed labels with the listed intent constraints, and the three levels with the listed ranges

#### Scenario: Chat has no subject labels
- **WHEN** the allowed labels for intent `chat` are requested
- **THEN** they are exactly `none` and `spam`

### Requirement: Routing dataset validation
The routing dataset SHALL be one combined CSV with the columns `text`, `intent`, `label`, `difficulty`, `source` and `split`. `intent` and `difficulty` MAY be empty only on rows that are not used for those heads. Every non-empty value SHALL exist in the taxonomy, and a row's label SHALL be allowed for its intent when both are present. Invalid rows SHALL be excluded, and the build SHALL report how many rows were excluded, with the reason for each.

#### Scenario: Off-taxonomy value
- **WHEN** a row has intent `math`, which the taxonomy does not declare
- **THEN** the row is excluded and counted under reason `unknown_intent`

#### Scenario: Label not allowed for intent
- **WHEN** a row has intent `chat` and label `arithmetic`
- **THEN** the row is excluded and counted under reason `label_not_allowed_for_intent`

#### Scenario: Partial row
- **WHEN** an imported SMS spam row has label `spam` and empty intent and difficulty
- **THEN** the row is kept and used only for the label head

### Requirement: Per-head splits
The build SHALL write train, validation and test CSVs for each of the `intent`, `label` and `difficulty` heads. Each head's files SHALL contain exactly the valid rows that have a value for that head, with one text column and one label column. Splits SHALL be stratified by the head's value and SHALL be reproducible for a given seed. The resulting files SHALL be usable as-is by the existing task configuration and training command.

Unless turned off, the train and validation files SHALL also contain the casual form of each request: lower case, without closing `?`, `.` or `!`, with straight and sometimes dropped apostrophes. A casual form SHALL be added to the same split as its request, SHALL NOT be added when it equals the request, and SHALL be left out when its normalised text equals a gold row's (reason `casual_duplicates_gold`). The coverage report SHALL count distinct requests, not casual forms.

#### Scenario: Casual form added
- **WHEN** the request "How do I add a teammate?" is in the intent head's training split
- **THEN** the training file also contains "how do i add a teammate" with the same value, and the validation file contains neither

#### Scenario: Casual form would leak gold
- **WHEN** a pool request's casual form "how do i reset my password" equals a gold row
- **THEN** the casual form is left out and counted under reason `casual_duplicates_gold`, and the request itself is kept

#### Scenario: Reproducible splits
- **WHEN** the build runs twice on the same combined CSV with the same seed
- **THEN** every per-head file is byte-identical across the two runs

#### Scenario: Trainable output
- **WHEN** the build completes and `tasks/intent.yaml` points at the intent head's files
- **THEN** the existing training command trains the intent task, and the task's labels are exactly the taxonomy's intents that occur in its training split

### Requirement: Gold test split
A hand-checked gold file SHALL supply every head's test split. Its rows SHALL NOT appear in any train or validation split. Rows whose normalised text (lower-cased, whitespace-collapsed) equals a gold row SHALL be dropped from the other splits.

#### Scenario: Leak prevented
- **WHEN** a teacher-generated row's normalised text equals a gold row's
- **THEN** the generated row is dropped and counted under reason `duplicates_gold`

#### Scenario: Gold is the test split
- **WHEN** the per-head splits are written
- **THEN** each head's test file contains only gold rows that have a value for that head

### Requirement: Imported sources
The build SHALL import the repository's existing labelled data, mapped through the taxonomy:
- AG News topics become labels `world`, `sports`, `business` and `sci-tech`, used for the label head only;
- SMS spam rows become label `spam`, used for the label head only;
- a seeded sample of SMS ham rows (default 300) becomes label `none`, used for the label head only, so the label head sees short casual text that is not spam.

Each imported row SHALL record its origin in `source`.

#### Scenario: AG News mapping
- **WHEN** an AG News row labelled `Sci/Tech` is imported
- **THEN** the combined CSV has a row with label `sci-tech`, empty intent and difficulty, and source `ag_news`

### Requirement: Teacher-generated rows
The build SHALL be able to generate rows with a chat model (the teacher) for each allowed (intent, label, difficulty) cell:
- the teacher writes requests for the cell;
- the same teacher, in a separate call that does not see the cell, classifies each request through the routing contract;
- only requests whose independent classification matches the cell's intent are kept;
- a kept row takes its label and difficulty from the independent classification, not from the cell;
- requests classified as `spam` are dropped (reason `teacher_spam`), because spam rows come from the SMS import.

Kept rows SHALL record `teacher:<model>` in `source`. Generated rows SHALL never be written to the gold file.

#### Scenario: Agreeing request kept
- **WHEN** the teacher writes "What is 17 * 23?" for cell (`reasoning`, `arithmetic`, `simple`) and classifies it as `reasoning`/`arithmetic`/`simple`
- **THEN** the row is kept with source `teacher:<model>`

#### Scenario: Off-cell request relabelled
- **WHEN** the teacher writes "Solve x^2 = 9 and justify each step" for cell (`reasoning`, `arithmetic`, `simple`) and classifies it as `reasoning`/`algebra`/`moderate`
- **THEN** the row is kept with label `algebra` and difficulty `moderate`

#### Scenario: Disagreeing request dropped
- **WHEN** a request written for intent `reasoning` is classified independently as `qa`
- **THEN** the row is dropped and counted under reason `teacher_disagrees`

### Requirement: Coverage report
The build SHALL report, per head and split, the number of rows for each taxonomy value. It SHALL fail when any taxonomy value of a head has fewer training rows than a configurable minimum (default 50), naming the head and value.

#### Scenario: Under-covered value
- **WHEN** the intent head has 12 training rows for `classification` and the minimum is 50
- **THEN** the build fails with an error naming head `intent` and value `classification`
