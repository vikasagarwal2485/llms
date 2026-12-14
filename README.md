# llms

Language models built on GPT-2, using the from-scratch `GPTModel` from *Build a Large Language Model From Scratch* and OpenAI's GPT-2 open weights.

The main component is **`classifier_model`**, which fine-tunes GPT-2 into a text classifier for any labeled dataset and serves every trained classifier through one local HTTP API. The GPT core it builds on (`common.py`, `gpt_download.py`) is shared, so the repo can grow a GPT text-generation model next to it (see [Extending](#extending-text-generation)).

## Repository layout

```
common.py              GPT core: GPTModel, generate_text_simple, load_weights_into_gpt  (shared)
gpt_download.py        downloads and loads OpenAI GPT-2 weights into gpt2/<size>/        (shared)
classifier_model/      text classification package
  config.py data.py model.py train.py metrics.py bundle.py predict.py multitask.py server.py
  taxonomy.py routing.py llm_backend.py routing_data.py route_eval.py   routing (POST /route)
  common_classifier.py               training loop and last-token pooling helpers
  pre_trained_classifier_gpt_weights_model.py   minimal example: classify with the spam model
tasks/                 one YAML config per classification task (spam, ag_news, intent, label, difficulty)
  routing/taxonomy.yaml  the routing vocabulary
datasets/              datasets kept in git
  spam/                SMS spam splits and raw TSV, the-verdict.txt (sample text for generation)
  ag_news/             4-class news topics sample (regenerate with examples/prepare_ag_news.py)
  routing/             routing dataset: gold.csv (hand-checked) and per-head splits (examples/prepare_routing.py)
examples/              dataset preparation scripts (prepare_ag_news.py, prepare_routing.py)
tests/                 pytest suite
openspec/              specs and change history (OpenSpec)

Generated and git-ignored: gpt2/ (base weights), artifacts/ (trained models)
```

## Setup

```bash
python3.11 -m venv .myenv
.myenv/bin/pip install -r requirements.txt
```

Commands below run from the repo root with `.myenv/bin/python`. The GPT-2 124M weights (about 500 MB) download into `gpt2/124M/` the first time a task trains.

## Text classification (`classifier_model`)

### 1. Prepare a dataset

You need three CSV files (train, validation, test), each with a text column and a label column. Labels can be strings (`billing`, `Sci/Tech`) or integers (`0`, `1`). The classes are the distinct labels in the training file, and there must be at least two. Rows with empty text are skipped. Any label in the validation or test file must also appear in the training file.

### 2. Write a task config

Create `tasks/<task>.yaml`. Paths are relative to the directory you run commands from.

```yaml
task: support            # bundle name; the key for this task in /classify results
description: Routes customer support tickets to billing, technical or sales.  # optional; shown in GET /tasks
train: datasets/support/train.csv
val: datasets/support/val.csv
test: datasets/support/test.csv
text_column: text
label_column: label
model_size: 124M         # 124M, 355M, 774M or 1558M
# Optional (defaults shown):
# epochs: 5
# learning_rate: 5.0e-5
# weight_decay: 0.1
# batch_size: 8
# seed: 123
# balance: false         # downsample each training class to the smallest one
# trainable: {last_blocks: 1}   # or: head, all
# max_length: null       # null = longest training text, capped at 1024 tokens
# label_names: {0: ham, 1: spam} # display names for label values
# eval_freq: 50          # steps between loss reports
# eval_iter: 5           # batches used per loss/accuracy report
```

Examples are in [`tasks/spam.yaml`](tasks/spam.yaml) and [`tasks/ag_news.yaml`](tasks/ag_news.yaml). The AG News sample is already in `datasets/ag_news/`. To rebuild it or change its size, run `python examples/prepare_ag_news.py`.

### 3. Train

```bash
.myenv/bin/python -m classifier_model.train tasks/spam.yaml        # --device cpu|mps|cuda, --artifacts DIR
```

This writes a self-contained bundle to `artifacts/<task>/`:

| File | Contents |
|---|---|
| `model.pth` | the fine-tuned weights |
| `bundle.json` | labels, description, model settings, max length |
| `config.yaml` | the resolved config |
| `metrics.json` | accuracy, per-class precision/recall/F1 and a confusion matrix for each split, plus loss history |

Retraining replaces the bundle only once the new one is fully written.

| Task | Classes | Test accuracy |
|---|---|---|
| spam | ham, spam | 97.0% |
| ag_news (4,000 training rows) | Business, Sci/Tech, Sports, World | 89.3% |

### 4. Predict

```bash
.myenv/bin/python -m classifier_model.predict --bundle artifacts/spam "Win a free prize now" "See you at lunch"
```

```python
from classifier_model.predict import Classifier
clf = Classifier.load("artifacts/spam")
clf.predict(["Win a free prize now"])  # [{"label": "spam", "probabilities": {"ham": ..., "spam": ...}}]
```

### 5. Serve

```bash
.myenv/bin/python -m classifier_model.server            # --artifacts artifacts --host 127.0.0.1 --port 8000
```

The server loads every bundle under `artifacts/` and listens on localhost only by default. Interactive docs are at `http://127.0.0.1:8000/docs`.

Callers don't pick a task. `POST /classify` runs **every** loaded task on the text and returns each task's answer, keyed by task name. An agent can call `GET /tasks` to learn what each task means.

```bash
curl localhost:8000/health
curl localhost:8000/tasks      # [{"task", "description", "labels", "version"}, ...]; version = sha256 of the bundle

curl -X POST localhost:8000/classify -H 'content-type: application/json' \
  -d '{"text": "URGENT! You won a £2000 bonus, call now"}'
# {"results": {"spam":    {"label": "spam",     "confidence": 0.999, "probabilities": {"ham": 0.001, "spam": 0.999}},
#              "ag_news": {"label": "Business", "confidence": 0.31,  "probabilities": {"Business": 0.31, ...}}}}

curl -X POST localhost:8000/classify -H 'content-type: application/json' \
  -d '{"texts": ["Lakers win in overtime", "Are we still on for lunch?"], "min_confidence": 0.9}'
# {"results": [{"ag_news": {"label": "Sports", ...}}, {"spam": {"label": "ham", ...}}]}
```

- **Body:** exactly one of `text` or `texts` (at most 64). With `texts`, `results` is a list in input order.
- **`confidence`:** the top class probability.
- **`min_confidence`** (optional, 0 to 1): leaves out task results below the threshold. This is useful because every task answers every text, even off-topic ones.
- **Errors:** an invalid body returns 422, and a server with no trained bundles returns 503.
- **Removed endpoint:** `POST /classify/{task}` no longer exists (it returns 404). Use `POST /classify` and read `results[<task>]`.

Tasks whose frozen layers are identical (the default `trainable: {last_blocks: 1}`) share one pass through those layers, and each task then runs only its own last block and head. Results are identical to running each bundle on its own. Bundles that can't share run as full models.

### Tests

```bash
.myenv/bin/python -m pytest
```

## Routing (`/route`)

A router (for example an agent platform deciding which agent and model answer a request) needs three facts about each request: what is asked (**intent**), what it is about (**label**) and how hard it is (**difficulty**). This repo answers them with three classifier heads, and gives the same answer from a chat model when no classifier is trained.

### The taxonomy

[`tasks/routing/taxonomy.yaml`](tasks/routing/taxonomy.yaml) is the single, versioned vocabulary:

| Intent | Labels it may carry |
|---|---|
| `chat` | `none`, `spam` |
| `qa` | `world`, `sports`, `business`, `sci-tech`, `none`, `spam` |
| `support` | `product`, `none`, `spam` |
| `reasoning` | `arithmetic`, `algebra`, `geometry`, `probability`, `logic`, `code`, `planning`, `none`, `spam` |
| `generation` | `summarise`, `draft`, `rewrite`, `translate`, `none`, `spam` |
| `classification` | `none`, `spam` |

Difficulty levels are `simple` [0, 0.35), `moderate` [0.35, 0.75) and `complex` [0.75, 1], with score anchors 0.15, 0.55 and 0.85. The ids match the eval_platform task catalog. When you change the file, bump `version`, rebuild the dataset and retrain the heads. A new version re-checks every cached teacher request, because the checker answers in the taxonomy's vocabulary.

Version 2 split `support` (the user's account, billing, orders or the product) from `qa` (general knowledge), so the platform can send help-center requests to a documents-backed agent and factual questions elsewhere.

### 1. Build the dataset

```bash
.myenv/bin/python examples/prepare_routing.py --teacher "http://localhost:11434#qwen3:8b#effort=none" --gold-candidates 80
```

The build does the following:

- **Imports** AG News topics, SMS spam (`spam`) and a sample of SMS ham (`none`, `--ham-rows 300`), for the label head only. Each value is capped at `--max-per-value 400` training rows.
- **Generates** requests with a teacher chat model for every allowed (intent, label, level) cell (`--per-cell 40`).
- **Cross-checks** each request: the same model, or `--checker`, classifies it without seeing the cell. A row is kept when the intents agree, and it takes the checker's label and level, because generators often drift from the cell they were asked for. `--extra-batches LABEL=N` generates more batches for a label that stays short.
- **Imports platform rows** with `--platform-rows <csv>` (repeatable): training rows the eval platform's classifier improvement loop exported from live router traffic (`source` `platform:agreed`, `platform:reviewed` or `platform:audit`). They are validated and de-duplicated against gold like any row, and kept first when a value is capped, because real traffic is scarce. The platform's own gold set is never imported.
- **Adds the casual form** of every train and val request: lower case, no closing `?.!`, apostrophes sometimes dropped. The teacher writes tidy sentences, and without these forms the heads key on capitals and question marks: "what is the capital of spain" was classed as generation. A casual form that equals a gold row is left out. `--no-casual` turns this off.
- **Writes** `datasets/routing/{intent,label,difficulty}/{train,val,test}.csv` and a coverage report in `datasets/routing/report.md`.

Teacher calls are cached in `datasets/routing/.cache/`, so a re-run calls no model unless you pass `--regenerate`. `#effort=none` turns off qwen3's thinking, which takes a call from about 8 s to about 2 s.

The test split of every head is **`datasets/routing/gold.csv`**, which a person checks by hand (columns `text,intent,label,difficulty`). The build never writes it. `--gold-candidates N` writes `gold_candidates.csv` with teacher drafts for you to review and copy from. Rows copied into gold are dropped from training automatically. The build fails until `gold.csv` exists, and when any head value has fewer than `--min-train` (50) training rows.

### 2. Train the heads

```bash
for t in intent label difficulty; do .myenv/bin/python -m classifier_model.train tasks/$t.yaml; done
```

After a server restart, `POST /classify` also returns `intent`, `label` and `difficulty`.

### 3. Route

```bash
.myenv/bin/python -m classifier_model.server \
  --llm-base-url http://localhost:11434 --llm-model qwen3:8b --llm-reasoning-effort none   # the llm backend is optional

curl localhost:8000/taxonomy          # version, hash, intents with allowed_labels, labels, levels

curl -X POST localhost:8000/route -H 'content-type: application/json' -d '{"text": "Solve 2x + 3 = 11"}'
# {"result": {"intent": {"value": "reasoning", "confidence": 0.97},
#             "label": {"value": "algebra", "confidence": 0.91},
#             "difficulty": {"value": "moderate", "score": 0.52, "confidence": 0.74},
#             "adjusted": [], "taxonomy_version": 2,
#             "source": {"backend": "classifier", "model": "classifier_model", "latency_ms": 31.0, "prompt_hash": null}}}

curl -X POST localhost:8000/route -H 'content-type: application/json' \
  -d '{"texts": ["hi there", "Translate into French: good night"], "backend": "llm"}'
```

- **`backend`:** `classifier` (the default; change it with `--route-default-backend`) or `llm`. Both return the same shape.
- **Coherence:** the label is always one the intent allows. If the label head's top class isn't allowed, the most probable allowed label is used and `adjusted` lists `label`. The difficulty score always lies inside the returned level's range.
- **llm backend:** works with any OpenAI-compatible chat-completions endpoint, such as Ollama, or OpenAI with `--llm-base-url https://api.openai.com/v1 --llm-model o3-mini --llm-reasoning --llm-api-key-env OPENAI_API_KEY`.
  - Pass the **name** of the environment variable that holds the key; the key itself never appears in responses or logs.
  - Replies are checked against the taxonomy and retried once if invalid.
- **Errors:**
  - 422: invalid body.
  - 503: the classifier heads are missing or out of step with the taxonomy, or the llm backend is not configured.
  - 502: the model's answer is invalid twice, or the endpoint fails.
  - 504: the endpoint times out.

### 4. Evaluate

```bash
.myenv/bin/python -m classifier_model.route_eval --gold datasets/routing/gold.csv \
  --backend classifier --backend "llm:http://localhost:11434#qwen3:8b#effort=none" --gate classifier
```

The report is written to `reports/routing/<timestamp>.{md,json}`. It contains:

- per backend:
  - accuracy, macro-F1 and a confusion matrix per field;
  - difficulty exact and within-one-level accuracy, and score error;
  - the share of answers with an adjusted label;
  - p50 and p95 latency, and failures by type;
- coverage and accuracy at confidence 0.5–0.9, to choose a caller's `min_confidence`;
- agreement between backends, with example disagreements.

A gated backend must meet intent macro-F1 0.85, label macro-F1 0.80, difficulty exact 0.70 and within-one 0.95 (`--target-*` changes them), or the command exits 1.

## How it works

The classifier is the book's `GPTModel` loaded with OpenAI GPT-2 weights. Its 50,257-way vocabulary head is replaced by a `Linear(emb_dim -> N)` layer. By default only the last transformer block, the final layer norm and the new head are trained. Class scores come from the last *real* token of each text. Because GPT-2 only looks backward, the padding after that token has no effect, so predictions don't depend on padding length.

## Extending: text generation

The classifier swaps GPT-2's 50,257-way vocabulary head for an N-class head. A text-generation model keeps that head and reuses the same shared core:

- `common.GPTModel`, `load_weights_into_gpt` and `gpt_download.download_and_load_gpt2` give a pre-trained GPT-2 ready to generate.
- `common.generate_text_simple`, `text_to_token_ids` and `token_ids_to_text` cover greedy decoding.
- `common.GPTDatasetV1` / `create_dataloader_v1` build next-token training data, e.g. from `datasets/spam/the-verdict.txt`.

To add one, create a sibling package (for example `generation_model/`) with its own train, generate and serve modules, following the `classifier_model` layout. Keep model-agnostic code in `common.py`.
