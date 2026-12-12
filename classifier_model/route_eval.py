"""Compare routing backends on the hand-checked gold set (routing-evaluation spec; design D10).

Usage:
  python -m classifier_model.route_eval --gold datasets/routing/gold.csv --artifacts artifacts \
      --backend classifier --backend "llm:http://localhost:11434#qwen3:8b#effort=none" --gate classifier

Each backend routes every gold row; the report (JSON and Markdown under reports/routing/) has per-field metrics,
confidence threshold tables, cross-backend agreement, failures by type and latency, and marks each acceptance target
met or missed. The command exits non-zero when a gated backend misses a target.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from classifier_model.metrics import classification_metrics
from classifier_model.routing import RoutingError
from classifier_model.taxonomy import DEFAULT_PATH, load_taxonomy

FIELDS = ("intent", "label", "difficulty")
FAILED = "(failed)"
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)
DEFAULT_TARGETS = {"intent_macro_f1": 0.85, "label_macro_f1": 0.80, "difficulty_exact": 0.70,
                   "difficulty_within_one": 0.95}
MAX_EXAMPLES = 20
_FAILURE_TYPES = {504: "timeout", 502: "invalid_answer", 503: "unavailable"}


def read_gold(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return [{"text": r["text"], "intent": r["intent"], "label": r["label"], "difficulty": r["difficulty"]}
            for r in df.to_dict("records")]


# ------------------------------------------------------------------ running the backends
def run_backend(backend, gold):
    """Per gold row: {"answer": RoutingAnswer | None, "error": type | None, "latency_ms": float}."""
    out = []
    for g in gold:
        start = time.perf_counter()
        try:
            answer = backend.route([g["text"]])[0]
            out.append({"answer": answer, "error": None, "latency_ms": (time.perf_counter() - start) * 1000})
        except RoutingError as e:
            out.append({"answer": None, "error": _FAILURE_TYPES.get(e.status, "error"),
                        "latency_ms": (time.perf_counter() - start) * 1000})
    return out


def _predicted(result, field):
    a = result["answer"]
    return getattr(a, field).value if a is not None else FAILED


def _confidence(result, field):
    a = result["answer"]
    return getattr(a, field).confidence if a is not None else None


# ------------------------------------------------------------------ metrics
def field_metrics(tax, gold, results, field):
    rows = [(g[field], _predicted(r, field)) for g, r in zip(gold, results) if g[field]]
    names = list(tax.values(field)) + [FAILED]
    index = {n: i for i, n in enumerate(names)}
    y_true = [index[t] for t, _ in rows]
    y_pred = [index.get(p, index[FAILED]) for _, p in rows]
    m = classification_metrics(y_true, y_pred, names) if rows else {"accuracy": 0.0, "per_class": []}
    present = [c for c in m["per_class"] if c["support"] > 0 and c["label"] != FAILED]
    m["macro_f1"] = float(np.mean([c["f1"] for c in present])) if present else 0.0
    m["per_class"] = [c for c in m["per_class"] if c["label"] != FAILED]
    m["n"] = len(rows)
    return m


def difficulty_extras(tax, gold, results):
    order = tax.level_ids()
    exact = within = 0
    errors = []
    n = 0
    for g, r in zip(gold, results):
        if not g["difficulty"]:
            continue
        n += 1
        a = r["answer"]
        if a is None:
            continue
        distance = abs(order.index(a.difficulty.value) - order.index(g["difficulty"]))
        exact += distance == 0
        within += distance <= 1
        errors.append(abs(a.difficulty.score - tax.level(g["difficulty"]).anchor))
    return {"exact": exact / n if n else 0.0, "within_one": within / n if n else 0.0,
            "mean_abs_score_error": float(np.mean(errors)) if errors else None}


def threshold_table(gold, results, field):
    rows = [(g[field], _predicted(r, field), _confidence(r, field)) for g, r in zip(gold, results) if g[field]]
    table = []
    for t in THRESHOLDS:
        kept = [(truth, pred) for truth, pred, c in rows if c is not None and c >= t]
        table.append({"threshold": t, "coverage": len(kept) / len(rows) if rows else 0.0,
                      "accuracy": sum(a == b for a, b in kept) / len(kept) if kept else None})
    return table


def backend_report(tax, gold, results):
    latencies = [r["latency_ms"] for r in results if r["answer"] is not None]
    failures = {}
    for r in results:
        if r["error"]:
            failures[r["error"]] = failures.get(r["error"], 0) + 1
    answered = [r for r in results if r["answer"] is not None]
    return {
        "fields": {f: field_metrics(tax, gold, results, f) for f in FIELDS},
        "difficulty": difficulty_extras(tax, gold, results),
        "adjusted_share": (sum(bool(r["answer"].adjusted) for r in answered) / len(answered)) if answered else 0.0,
        "latency_ms": {"p50": float(np.percentile(latencies, 50)) if latencies else None,
                       "p95": float(np.percentile(latencies, 95)) if latencies else None},
        "thresholds": {f: threshold_table(gold, results, f) for f in FIELDS},
        "failures": failures,
    }


def agreement(gold, all_results):
    out = []
    for a, b in combinations(sorted(all_results), 2):
        ra, rb = all_results[a], all_results[b]
        pair = {"backends": [a, b], "fields": {}, "examples": []}
        for f in FIELDS:
            rows = [(_predicted(x, f), _predicted(y, f)) for g, x, y in zip(gold, ra, rb) if g[f]]
            pair["fields"][f] = sum(p == q for p, q in rows) / len(rows) if rows else None
        for g, x, y in zip(gold, ra, rb):
            if len(pair["examples"]) >= MAX_EXAMPLES:
                break
            px = {f: _predicted(x, f) for f in FIELDS}
            py = {f: _predicted(y, f) for f in FIELDS}
            if px != py:
                pair["examples"].append({"text": g["text"], a: px, b: py,
                                         "gold": {f: g[f] for f in FIELDS}})
        out.append(pair)
    return out


def gate_results(report, targets):
    values = {"intent_macro_f1": report["fields"]["intent"]["macro_f1"],
              "label_macro_f1": report["fields"]["label"]["macro_f1"],
              "difficulty_exact": report["difficulty"]["exact"],
              "difficulty_within_one": report["difficulty"]["within_one"]}
    return {name: {"target": target, "value": values[name], "met": values[name] >= target}
            for name, target in targets.items()}


def evaluate(tax, gold, backends, *, gated=(), targets=None):
    """`backends`: name -> object with `route(texts)`. Returns the report dict; `report["passed"]` is False when a
    gated backend misses a target."""
    targets = {**DEFAULT_TARGETS, **(targets or {})}
    all_results = {name: run_backend(b, gold) for name, b in backends.items()}
    report = {"taxonomy_version": tax.version, "taxonomy_hash": tax.hash(), "gold_rows": len(gold),
              "targets": targets, "gated": list(gated), "backends": {}}
    passed = True
    for name, results in all_results.items():
        rep = backend_report(tax, gold, results)
        rep["gates"] = gate_results(rep, targets)
        if name in gated and not all(g["met"] for g in rep["gates"].values()):
            passed = False
        report["backends"][name] = rep
    report["agreement"] = agreement(gold, all_results) if len(all_results) > 1 else []
    report["passed"] = passed
    return report


# ------------------------------------------------------------------ output
def _pct(v):
    return "-" if v is None else f"{v:.2%}"


def markdown(report):
    lines = [f"# Routing evaluation (taxonomy v{report['taxonomy_version']}, {report['gold_rows']} gold rows)", "",
             f"Gated: {', '.join(report['gated']) or 'none'} - overall: {'PASSED' if report['passed'] else 'FAILED'}",
             ""]
    lines += ["| backend | intent macro-F1 | label macro-F1 | difficulty exact | within one | adjusted | p50 ms | "
              "p95 ms | failures |", "|---|---|---|---|---|---|---|---|---|"]
    for name, rep in report["backends"].items():
        f = rep["fields"]
        lat = rep["latency_ms"]
        lines.append(f"| {name} | {f['intent']['macro_f1']:.3f} | {f['label']['macro_f1']:.3f} | "
                     f"{_pct(rep['difficulty']['exact'])} | {_pct(rep['difficulty']['within_one'])} | "
                     f"{_pct(rep['adjusted_share'])} | {lat['p50'] or 0:.0f} | {lat['p95'] or 0:.0f} | "
                     f"{sum(rep['failures'].values())} |")
    for name, rep in report["backends"].items():
        lines += ["", f"## {name}", "", "| target | value | needed | |", "|---|---|---|---|"]
        for g, r in rep["gates"].items():
            lines.append(f"| {g} | {r['value']:.3f} | {r['target']:.2f} | {'met' if r['met'] else 'MISSED'} |")
        if rep["failures"]:
            lines += ["", "Failures: " + ", ".join(f"{k} {v}" for k, v in rep["failures"].items())]
        lines += ["", "Accuracy by confidence (coverage / accuracy):", "",
                  "| field | " + " | ".join(f">= {t}" for t in THRESHOLDS) + " |",
                  "|---|" + "---|" * len(THRESHOLDS)]
        for field, table in rep["thresholds"].items():
            lines.append(f"| {field} | " + " | ".join(f"{_pct(t['coverage'])} / {_pct(t['accuracy'])}" for t in table)
                         + " |")
        for field in FIELDS:
            weak = sorted(rep["fields"][field]["per_class"], key=lambda c: c["f1"])[:5]
            lines += ["", f"Weakest {field} classes: " + ", ".join(
                f"{c['label']} F1 {c['f1']:.2f} (n={c['support']})" for c in weak if c["support"])]
    for pair in report["agreement"]:
        a, b = pair["backends"]
        lines += ["", f"## Agreement: {a} vs {b}", "",
                  ", ".join(f"{f} {_pct(v)}" for f, v in pair["fields"].items())]
        for ex in pair["examples"][:5]:
            lines.append(f"- {ex['text'][:80]!r}: {a} {ex[a]}, {b} {ex[b]}, gold {ex['gold']}")
    return "\n".join(lines) + "\n"


def write_report(report, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out_dir / f"{stamp}.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    (out_dir / f"{stamp}.md").write_text(markdown(report))
    return out_dir / f"{stamp}.md"


def build_backends(specs, tax, *, artifacts, device, api_key_env, timeout):
    from classifier_model.llm_backend import LLMBackend, LLMConfig
    from classifier_model.multitask import MultiTaskClassifier
    from classifier_model.routing import ClassifierBackend

    backends = {}
    for spec in specs:
        if spec == "classifier":
            backends["classifier"] = ClassifierBackend(MultiTaskClassifier.load(artifacts, device), tax)
        elif spec.startswith("llm:"):
            cfg = LLMConfig.parse(spec[4:], api_key_env=api_key_env, timeout=timeout)
            backends[cfg.model] = LLMBackend(cfg, tax)
        else:
            raise SystemExit(f"unknown backend {spec!r}: use 'classifier' or 'llm:<base_url>#<model>[#reasoning]'")
    return backends


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--gold", default="datasets/routing/gold.csv")
    p.add_argument("--taxonomy", default=str(DEFAULT_PATH))
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--device", default="auto")
    p.add_argument("--backend", action="append", required=True,
                   help="'classifier' or 'llm:<base_url>#<model>[#reasoning][#effort=<value>]'; repeatable")
    p.add_argument("--gate", action="append", default=[],
                   help="Backend whose missed targets fail the run ('classifier' or the llm model name)")
    p.add_argument("--api-key-env", help="NAME of the environment variable holding the llm API key")
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--out", default="reports/routing")
    for name, default in DEFAULT_TARGETS.items():
        p.add_argument(f"--target-{name.replace('_', '-')}", type=float, default=default, dest=name)
    args = p.parse_args(argv)

    tax = load_taxonomy(args.taxonomy)
    gold = read_gold(args.gold)
    backends = build_backends(args.backend, tax, artifacts=args.artifacts, device=args.device,
                              api_key_env=args.api_key_env, timeout=args.timeout)
    unknown = set(args.gate) - set(backends)
    if unknown:
        p.error(f"--gate names backend(s) not run: {', '.join(sorted(unknown))}")
    report = evaluate(tax, gold, backends, gated=args.gate, targets={k: getattr(args, k) for k in DEFAULT_TARGETS})
    path = write_report(report, args.out)
    print(markdown(report))
    print(f"Report: {path} (and .json)")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
