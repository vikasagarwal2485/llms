"""Build the routing dataset: datasets/routing/routing.csv and datasets/routing/{intent,label,difficulty}/{train,val,test}.csv.

Imports AG News and SMS spam, optionally generates the uncovered cells with a teacher chat model (cached, cross-checked),
keeps the hand-checked gold file as every head's test split, and writes a coverage report.

Usage:
  python examples/prepare_routing.py --teacher "http://localhost:11434#qwen3:8b#effort=none"
  python examples/prepare_routing.py --teacher ... --gold-candidates 80   # also draft rows for gold review
  python examples/prepare_routing.py                                     # rebuild from the cache, no model calls
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from classifier_model.llm_backend import LLMConfig  # noqa: E402
from classifier_model.routing_data import (  # noqa: E402
    BuildError, CellCache, build, cells, gold_candidates, generate_rows, import_platform_rows, llm_classify_fn,
    llm_generate_fn,
    write_combined,
)
from classifier_model.taxonomy import DEFAULT_PATH, load_taxonomy  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--taxonomy", default=str(DEFAULT_PATH))
    p.add_argument("--out", default="datasets/routing")
    p.add_argument("--gold", default=None, help="Hand-checked gold file (default: <out>/gold.csv)")
    p.add_argument("--ag-news", default="datasets/ag_news")
    p.add_argument("--spam", default="datasets/spam")
    p.add_argument("--teacher", help="<base_url>#<model>[#reasoning][#effort=<value>]: writes the cells' requests")
    p.add_argument("--checker", help="Same format: cross-checks the teacher's requests (default: the teacher)")
    p.add_argument("--api-key-env", help="NAME of the environment variable holding the teacher's API key")
    p.add_argument("--per-cell", type=int, default=40, help="Requests the teacher writes per cell")
    p.add_argument("--extra-batches", action="append", default=[], metavar="LABEL=N",
                   help="Generate N more batches for the cells of LABEL (repeatable), to top up a short value")
    p.add_argument("--max-per-value", type=int, default=400,
                   help="Training rows kept per head value, so AG News does not dominate the label head")
    p.add_argument("--ham-rows", type=int, default=300, help="SMS ham messages imported as label `none`")
    p.add_argument("--min-train", type=int, default=50)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--regenerate", action="store_true", help="Ignore the cache and call the models again")
    p.add_argument("--gold-candidates", type=int, default=0, metavar="N",
                   help="Also write <out>/gold_candidates.csv with up to N teacher drafts per intent, for review")
    p.add_argument("--platform-rows", action="append", default=[], metavar="CSV",
                   help="Training rows exported by the eval platform's classifier improvement loop (repeatable)")
    p.add_argument("--no-casual", action="store_true",
                   help="Do not add the casual form (lower case, no closing punctuation) of each train/val request")
    args = p.parse_args(argv)

    tax = load_taxonomy(args.taxonomy)
    out = Path(args.out)
    gold = Path(args.gold) if args.gold else out / "gold.csv"
    excluded = Counter()
    generated = []
    cache = CellCache(out / ".cache" / "teacher.jsonl", regenerate=args.regenerate)
    if args.teacher:
        teacher = LLMConfig.parse(args.teacher, api_key_env=args.api_key_env, timeout=120)
        checker = LLMConfig.parse(args.checker, api_key_env=args.api_key_env, timeout=120) if args.checker else teacher
        cell_list = cells(tax)
        extra = {}
        for spec in args.extra_batches:
            label, _, n = spec.partition("=")
            if label not in tax.labels or not n.isdigit():
                p.error(f"--extra-batches expects LABEL=N with a taxonomy label, got {spec!r}")
            extra[label] = int(n)
        relabelled = Counter()
        print(f"Teacher {teacher.model}, checker {checker.model}: {len(cell_list)} cells x {args.per_cell} requests")
        generated = generate_rows(
            tax, cell_list, args.per_cell,
            generate=llm_generate_fn(teacher, tax), classify=llm_classify_fn(checker, tax),
            teacher=teacher.model, checker=checker.model, cache=cache, excluded=excluded,
            relabelled=relabelled, extra_batches=extra,
            progress=lambda n, total, cell: print(f"  [{n}/{total}] {'/'.join(cell)}", flush=True))
        print(f"Kept {len(generated)} teacher rows (checker's label differs from the cell's: {relabelled['label']}, "
              f"level differs: {relabelled['difficulty']}); dropped {dict(excluded)}")
    elif cache.data:
        print("No --teacher: generated rows are only rebuilt with --teacher (the cache makes that free).")
    for path in args.platform_rows:
        try:
            platform = import_platform_rows(path)
        except (BuildError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(f"Platform rows from {path}: {len(platform)}")
        generated = [*generated, *platform]
    if args.gold_candidates:
        drafts = gold_candidates(generated, args.gold_candidates, seed=args.seed)
        out.mkdir(parents=True, exist_ok=True)
        write_combined(out / "gold_candidates.csv", drafts)
        print(f"Wrote {len(drafts)} drafts to {out / 'gold_candidates.csv'} - review them by hand before copying "
              f"any into {gold}")
    try:
        report = build(tax, out_dir=out, gold_path=gold, ag_news_dir=args.ag_news, spam_dir=args.spam,
                       generated=generated, seed=args.seed, val_fraction=args.val_fraction,
                       max_per_value=args.max_per_value, min_train=args.min_train,
                       prior_excluded=excluded, ham_rows=args.ham_rows, casual=not args.no_casual)
    except BuildError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for reason, n in report["excluded"].items():
        print(f"  excluded {reason}: {n}")
    print(f"Wrote {out}/routing.csv, {out}/{{intent,label,difficulty}}/{{train,val,test}}.csv and {out}/report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
