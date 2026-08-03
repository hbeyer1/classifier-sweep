"""csweep command line: estimate | run | export | grid."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from . import __version__
from .cache import Cache
from .config import DEFAULT_BATCH_TPD, MODELS, PRICES_AS_OF, RunConfig, load_dotenv
from .estimate import estimate, sweep_grid
from .io_files import load_classifiers, load_documents
from .matrix import collect, write_matrix, write_scores

DEFAULT_GRID = [(1, 50), (5, 50), (10, 75), (20, 150), (40, 300)]


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--classifiers", required=True, type=Path, help="jsonl/json/csv of labels")
    p.add_argument("--documents", required=True, type=Path, help="jsonl/json/csv of documents")
    p.add_argument("-o", "--out", type=Path, default=Path("out"), help="output directory")

    pack = p.add_argument_group("packing (these two flags decide cost and wall clock)")
    pack.add_argument("-A", "--classifiers-per-call", type=int, default=50,
                      help="labels per prompt (default: 50)")
    pack.add_argument("-C", "--documents-per-call", type=int, default=1,
                      help="documents per prompt (default: 1). Raising this is what "
                           "amortises the label block; cost falls roughly as 1/C")

    p.add_argument("--model", default="gpt-5-mini")
    p.add_argument("--mode", choices=["sync", "batch"], default="sync")
    p.add_argument("--threshold", type=float, default=0.30, help="report/binarise floor")
    p.add_argument("--instructions", help="override the task instructions")
    p.add_argument("--instructions-file", type=Path, help="read instructions from a file")
    p.add_argument("--prompt-version", default="v1", help="bump to invalidate the cache")
    p.add_argument("--reasoning-effort", default="minimal")
    p.add_argument("--max-output-tokens", type=int, default=0, help="0 = auto")
    p.add_argument("--limit", type=int, help="only the first N documents")

    lim = p.add_argument_group("throughput")
    lim.add_argument("--concurrency", type=int, default=64)
    lim.add_argument("--tpm", type=int, help="override tokens/minute")
    lim.add_argument("--rpm", type=int, help="override requests/minute")
    lim.add_argument("--tpd", type=int, help="override tokens/day")
    lim.add_argument("--batch-tpd", type=int, default=DEFAULT_BATCH_TPD)
    lim.add_argument("--max-retries", type=int, default=6)

    price = p.add_argument_group("pricing overrides ($ per 1M tokens)")
    price.add_argument("--price-in", type=float)
    price.add_argument("--price-out", type=float)

    fields = p.add_argument_group("input field names")
    fields.add_argument("--classifier-id-field", default="id")
    fields.add_argument("--classifier-name-field", default="name")
    fields.add_argument("--classifier-def-field", default="definition")
    fields.add_argument("--doc-id-field", default="id")
    fields.add_argument("--doc-text-field", default="text")

    p.add_argument("--chars-per-token", type=float, default=4.0,
                   help="estimation fallback when tiktoken is unavailable")


def _config(args) -> RunConfig:
    instructions = args.instructions
    if getattr(args, "instructions_file", None):
        instructions = args.instructions_file.read_text(encoding="utf-8").strip()
    return RunConfig(
        classifiers_path=args.classifiers,
        documents_path=args.documents,
        out_dir=args.out,
        classifiers_per_call=args.classifiers_per_call,
        documents_per_call=args.documents_per_call,
        model=args.model,
        mode=args.mode,
        threshold=args.threshold,
        instructions=instructions,
        prompt_version=args.prompt_version,
        reasoning_effort=args.reasoning_effort,
        max_output_tokens=args.max_output_tokens,
        concurrency=args.concurrency,
        tpm=args.tpm,
        rpm=args.rpm,
        tpd=args.tpd,
        max_retries=args.max_retries,
        price_in=args.price_in,
        price_out=args.price_out,
        classifier_id_field=args.classifier_id_field,
        classifier_name_field=args.classifier_name_field,
        classifier_def_field=args.classifier_def_field,
        doc_id_field=args.doc_id_field,
        doc_text_field=args.doc_text_field,
        chars_per_token=args.chars_per_token,
        limit_documents=args.limit,
        dry_run=getattr(args, "dry_run", False),
    )


def _load(cfg: RunConfig):
    classifiers = load_classifiers(
        cfg.classifiers_path,
        cfg.classifier_id_field,
        cfg.classifier_name_field,
        cfg.classifier_def_field,
    )
    documents = load_documents(
        cfg.documents_path, cfg.doc_id_field, cfg.doc_text_field, cfg.limit_documents
    )
    return classifiers, documents


def cmd_estimate(args) -> int:
    cfg = _config(args)
    classifiers, documents = _load(cfg)
    est = estimate(cfg, classifiers, documents, args.batch_tpd)
    print(f"\nestimate  [prices as of {PRICES_AS_OF} — verify before trusting to the dollar]")
    print(est.render())
    if args.json:
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        (cfg.out_dir / "estimate.json").write_text(
            json.dumps(est.to_dict(), indent=2), encoding="utf-8"
        )
        print(f"\nwrote {cfg.out_dir / 'estimate.json'}")
    return 0


def cmd_grid(args) -> int:
    cfg = _config(args)
    classifiers, documents = _load(cfg)
    grid = DEFAULT_GRID
    if args.grid:
        grid = []
        for pair in args.grid.split(","):
            c, _, a = pair.strip().partition("x")
            grid.append((int(c), int(a)))
    rows = sweep_grid(cfg, classifiers, documents, args.batch_tpd, grid)

    print(f"\n{len(documents):,} documents x {len(classifiers):,} classifiers "
          f"= {len(documents) * len(classifiers):,} judgements  [{cfg.mode}, {cfg.model}]\n")
    header = f"{'C x A':<12}{'calls':>12}{'input tok':>15}{'cost':>12}{'wall clock':>14}"
    print(header)
    print("-" * len(header))
    for est in rows:
        wall = (
            f"{est.hours_wall:,.1f}h" if est.mode == "sync" else f"{est.days_tpd:,.1f}d queue"
        )
        print(
            f"{f'{est.documents_per_call} x {est.classifiers_per_call}':<12}"
            f"{est.n_calls:>12,}{est.input_tokens:>15,}"
            f"{'$' + format(est.cost_usd, ',.2f'):>12}{wall:>14}"
        )
    print("\nA is capped by the model's judgement quality; C by cross-document contamination.")
    print("Validate both on a subsample before committing to a packing.")
    return 0


def cmd_run(args) -> int:
    cfg = _config(args)
    classifiers, documents = _load(cfg)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    est = estimate(cfg, classifiers, documents, args.batch_tpd)
    print("\nplanned:")
    print(est.render())
    if not args.yes and not cfg.dry_run:
        reply = input(f"\nproceed? [y/N] ").strip().lower()
        if reply not in {"y", "yes"}:
            print("aborted")
            return 1

    cache = Cache(cfg.cache_path)
    try:
        if cfg.mode == "batch":
            from .batch import run_batch

            usage = run_batch(cfg, classifiers, documents, cache)
        else:
            from .runner import run_sync

            usage = asyncio.run(run_sync(cfg, classifiers, documents, cache))

        spec = cfg.spec()
        cost = usage.cost(spec.price_in, spec.price_out)
        if cfg.mode == "batch":
            cost *= 0.5

        rows, report = collect(cfg, classifiers, documents, cache)
        write_scores(cfg.scores_path, rows)
        report.update(
            {
                "model": cfg.model,
                "mode": cfg.mode,
                "classifiers_per_call": cfg.classifiers_per_call,
                "documents_per_call": cfg.documents_per_call,
                "calls_ok": usage.calls,
                "calls_failed": usage.failures,
                "retries": usage.retries,
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "cached_input_tokens": usage.cached_tokens,
                "actual_cost_usd": round(cost, 4),
                "estimated_cost_usd": round(est.cost_usd, 4),
                "errors_sample": usage.errors[:10],
            }
        )
        (cfg.out_dir / "run_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )

        print(f"\nwrote {cfg.scores_path} ({len(rows):,} documents)")
        print(f"      {cfg.out_dir / 'run_report.json'}")
        print(
            f"cost: ${cost:,.4f} actual vs ${est.cost_usd:,.2f} estimated"
            + (f"  ({usage.cached_tokens:,} cached input tokens)" if usage.cached_tokens else "")
        )
        if report["partial"]:
            print(f"warning: {report['partial']:,} document(s) have missing chunks — rerun to fill")
    finally:
        cache.close()
    return 0


def cmd_export(args) -> int:
    cfg = _config(args)
    classifiers, documents = _load(cfg)
    cache = Cache(cfg.cache_path)
    try:
        rows, report = collect(cfg, classifiers, documents, cache)
    finally:
        cache.close()
    write_scores(cfg.scores_path, rows)
    stats = write_matrix(cfg.out_dir, rows, classifiers, cfg.threshold)
    report["matrix"] = stats
    (cfg.out_dir / "export_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nwrote {cfg.out_dir}/scores.jsonl, matrix_binary.npz, matrix_prob.npz, marginals.csv")
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(
        prog="csweep",
        description="Score every document against every classifier with an LLM, "
                    "packing both axes to control cost and wall clock.",
    )
    parser.add_argument("--version", action="version", version=f"csweep {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("estimate", help="project cost and wall clock; no API calls")
    _add_common(p)
    p.add_argument("--json", action="store_true", help="also write estimate.json")
    p.set_defaults(func=cmd_estimate)

    p = sub.add_parser("grid", help="compare packings side by side")
    _add_common(p)
    p.add_argument("--grid", help="e.g. '1x50,5x50,20x150' (default: a standard ladder)")
    p.set_defaults(func=cmd_grid)

    p = sub.add_parser("run", help="execute the sweep (resumable)")
    _add_common(p)
    p.add_argument("-y", "--yes", action="store_true", help="skip the confirmation prompt")
    p.add_argument("--dry-run", action="store_true",
                   help="exercise the full pipeline with synthetic results, no API calls")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("export", help="rebuild scores.jsonl and the matrix from the cache")
    _add_common(p)
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("models", help="list known models with default prices and limits")
    p.set_defaults(func=lambda a: _print_models())

    args = parser.parse_args(argv)
    return args.func(args)


def _print_models() -> int:
    print(f"prices as of {PRICES_AS_OF} ($/1M tokens); override with --price-in/--price-out\n")
    header = f"{'model':<16}{'in':>8}{'out':>8}{'TPM':>12}{'RPM':>8}{'TPD':>14}"
    print(header)
    print("-" * len(header))
    for name, s in MODELS.items():
        tpd = f"{s.tpd:,}" if s.tpd else "-"
        print(f"{name:<16}{s.price_in:>8.2f}{s.price_out:>8.2f}{s.tpm:>12,}{s.rpm:>8,}{tpd:>14}")
    return 0
