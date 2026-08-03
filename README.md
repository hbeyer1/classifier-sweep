# classifier-sweep

Score every document against every classifier with an LLM, with explicit control
over how prompts are packed on **both** axes.

You give it a set of classifiers (id, name, definition) and a set of documents
(id, text). It returns a document × classifier probability matrix. The two flags
that matter are `-A` (classifiers per call) and `-C` (documents per call); on a
large job they move cost and wall clock by orders of magnitude.

```bash
csweep estimate --classifiers labels.jsonl --documents docs.jsonl -A 150 -C 20
csweep grid     --classifiers labels.jsonl --documents docs.jsonl
csweep run      --classifiers labels.jsonl --documents docs.jsonl -A 150 -C 20
csweep export   --classifiers labels.jsonl --documents docs.jsonl -A 150
```

## Why -C is the flag that matters

The obvious way to batch is to put many classifiers in one prompt. That helps,
but not with the term that dominates a large sweep — and it's worth seeing why
before you pick a packing.

```
classifier tokens = calls × A × T_label
                  = (N_docs × M/A) × A × T_label
                  = N_docs × M × T_label          ← A cancels out
```

Chunking classifiers changes how many times each *document* is retransmitted.
It cannot change how many times the *classifier block* is retransmitted: that is
once per document, whatever A you choose. On a job with 1,000 classifiers
averaging ~53 tokens each, that's ~53k tokens per document before you have sent
a single word of the document itself.

Packing documents is what divides that term. Per-pair input cost is roughly:

```
T_label/C + T_doc/A
```

so cost falls as **1/C**. For a fixed call size the two terms balance when
`A × T_label = C × T_doc`, i.e. **A ≈ (T_doc / T_label) × C** — with ~400-token
documents and ~53-token labels, A ≈ 7.5 × C. `csweep grid` prints the trade
curve for your actual data so you don't have to work this out by hand.

Both axes are bounded by quality, not arithmetic: large A degrades judgement
across a long label list, and large C invites cross-document contamination and
position bias. Validate a packing on a subsample against a known-good run before
committing to it.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[all]'          # or: pip install -e .   (matrix export needs [matrix])
cp .env.example .env             # then add your OPENAI_API_KEY
```

`[all]` pulls in numpy/scipy (matrix export) and tiktoken (exact token counts).
Without tiktoken, estimates fall back to a chars/token ratio — set it with
`--chars-per-token` if you have measured your own.

## Input format

Classifiers — `.jsonl`, `.json` or `.csv`:

```json
{"id": "c001", "name": "Debug existing code", "definition": "The user shares code that is failing and asks for the cause or a fix. Does not count if the user asks for new code from scratch."}
```

Documents:

```json
{"id": "d001", "text": "User pasted a Python traceback showing a KeyError..."}
```

Field names are configurable, so you can point it at an existing schema
unchanged: `--classifier-id-field activity_id --doc-text-field joined_text`, etc.
`definition` is optional — name-only classifiers work and cost far less, at some
precision.

## Commands

| command | what it does |
|---|---|
| `estimate` | Projects calls, tokens, cost and wall clock. No API calls. |
| `grid` | Same, across several packings, as a comparison table. |
| `run` | Executes the sweep. Resumable. `--dry-run` exercises everything with synthetic results. |
| `export` | Rebuilds `scores.jsonl` + matrices from the cache. |
| `models` | Lists known models with default prices and rate limits. |

### run

```bash
csweep run --classifiers labels.jsonl --documents docs.jsonl \
    -A 150 -C 20 --model gpt-5-mini --mode sync --concurrency 80 -o out/
```

Prints the estimate and asks for confirmation (`-y` to skip). Three limiters pace
the run — a TPM bucket, an RPM bucket, and a concurrency semaphore — and whichever
is tightest sets the pace. Defaults come from `models`; override with
`--tpm/--rpm/--tpd`. To saturate 4M TPM with ~16k-token calls at ~20s latency you
need roughly 80 requests in flight, which is what `--concurrency` controls.

`--mode batch` uses the OpenAI Batch API: half price, up to 24h turnaround,
submitted in sequential chunks so enqueued tokens never pile up against the queue
limit.

Outputs `scores.jsonl` (one row per document), `run_report.json` (counts, tokens,
actual vs estimated cost), and `cache.sqlite`.

### export

```bash
csweep export --classifiers labels.jsonl --documents docs.jsonl -A 150 -o out/
```

Writes `matrix_prob.npz`, `matrix_binary.npz`, `marginals.csv` and
`document_ids.json` alongside `scores.jsonl`.

## Caching and resumability

Results are cached per **(document, classifier-chunk)**, not per request. Grouping
is purely a wire-level optimisation: a group response is split into one cache
entry per document before it is written.

That means:

- Interrupt a run at any point and rerun — it picks up exactly where it stopped.
- **Change `-C` and the cache still hits.** You can score at `-C 1`, then rerun
  packed at `-C 20`, and pay nothing for what you already have.
- Change `-A` and the cache misses, because the chunk contents (and so the chunk
  hash) changed. Same if you edit a classifier definition — only the affected
  chunk is invalidated, not the whole bank.
- `--prompt-version v2` invalidates everything deliberately.

A document whose response was malformed or truncated is left *pending* rather
than cached as "nothing fired", so a rerun retries it instead of silently
baking in a wrong negative.

## Notes

`--threshold` (default 0.30) is both the report floor given to the model and the
binarisation cut for the matrix. `--reasoning-effort minimal` keeps reasoning
tokens near zero on the gpt-5 family — raise it if the task needs deliberation,
but check the output-token bill, since reasoning tokens are billed as output.

Prices and rate limits in `config.py` are defaults as of the date in
`PRICES_AS_OF` and reflect a mid-tier account. Every one is overridable per run
(`--price-in`, `--price-out`, `--tpm`, `--rpm`, `--tpd`), so you never need to
edit the file. Verify against your own limits page before trusting an estimate
to the dollar.

## Try it

```bash
csweep grid --classifiers examples/classifiers.jsonl --documents examples/documents.jsonl \
    --grid 1x5,2x5,4x10
csweep run --classifiers examples/classifiers.jsonl --documents examples/documents.jsonl \
    -A 10 -C 4 --dry-run -o out/
```
