"""Model catalogue, rate limits, and the run configuration object.

Prices and rate limits are a moving target. Everything here is a *default*
that any CLI flag can override, and `--price-in/--price-out/--tpm/--rpm/--tpd`
exist precisely so you never have to edit this file to run a job. Verify
against https://platform.openai.com/docs/pricing and your own limits page
before trusting an estimate to the dollar.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PRICES_AS_OF = "2026-08"


@dataclass(frozen=True)
class ModelSpec:
    """List price ($ per 1M tokens) and default sync rate limits for a model."""

    price_in: float
    price_out: float
    tpm: int
    rpm: int
    tpd: int | None = None  # None = no daily cap known


# Defaults reflect a mid-tier account. Yours will differ: check your limits page.
MODELS: dict[str, ModelSpec] = {
    "gpt-5-mini":    ModelSpec(0.25,   2.00, 4_000_000, 5_000,  40_000_000),
    "gpt-5-nano":    ModelSpec(0.05,   0.40, 4_000_000, 5_000,  40_000_000),
    "gpt-5":         ModelSpec(1.25,  10.00, 2_000_000, 5_000, 100_000_000),
    "gpt-5-pro":     ModelSpec(15.00, 120.00,  800_000, 5_000,  50_000_000),
    "gpt-5.6-luna":  ModelSpec(0.20,   1.20, 4_000_000, 5_000,  40_000_000),
    "gpt-5.6-terra": ModelSpec(2.00,  12.00, 2_000_000, 5_000, 100_000_000),
    "gpt-5.6-sol":   ModelSpec(5.00,  30.00, 2_000_000, 5_000, 100_000_000),
}

BATCH_DISCOUNT = 0.5          # Batch API bills at half of list
DEFAULT_BATCH_TPD = 100_000_000  # enqueued-token/day ceiling for the batch queue

DEFAULT_INSTRUCTIONS = (
    "You judge which of the labels below apply to each document. "
    "Report ONLY labels with probability >= {threshold} that the label applies. "
    "p is your probability that the label applies. Be conservative: most labels "
    "are absent for any given document."
)


@dataclass
class RunConfig:
    """Everything a sweep needs. Built from CLI args; nothing is read globally."""

    classifiers_path: Path
    documents_path: Path
    out_dir: Path

    # --- the two axes that decide cost and wall clock ---
    classifiers_per_call: int = 50   # A: labels packed into one prompt
    documents_per_call: int = 1      # C: documents packed into one prompt

    model: str = "gpt-5-mini"
    mode: str = "sync"               # sync | batch
    threshold: float = 0.30          # report floor; also the binarisation default
    instructions: str | None = None
    prompt_version: str = "v1"       # bump to invalidate the cache for this stage
    reasoning_effort: str = "minimal"
    max_output_tokens: int = 0       # 0 = auto-size from C and A

    # --- throughput ---
    concurrency: int = 64
    tpm: int | None = None
    rpm: int | None = None
    tpd: int | None = None
    max_retries: int = 6

    # --- pricing overrides ---
    price_in: float | None = None
    price_out: float | None = None

    # --- input field names ---
    classifier_id_field: str = "id"
    classifier_name_field: str = "name"
    classifier_def_field: str = "definition"
    doc_id_field: str = "id"
    doc_text_field: str = "text"

    chars_per_token: float = 4.0     # fallback when tiktoken is unavailable
    limit_documents: int | None = None
    dry_run: bool = False
    seed: int = 0

    def spec(self) -> ModelSpec:
        """Model defaults, with any CLI override applied on top."""
        base = MODELS.get(self.model)
        if base is None:
            if self.price_in is None or self.price_out is None:
                raise SystemExit(
                    f"unknown model {self.model!r}: pass --price-in and --price-out "
                    f"(known: {', '.join(sorted(MODELS))})"
                )
            base = ModelSpec(self.price_in, self.price_out, 1_000_000, 5_000, None)
        return ModelSpec(
            price_in=self.price_in if self.price_in is not None else base.price_in,
            price_out=self.price_out if self.price_out is not None else base.price_out,
            tpm=self.tpm or base.tpm,
            rpm=self.rpm or base.rpm,
            tpd=self.tpd if self.tpd is not None else base.tpd,
        )

    def resolved_instructions(self) -> str:
        template = self.instructions or DEFAULT_INSTRUCTIONS
        return template.replace("{threshold}", str(self.threshold))

    @property
    def cache_path(self) -> Path:
        return self.out_dir / "cache.sqlite"

    @property
    def scores_path(self) -> Path:
        return self.out_dir / "scores.jsonl"


def load_dotenv(path: Path | str = ".env") -> None:
    """Populate os.environ from a .env file. Existing vars always win."""
    p = Path(path)
    if not p.exists():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))
