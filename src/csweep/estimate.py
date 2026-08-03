"""Cost and wall-clock projection. No API calls.

The whole point of the A/C flags is that they move these numbers by orders of
magnitude, so always run `csweep estimate` before `csweep run`.

Why C matters and A does not, for the dominant term:

    classifier tokens = calls x A x T_label
                      = (N_docs x M/A) x A x T_label
                      = N_docs x M x T_label          <- A cancels

Chunking classifiers amortises the *document* text; packing documents amortises
the *classifier block*. Only the second one touches the big term.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .config import BATCH_DISCOUNT, RunConfig
from .io_files import Classifier, Document
from .prompt import build_system, build_user, chunk_classifiers, estimate_output_tokens
from .tokens import Counter


@dataclass
class Estimate:
    n_documents: int
    n_classifiers: int
    n_judgements: int
    classifiers_per_call: int
    documents_per_call: int
    n_calls: int
    call_input_tokens: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cost_usd: float
    hours_tpm: float
    hours_rpm: float
    hours_wall: float
    days_tpd: float | None
    mode: str
    model: str
    token_method: str

    def render(self) -> str:
        lines = [
            f"  documents          {self.n_documents:,}",
            f"  classifiers        {self.n_classifiers:,}",
            f"  judgements         {self.n_judgements:,}",
            f"  packing            {self.documents_per_call} docs x "
            f"{self.classifiers_per_call} classifiers per call",
            f"  calls              {self.n_calls:,}  ({self.call_input_tokens:,} input tokens each)",
            f"  input tokens       {self.input_tokens:,}",
            f"  output tokens      {self.output_tokens:,} (estimated)",
            f"  cost               ${self.cost_usd:,.2f}  [{self.mode}, {self.model}]",
        ]
        if self.mode == "sync":
            lines += [
                f"  wall clock         {_hours(self.hours_wall)}"
                f"  (TPM {_hours(self.hours_tpm)}, RPM {_hours(self.hours_rpm)})",
            ]
            if self.days_tpd is not None:
                lines.append(
                    f"  daily cap          {self.days_tpd:,.1f} days if TPD is enforced"
                )
        else:
            lines.append(f"  queue              {self.days_tpd:,.1f} days at the batch TPD")
        lines.append(f"  token counting     {self.token_method}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return asdict(self)


def _hours(h: float) -> str:
    if h < 1:
        return f"{h * 60:,.0f}m"
    if h < 48:
        return f"{h:,.1f}h"
    return f"{h / 24:,.1f}d"


def estimate(
    cfg: RunConfig,
    classifiers: list[Classifier],
    documents: list[Document],
    batch_tpd: int,
) -> Estimate:
    counter = Counter(cfg.model, cfg.chars_per_token)
    spec = cfg.spec()
    A = cfg.classifiers_per_call
    C = cfg.documents_per_call
    chunks = chunk_classifiers(classifiers, A)
    multi = C > 1

    # Mean system-message size across chunks (the last chunk may be short).
    sys_tokens = sum(
        counter(build_system(chunk, cfg.resolved_instructions(), multi)) for chunk in chunks
    ) / len(chunks)

    # Mean document cost, including the <doc index=N> wrapper.
    doc_tokens = sum(counter(build_user([d])) for d in documents) / len(documents)

    n_groups = math.ceil(len(documents) / C)
    n_calls = n_groups * len(chunks)
    call_input = sys_tokens + C * doc_tokens
    input_tokens = int(n_calls * call_input)
    output_tokens = int(n_calls * estimate_output_tokens(C, A))
    total = input_tokens + output_tokens

    cost = input_tokens / 1e6 * spec.price_in + output_tokens / 1e6 * spec.price_out
    if cfg.mode == "batch":
        cost *= BATCH_DISCOUNT

    hours_tpm = total / spec.tpm / 60
    hours_rpm = n_calls / spec.rpm / 60
    if cfg.mode == "batch":
        days_tpd = input_tokens / batch_tpd
    else:
        days_tpd = total / spec.tpd if spec.tpd else None

    return Estimate(
        n_documents=len(documents),
        n_classifiers=len(classifiers),
        n_judgements=len(documents) * len(classifiers),
        classifiers_per_call=A,
        documents_per_call=C,
        n_calls=n_calls,
        call_input_tokens=int(call_input),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total,
        cost_usd=cost,
        hours_tpm=hours_tpm,
        hours_rpm=hours_rpm,
        hours_wall=max(hours_tpm, hours_rpm),
        days_tpd=days_tpd,
        mode=cfg.mode,
        model=cfg.model,
        token_method=counter.method,
    )


def sweep_grid(
    cfg: RunConfig,
    classifiers: list[Classifier],
    documents: list[Document],
    batch_tpd: int,
    grid: list[tuple[int, int]],
) -> list[Estimate]:
    """Estimate a set of (C, A) packings so you can see the trade curve."""
    out = []
    for C, A in grid:
        variant = RunConfig(**{**cfg.__dict__, "documents_per_call": C, "classifiers_per_call": A})
        out.append(estimate(variant, classifiers, documents, batch_tpd))
    return out
