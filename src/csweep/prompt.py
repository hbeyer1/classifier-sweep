"""Prompt construction and response parsing.

One request = one chunk of A classifiers x one group of C documents.

The classifier block lives in the system message and is identical for every
group hitting that chunk, which is what makes prompt caching possible and what
makes packing documents worthwhile: the block is transmitted once per *group*,
not once per document.
"""

from __future__ import annotations

import hashlib
from typing import Iterable, Sequence

from .io_files import Classifier, Document

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "doc": {"type": "integer"},
                    "fired": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "p": {"type": "number"},
                            },
                            "required": ["id", "p"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["doc", "fired"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["results"],
    "additionalProperties": False,
}


def chunk_classifiers(classifiers: Sequence[Classifier], size: int) -> list[list[Classifier]]:
    return [list(classifiers[i : i + size]) for i in range(0, len(classifiers), size)]


def chunk_hash(chunk: Sequence[Classifier]) -> str:
    """Content hash of a chunk. Any edit to a definition invalidates its cache."""
    blob = "\n".join(f"{c.id}|{c.name}|{c.definition}" for c in chunk)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]


def build_system(chunk: Sequence[Classifier], instructions: str, multi: bool) -> str:
    lines = "\n".join(c.render() for c in chunk)
    shape = (
        "The user message contains several documents in <doc index=N> blocks. "
        "Return one result object per document, using its index as `doc`. "
        "Every document index must appear exactly once, even if `fired` is empty."
        if multi
        else "The user message contains one document, index 0. "
        "Return exactly one result object with doc = 0."
    )
    return f"{instructions}\n\n{shape}\n\nLabels:\n{lines}"


def build_user(docs: Sequence[Document]) -> str:
    return "\n\n".join(
        f'<doc index="{i}">\n{d.text}\n</doc>' for i, d in enumerate(docs)
    )


def parse_response(
    payload: dict, docs: Sequence[Document], valid_ids: set[str], threshold: float
) -> dict[str, dict[str, float]]:
    """Split a group response into {doc_id: {classifier_id: p}}.

    Missing documents are omitted rather than recorded as empty, so a truncated
    or malformed response leaves those pairs pending instead of silently
    caching a wrong "nothing fired".
    """
    out: dict[str, dict[str, float]] = {}
    for item in payload.get("results") or []:
        try:
            index = int(item.get("doc"))
        except (TypeError, ValueError):
            continue
        if not 0 <= index < len(docs):
            continue
        scores: dict[str, float] = {}
        for entry in item.get("fired") or []:
            cid = entry.get("id")
            if cid not in valid_ids:
                continue  # hallucinated or out-of-chunk id
            try:
                p = float(entry.get("p"))
            except (TypeError, ValueError):
                continue
            p = min(1.0, max(0.0, p))
            if p >= threshold:
                scores[cid] = p
        out[docs[index].id] = scores
    return out


def estimate_output_tokens(n_docs: int, n_classifiers: int, expected_fire_rate: float = 0.03) -> int:
    """Rough per-call output budget: JSON scaffolding + ~8 tokens per fired item."""
    scaffold = 12 + 14 * n_docs
    items = max(1.0, n_docs * n_classifiers * expected_fire_rate)
    return int(scaffold + items * 8)


def iter_groups(items: Sequence, size: int) -> Iterable[list]:
    for i in range(0, len(items), size):
        yield list(items[i : i + size])
