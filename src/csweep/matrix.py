"""Assemble cached per-(document, chunk) results into scores.jsonl and a matrix.

The cache is the source of truth: export reads it rather than accumulating
state in memory, so an interrupted run still exports everything it finished.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .cache import Cache, make_key
from .config import RunConfig
from .io_files import Classifier, Document
from .prompt import chunk_classifiers, chunk_hash


def collect(
    cfg: RunConfig, classifiers: list[Classifier], documents: list[Document], cache: Cache
) -> tuple[list[dict], dict]:
    """Merge every chunk's scores per document. Returns (rows, report)."""
    chunks = chunk_classifiers(classifiers, cfg.classifiers_per_call)
    hashes = [chunk_hash(c) for c in chunks]

    keys: dict[tuple[str, int], str] = {}
    for ci, h in enumerate(hashes):
        for doc in documents:
            keys[(doc.id, ci)] = make_key(cfg.model, cfg.prompt_version, h, doc.text)

    hits = cache.get_many(list(keys.values()))

    rows, complete, partial = [], 0, 0
    for doc in documents:
        merged: dict[str, float] = {}
        missing = 0
        for ci in range(len(chunks)):
            entry = hits.get(keys[(doc.id, ci)])
            if entry is None:
                missing += 1
                continue
            merged.update(entry["scores"])
        if missing == len(chunks):
            continue
        rows.append({"id": doc.id, "scores": merged, "missing_chunks": missing})
        complete += missing == 0
        partial += missing > 0

    report = {
        "documents": len(documents),
        "documents_with_scores": len(rows),
        "complete": complete,
        "partial": partial,
        "chunks_per_document": len(chunks),
        "cached_pairs": len(hits),
        "expected_pairs": len(keys),
    }
    return rows, report


def write_scores(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_matrix(
    out_dir: Path, rows: list[dict], classifiers: list[Classifier], threshold: float
) -> dict:
    """Write matrix.npz (sparse binary + probability) and marginals.csv."""
    try:
        import numpy as np
        import scipy.sparse as sp
    except ImportError:
        raise SystemExit("matrix export needs numpy and scipy: pip install 'classifier-sweep[matrix]'")

    index = {c.id: i for i, c in enumerate(classifiers)}
    doc_ids = [r["id"] for r in rows]
    ri, ci, pv, bv = [], [], [], []
    for r, row in enumerate(rows):
        for cid, p in row["scores"].items():
            j = index.get(cid)
            if j is None:
                continue
            ri.append(r)
            ci.append(j)
            pv.append(p)
            bv.append(1.0 if p >= threshold else 0.0)

    shape = (len(rows), len(classifiers))
    prob = sp.csr_matrix((pv, (ri, ci)), shape=shape)
    binary = sp.csr_matrix((bv, (ri, ci)), shape=shape)
    binary.eliminate_zeros()

    out_dir.mkdir(parents=True, exist_ok=True)
    sp.save_npz(out_dir / "matrix_prob.npz", prob)
    sp.save_npz(out_dir / "matrix_binary.npz", binary)
    (out_dir / "document_ids.json").write_text(json.dumps(doc_ids), encoding="utf-8")

    fire = np.asarray(binary.sum(axis=0)).ravel() / max(len(rows), 1)
    with (out_dir / "marginals.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["classifier_id", "name", "n_fired", "fire_rate"])
        counts = np.asarray(binary.sum(axis=0)).ravel()
        order = np.argsort(-fire)
        for j in order:
            w.writerow([classifiers[j].id, classifiers[j].name, int(counts[j]), f"{fire[j]:.6f}"])

    per_doc = np.asarray(binary.sum(axis=1)).ravel()
    return {
        "shape": list(shape),
        "density": float(binary.nnz / max(shape[0] * shape[1], 1)),
        "mean_fired_per_document": float(per_doc.mean()) if len(per_doc) else 0.0,
        "median_fired_per_document": float(np.median(per_doc)) if len(per_doc) else 0.0,
    }
