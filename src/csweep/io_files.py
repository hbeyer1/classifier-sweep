"""Loading classifiers and documents from JSONL / JSON / CSV.

Field names are configurable so you can point this at whatever schema a project
already uses instead of reshaping the data first.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True)
class Classifier:
    id: str
    name: str
    definition: str

    def render(self) -> str:
        """One prompt line. Definition is optional; name alone is valid."""
        if self.definition:
            return f"{self.id} | {self.name}: {self.definition}"
        return f"{self.id} | {self.name}"


@dataclass(frozen=True)
class Document:
    id: str
    text: str


def _rows(path: Path) -> Iterator[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
    elif suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            # tolerate {"activities": [...]} / {"items": [...]} style wrappers
            lists = [v for v in payload.values() if isinstance(v, list)]
            if len(lists) != 1:
                raise SystemExit(
                    f"{path}: JSON object must contain exactly one list "
                    f"(found {len(lists)}); use a .jsonl file instead"
                )
            payload = lists[0]
        yield from payload
    elif suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as f:
            yield from csv.DictReader(f)
    else:
        raise SystemExit(f"{path}: unsupported extension (want .jsonl, .json or .csv)")


def _pick(row: dict[str, Any], field: str, path: Path, what: str) -> Any:
    if field not in row:
        raise SystemExit(
            f"{path}: {what} record is missing field {field!r}. "
            f"Available: {', '.join(sorted(map(str, row)))}"
        )
    return row[field]


def load_classifiers(path: Path, id_field: str, name_field: str, def_field: str) -> list[Classifier]:
    out: list[Classifier] = []
    seen: set[str] = set()
    for row in _rows(path):
        cid = str(_pick(row, id_field, path, "classifier"))
        if cid in seen:
            raise SystemExit(f"{path}: duplicate classifier id {cid!r}")
        seen.add(cid)
        out.append(
            Classifier(
                id=cid,
                name=str(_pick(row, name_field, path, "classifier")),
                definition=str(row.get(def_field) or ""),
            )
        )
    if not out:
        raise SystemExit(f"{path}: no classifiers found")
    out.sort(key=lambda c: c.id)  # stable order => stable chunk hashes => stable cache
    return out


def load_documents(
    path: Path, id_field: str, text_field: str, limit: int | None = None
) -> list[Document]:
    out: list[Document] = []
    seen: set[str] = set()
    for row in _rows(path):
        did = str(_pick(row, id_field, path, "document"))
        if did in seen:
            raise SystemExit(f"{path}: duplicate document id {did!r}")
        seen.add(did)
        text = str(_pick(row, text_field, path, "document"))
        if not text.strip():
            continue
        out.append(Document(id=did, text=text))
        if limit is not None and len(out) >= limit:
            break
    if not out:
        raise SystemExit(f"{path}: no documents found")
    return out


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n
