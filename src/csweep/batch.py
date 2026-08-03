"""OpenAI Batch API runner: half price, 24h turnaround.

Chunks are submitted strictly sequentially — submit, poll to a terminal state,
collect, then the next one — so enqueued tokens never pile up against the org's
queue limit. A chunk rejected for exceeding that limit is halved and retried.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .cache import Cache, make_key
from .config import RunConfig
from .io_files import Classifier, Document
from .prompt import (
    build_system,
    build_user,
    chunk_classifiers,
    chunk_hash,
    estimate_output_tokens,
    iter_groups,
    parse_response,
    RESPONSE_SCHEMA,
)
from .runner import Usage, _build_tasks
from .tokens import Counter

TERMINAL = {"completed", "failed", "expired", "cancelled"}
MIN_SPLIT = 32
POLL_SECONDS = 30


def _body(task, cfg: RunConfig, max_out: int) -> dict:
    body = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": task.system},
            {"role": "user", "content": build_user(task.docs)},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "scores", "strict": True, "schema": RESPONSE_SCHEMA},
        },
        "max_completion_tokens": max_out,
    }
    if cfg.reasoning_effort:
        body["reasoning_effort"] = cfg.reasoning_effort
    return body


def _pack(tasks, counter: Counter, budget: int, max_requests: int) -> list[list]:
    out, current, total = [], [], 0
    for task in tasks:
        cost = counter(task.system) + counter(build_user(task.docs))
        if current and (total + cost > budget or len(current) >= max_requests):
            out.append(current)
            current, total = [], 0
        current.append(task)
        total += cost
    if current:
        out.append(current)
    return out


def _submit(client, tasks, cfg: RunConfig, work_dir: Path, label: str) -> dict[str, dict]:
    """Submit one chunk and block until it reaches a terminal state."""
    stamp = time.strftime("%Y%m%dT%H%M%S")
    path = work_dir / f"batch_{stamp}_{label.replace('/', '-')}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for i, task in enumerate(tasks):
            max_out = cfg.max_output_tokens or estimate_output_tokens(
                len(task.docs), len(task.chunk)
            ) * 3
            f.write(
                json.dumps(
                    {
                        "custom_id": str(i),
                        "method": "POST",
                        "url": "/v1/chat/completions",
                        "body": _body(task, cfg, max_out),
                    }
                )
                + "\n"
            )

    upload = client.files.create(file=path.open("rb"), purpose="batch")
    job = client.batches.create(
        input_file_id=upload.id, endpoint="/v1/chat/completions", completion_window="24h"
    )
    print(f"[batch] {label}: submitted {len(tasks):,} requests as {job.id}")

    while job.status not in TERMINAL:
        time.sleep(POLL_SECONDS)
        job = client.batches.retrieve(job.id)
        counts = job.request_counts
        print(
            f"[batch] {label}: {job.status} "
            f"({getattr(counts, 'completed', 0)}/{getattr(counts, 'total', 0)})",
            flush=True,
        )

    if job.status != "completed" and not job.output_file_id:
        raise RuntimeError(f"batch {job.id} ended as {job.status}: {job.errors}")

    results: dict[str, dict] = {}
    if job.output_file_id:
        content = client.files.content(job.output_file_id).text
        for line in content.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            results[row["custom_id"]] = row
    return results


def _is_token_limit_error(exc: Exception) -> bool:
    return "token_limit_exceeded" in str(exc) or "enqueued" in str(exc).lower()


def run_batch(
    cfg: RunConfig, classifiers: list[Classifier], documents: list[Document], cache: Cache
) -> Usage:
    from openai import OpenAI

    tasks, n_hits = _build_tasks(cfg, classifiers, documents, cache)
    n_chunks = len(chunk_classifiers(classifiers, cfg.classifiers_per_call))
    print(
        f"[batch] {len(documents) * n_chunks:,} (doc, chunk) pairs | {n_hits:,} cached | "
        f"{len(tasks):,} requests to send"
    )
    if not tasks:
        return Usage()

    client = OpenAI()
    counter = Counter(cfg.model, cfg.chars_per_token)
    usage = Usage()
    work_dir = cfg.out_dir / "batch"

    queue = _pack(tasks, counter, budget=4_000_000, max_requests=50_000)
    print(f"[batch] {len(queue)} chunk(s) to submit sequentially")

    i = 0
    while i < len(queue):
        group = queue[i]
        label = f"{i + 1}/{len(queue)}"
        try:
            raw = _submit(client, group, cfg, work_dir, label)
        except Exception as exc:
            if _is_token_limit_error(exc) and len(group) > MIN_SPLIT:
                half = len(group) // 2
                print(f"[batch] {label}: queue limit hit, splitting into {half} + {len(group) - half}")
                queue[i : i + 1] = [group[:half], group[half:]]
                time.sleep(60)
                continue
            raise

        writes: dict[str, dict] = {}
        for j, task in enumerate(group):
            row = raw.get(str(j))
            if row is None or row.get("error"):
                usage.failures += 1
                if row and row.get("error"):
                    usage.errors.append(str(row["error"])[:200])
                continue
            body = row["response"]["body"]
            u = body.get("usage") or {}
            usage.input_tokens += u.get("prompt_tokens", 0)
            usage.output_tokens += u.get("completion_tokens", 0)
            usage.cached_tokens += (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)

            content = (body.get("choices") or [{}])[0].get("message", {}).get("content")
            if not content:
                usage.failures += 1
                continue
            try:
                payload = json.loads(content)
            except json.JSONDecodeError:
                usage.failures += 1
                continue
            valid = {c.id for c in task.chunk}
            scores = parse_response(payload, task.docs, valid, cfg.threshold)
            for doc, key in zip(task.docs, task.keys):
                if doc.id in scores:
                    writes[key] = {"scores": scores[doc.id]}
            usage.calls += 1

        cache.set_many(writes)
        print(f"[batch] {label}: cached {len(writes):,} document results")
        i += 1

    return usage
