"""Synchronous-API runner: concurrent requests paced to saturate TPM.

Three limiters run at once — a TPM bucket, an RPM bucket, and a concurrency
semaphore. Whichever is tightest sets the pace. For a packed sweep TPM is
usually the binding one; at C=1 with tiny prompts RPM can take over.

Results are cached per document as they land, so a run is interruptible at any
moment and resumes with no lost work.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from dataclasses import dataclass, field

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
from .tokens import Counter


@dataclass
class Usage:
    calls: int = 0
    failures: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    retries: int = 0
    errors: list[str] = field(default_factory=list)

    def cost(self, price_in: float, price_out: float) -> float:
        billed_in = self.input_tokens - self.cached_tokens
        return (
            billed_in / 1e6 * price_in
            + self.cached_tokens / 1e6 * price_in * 0.1
            + self.output_tokens / 1e6 * price_out
        )


class Bucket:
    """Continuous-refill token bucket, in units per minute."""

    def __init__(self, per_minute: int):
        self.capacity = float(per_minute)
        self.available = float(per_minute)
        self.rate = per_minute / 60.0
        self.updated = time.monotonic()
        self.lock = asyncio.Lock()

    async def acquire(self, amount: float) -> None:
        amount = min(amount, self.capacity)  # never deadlock on an oversized request
        while True:
            async with self.lock:
                now = time.monotonic()
                self.available = min(
                    self.capacity, self.available + (now - self.updated) * self.rate
                )
                self.updated = now
                if self.available >= amount:
                    self.available -= amount
                    return
                wait = (amount - self.available) / self.rate
            await asyncio.sleep(min(max(wait, 0.01), 1.0))


@dataclass
class _Task:
    chunk_index: int
    chunk: list[Classifier]
    system: str
    docs: list[Document]
    keys: list[str]


def _build_tasks(
    cfg: RunConfig, classifiers: list[Classifier], documents: list[Document], cache: Cache
) -> tuple[list[_Task], int]:
    """Plan the work: cache-miss (doc, chunk) pairs, grouped into requests."""
    chunks = chunk_classifiers(classifiers, cfg.classifiers_per_call)
    multi = cfg.documents_per_call > 1
    instructions = cfg.resolved_instructions()

    all_keys: dict[tuple[int, str], str] = {}
    for ci, chunk in enumerate(chunks):
        h = chunk_hash(chunk)
        for doc in documents:
            all_keys[(ci, doc.id)] = make_key(cfg.model, cfg.prompt_version, h, doc.text)

    hits = cache.get_many(list(all_keys.values()))
    by_id = {d.id: d for d in documents}

    tasks: list[_Task] = []
    for ci, chunk in enumerate(chunks):
        pending = [d for d in documents if all_keys[(ci, d.id)] not in hits]
        if not pending:
            continue
        system = build_system(chunk, instructions, multi)
        for group in iter_groups(pending, cfg.documents_per_call):
            tasks.append(
                _Task(
                    chunk_index=ci,
                    chunk=chunk,
                    system=system,
                    docs=group,
                    keys=[all_keys[(ci, d.id)] for d in group],
                )
            )
    return tasks, len(hits)


DRY_RUN_FIRE_RATE = 0.08  # dense enough that a small smoke test exercises the matrix path


def _fake_scores(task: _Task, cfg: RunConfig) -> dict[str, dict[str, float]]:
    """Deterministic pseudo-results for --dry-run.

    Seeded per (document, classifier) so repeated dry runs are reproducible and
    a rerun at a different packing produces identical scores — which is what
    makes --dry-run usable for verifying the cache behaves.
    """
    rng = random.Random()
    out: dict[str, dict[str, float]] = {}
    for doc in task.docs:
        scores: dict[str, float] = {}
        for c in task.chunk:
            rng.seed(f"{cfg.seed}|{doc.id}|{c.id}")
            if rng.random() < DRY_RUN_FIRE_RATE:
                scores[c.id] = round(rng.uniform(cfg.threshold, 1.0), 2)
        out[doc.id] = scores
    return out


async def _execute(
    task: _Task,
    cfg: RunConfig,
    client,
    counter: Counter,
    tpm: Bucket,
    rpm: Bucket,
    sem: asyncio.Semaphore,
    usage: Usage,
    cache_writes: dict[str, dict],
) -> None:
    valid_ids = {c.id for c in task.chunk}
    user = build_user(task.docs)
    max_out = cfg.max_output_tokens or estimate_output_tokens(
        len(task.docs), len(task.chunk)
    ) * 3
    est_tokens = counter(task.system) + counter(user) + max_out

    if cfg.dry_run:
        scores = _fake_scores(task, cfg)
        for doc, key in zip(task.docs, task.keys):
            cache_writes[key] = {"scores": scores.get(doc.id, {})}
        usage.calls += 1
        usage.input_tokens += est_tokens - max_out
        return

    body = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": task.system},
            {"role": "user", "content": user},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "scores", "strict": True, "schema": RESPONSE_SCHEMA},
        },
        "max_completion_tokens": max_out,
    }
    if cfg.reasoning_effort:
        body["reasoning_effort"] = cfg.reasoning_effort

    delay = 2.0
    for attempt in range(cfg.max_retries + 1):
        await asyncio.gather(tpm.acquire(est_tokens), rpm.acquire(1))
        async with sem:
            try:
                resp = await client.chat.completions.create(**body)
            except Exception as exc:  # transport, 429, 5xx
                if attempt == cfg.max_retries:
                    usage.failures += 1
                    usage.errors.append(f"{type(exc).__name__}: {exc}"[:200])
                    return
                usage.retries += 1
                await asyncio.sleep(delay + random.random())
                delay = min(delay * 2, 60.0)
                continue

        u = getattr(resp, "usage", None)
        if u is not None:
            usage.input_tokens += getattr(u, "prompt_tokens", 0) or 0
            usage.output_tokens += getattr(u, "completion_tokens", 0) or 0
            details = getattr(u, "prompt_tokens_details", None)
            usage.cached_tokens += getattr(details, "cached_tokens", 0) or 0

        content = resp.choices[0].message.content
        if not content:
            reason = resp.choices[0].finish_reason
            if reason == "length" and attempt < cfg.max_retries:
                usage.retries += 1
                body["max_completion_tokens"] = min(int(max_out * 2), 32_000)
                max_out = body["max_completion_tokens"]
                continue
            usage.failures += 1
            usage.errors.append(f"empty content (finish_reason={reason})")
            return

        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            usage.failures += 1
            usage.errors.append(f"json_decode: {exc}"[:200])
            return

        scores = parse_response(payload, task.docs, valid_ids, cfg.threshold)
        missing = [d.id for d in task.docs if d.id not in scores]
        if missing and attempt < cfg.max_retries:
            usage.retries += 1
            continue  # model skipped documents; ask again rather than cache a wrong empty
        for doc, key in zip(task.docs, task.keys):
            if doc.id in scores:
                cache_writes[key] = {"scores": scores[doc.id]}
        if missing:
            usage.failures += 1
            usage.errors.append(f"missing {len(missing)} doc(s) in response")
        usage.calls += 1
        return


async def run_sync(
    cfg: RunConfig, classifiers: list[Classifier], documents: list[Document], cache: Cache
) -> Usage:
    tasks, n_hits = _build_tasks(cfg, classifiers, documents, cache)
    total_pairs = len(documents) * len(chunk_classifiers(classifiers, cfg.classifiers_per_call))
    print(
        f"[run] {total_pairs:,} (doc, chunk) pairs | {n_hits:,} cached | "
        f"{len(tasks):,} requests to send"
    )
    if not tasks:
        return Usage()

    spec = cfg.spec()
    counter = Counter(cfg.model, cfg.chars_per_token)
    usage = Usage()
    tpm, rpm = Bucket(spec.tpm), Bucket(spec.rpm)
    sem = asyncio.Semaphore(cfg.concurrency)
    cache_writes: dict[str, dict] = {}

    client = None
    if not cfg.dry_run:
        from openai import AsyncOpenAI

        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("OPENAI_API_KEY is not set (put it in .env or the environment)")
        client = AsyncOpenAI(max_retries=0)  # we do our own backoff

    try:
        from tqdm import tqdm

        bar = tqdm(total=len(tasks), desc="scoring", unit="req")
    except ImportError:
        bar = None

    started = time.monotonic()

    async def worker(task: _Task) -> None:
        await _execute(task, cfg, client, counter, tpm, rpm, sem, usage, cache_writes)
        if bar:
            bar.update(1)
        if len(cache_writes) >= 2000:
            cache.set_many(dict(cache_writes))
            cache_writes.clear()

    # Bound in-flight coroutines so a million-task plan doesn't blow up memory.
    window = max(cfg.concurrency * 4, 64)
    pending: set[asyncio.Task] = set()
    for task in tasks:
        pending.add(asyncio.create_task(worker(task)))
        if len(pending) >= window:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
    if pending:
        await asyncio.wait(pending)

    cache.set_many(cache_writes)
    if bar:
        bar.close()
    if client is not None:
        await client.close()

    elapsed = time.monotonic() - started
    rate = usage.input_tokens / elapsed * 60 if elapsed else 0
    print(
        f"[run] {usage.calls:,} ok, {usage.failures:,} failed, {usage.retries:,} retries "
        f"in {elapsed / 60:,.1f}m (~{rate:,.0f} input TPM sustained)"
    )
    return usage
