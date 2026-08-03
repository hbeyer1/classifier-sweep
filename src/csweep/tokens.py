"""Token counting.

Uses tiktoken when installed; otherwise falls back to a chars/token ratio.
The ratio matters for estimates, not for correctness — calibrate it against a
real run with `csweep calibrate` if you want the projection to be tight.
"""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=8)
def _encoder(model: str):
    try:
        import tiktoken
    except ImportError:
        return None
    try:
        return tiktoken.encoding_for_model(model)
    except Exception:
        try:
            return tiktoken.get_encoding("o200k_base")
        except Exception:
            return None


class Counter:
    """Callable token counter with a stated method, so reports can say which."""

    def __init__(self, model: str, chars_per_token: float = 4.0):
        self._enc = _encoder(model)
        self._cpt = chars_per_token
        self.method = "tiktoken" if self._enc is not None else f"chars/{chars_per_token:g}"

    def __call__(self, text: str) -> int:
        if self._enc is not None:
            return len(self._enc.encode(text))
        return max(1, int(len(text) / self._cpt))

    def batch(self, texts) -> list[int]:
        return [self(t) for t in texts]
