# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable, Sequence
from math import isfinite

Timing = Sequence[float] | Callable[[int], float]
ALPHAS = (0.5, 0.6, 0.7, 0.8, 0.9)


def expected_tokens(k: int, alpha: float) -> float:
    if not 0 <= k <= 16 or not 0 <= alpha <= 1:
        raise ValueError("expected K in [0, 16] and alpha in [0, 1]")
    return sum(alpha ** i for i in range(k + 1))


def estimate(k: int, t_draft_ms: float, t_verify_ms: float, t_overhead_ms: float,
             alpha: float, overlap: float = 0.0) -> dict:
    """Overlap specifies the fraction of the shorter stage hidden by the longer one."""
    if not 0 <= overlap <= 1 or any(
        not isfinite(t) or t < 0 for t in (t_draft_ms, t_verify_ms, t_overhead_ms)
    ):
        raise ValueError("invalid timing or overlap")
    serial = t_draft_ms + t_verify_ms + t_overhead_ms
    hidden = overlap * min(t_draft_ms, t_verify_ms)
    elapsed = serial - hidden
    if elapsed <= 0:
        raise ValueError("round duration must be positive")
    tokens = expected_tokens(k, alpha)
    return dict(k=k, alpha=alpha, expected_tokens=tokens, round_ms=elapsed,
                tok_s=1000 * tokens / elapsed, overlap_efficiency=hidden / serial)


def optimize(t_draft_ms: Timing, t_verify_ms: Timing, t_overhead_ms: float,
             alpha: float, overlap: float = 0.0) -> dict:
    def sample(timing, k):
        try:
            return timing(k) if callable(timing) else timing[k]
        except (KeyError, IndexError) as exc:
            raise ValueError(f"missing measurement for K={k}") from exc

    timings = [(k, sample(t_draft_ms, k), sample(t_verify_ms, k)) for k in range(17)]

    def sweep(rate):
        return [estimate(k, draft, verify, t_overhead_ms, rate, overlap)
                for k, draft, verify in timings]

    def best(rows):
        return max(rows, key=lambda row: row["tok_s"])

    rows = sweep(alpha)
    return dict(optimal_k=best(rows)["k"], best=best(rows), estimates=rows,
                sensitivity=[best(sweep(rate)) for rate in ALPHAS])
