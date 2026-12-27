"""Pointer confidence calibration and false-authorization diagnostics."""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]


def _wilson_95_ci(successes: int, total: int) -> Optional[List[float]]:
    if total <= 0:
        return None
    z = 1.95996
    p = float(successes) / float(total)
    denom = 1.0 + (z * z) / float(total)
    center = p + (z * z) / (2.0 * float(total))
    margin = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * float(total))) / float(total))
    return [
        round(max(0.0, (center - margin) / denom), 6),
        round(min(1.0, (center + margin) / denom), 6),
    ]


def _roc_auc(scores: Sequence[float], labels: Sequence[bool]) -> Optional[float]:
    """Computes exact rank-based AUROC with tie averaging, or None if single-class."""
    pairs = [(float(s), bool(y)) for s, y in zip(scores, labels) if math.isfinite(float(s))]
    pos = sum(1 for _, y in pairs if y)
    neg = len(pairs) - pos
    if pos == 0 or neg == 0:
        return None
    pairs.sort(key=lambda item: item[0])
    rank_sum_pos = 0.0
    idx = 0
    n = len(pairs)
    while idx < n:
        end = idx + 1
        while end < n and pairs[end][0] == pairs[idx][0]:
            end += 1
        avg_rank = 0.5 * ((idx + 1) + end)
        for k in range(idx, end):
            if pairs[k][1]:
                rank_sum_pos += avg_rank
        idx = end
    auc = (rank_sum_pos - pos * (pos + 1) / 2.0) / float(pos * neg)
    return round(float(max(0.0, min(1.0, auc))), 6)


def _ece_and_brier(scores: Sequence[float], labels: Sequence[bool], *, num_bins: int = 10) -> tuple[float, float]:
    """Computes Expected Calibration Error and Brier score over [0, 1] probabilities."""
    pairs = [(max(0.0, min(1.0, float(s))), 1.0 if y else 0.0) for s, y in zip(scores, labels) if math.isfinite(float(s))]
    if not pairs:
        return 0.0, 0.0
    n = float(len(pairs))
    brier = sum((p - y) ** 2 for p, y in pairs) / n
    ece = 0.0
    bins = max(1, int(num_bins))
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        bucket = [
            (p, y)
            for p, y in pairs
            if (lo <= p <= hi if b == bins - 1 else lo <= p < hi)
        ]
        if not bucket:
            continue
        conf = sum(p for p, _ in bucket) / len(bucket)
        acc = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(acc - conf)
    return round(float(ece), 6), round(float(brier), 6)


def evaluate_pointer_calibration(
    records: Iterable[Dict[str, Any]],
    *,
    score_key: str = "peak_probability",
    hit_key: str = "hit",
    threshold: float = 0.75,
    num_bins: int = 10,
) -> Dict[str, Any]:
    """Summarize separation, calibration error, and gate false-authorization rate.

    Args:
        records: Evaluation items containing a boolean hit field and score field.
        score_key: Probability/certainty key in [0, 1] to evaluate.
        hit_key: Boolean correctness key (`True` = safe/accurate target).
        threshold: Capability gate threshold in [0, 1] (default: 0.75).
        num_bins: Number of uniform calibration bins in [0, 1].
    """
    if isinstance(threshold, bool) or not math.isfinite(float(threshold)) or not (0.0 <= float(threshold) <= 1.0):
        raise ValueError("threshold must be finite and within [0, 1]")
    if isinstance(num_bins, bool) or not isinstance(num_bins, int) or num_bins < 1:
        raise ValueError("num_bins must be an integer >= 1")
    thresh = float(threshold)

    bool_types = (bool, np.bool_) if np is not None else (bool,)
    scores: List[float] = []
    labels: List[bool] = []
    skipped_records = 0
    for rec in records:
        if not isinstance(rec, dict) or hit_key not in rec or score_key not in rec:
            skipped_records += 1
            continue
        raw_score = rec.get(score_key)
        raw_hit = rec.get(hit_key)
        if raw_score is None or isinstance(raw_score, bool_types) or not isinstance(raw_hit, bool_types):
            skipped_records += 1
            continue
        try:
            val = float(raw_score)
        except (TypeError, ValueError):
            skipped_records += 1
            continue
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            skipped_records += 1
            continue
        scores.append(val)
        labels.append(bool(raw_hit))

    if not scores:
        raise ValueError(f"No valid calibration records with finite {score_key!r} and bool {hit_key!r}")

    hits = [s for s, y in zip(scores, labels) if y]
    misses = [s for s, y in zip(scores, labels) if not y]
    hit_pass = sum(1 for s in hits if s >= thresh)
    miss_pass = sum(1 for s in misses if s >= thresh)
    ece, brier = _ece_and_brier(scores, labels, num_bins=num_bins)
    true_pass_rate = round(hit_pass / len(hits), 6) if hits else None
    false_auth_rate = round(miss_pass / len(misses), 6) if misses else None

    return {
        "score_key": score_key,
        "hit_key": hit_key,
        "threshold": thresh,
        "total": len(scores),
        "skipped_records": skipped_records,
        "hits": len(hits),
        "misses": len(misses),
        "auroc": _roc_auc(scores, labels),
        "ece": ece,
        "brier": brier,
        "true_pass_rate": true_pass_rate,
        "true_pass_rate_wilson_95_ci": _wilson_95_ci(hit_pass, len(hits)),
        "false_authorization_rate": false_auth_rate,
        "false_authorization_rate_wilson_95_ci": _wilson_95_ci(miss_pass, len(misses)),
        "hit_mean": round(sum(hits) / len(hits), 6) if hits else None,
        "hit_min": round(min(hits), 6) if hits else None,
        "miss_mean": round(sum(misses) / len(misses), 6) if misses else None,
        "miss_max": round(max(misses), 6) if misses else None,
    }


__all__ = ["evaluate_pointer_calibration"]
