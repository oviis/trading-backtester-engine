"""Composite scoring system: rank strategies 0-100 with grades."""

from __future__ import annotations
from backtester.config import SCORE_WEIGHTS, SCORE_RANGES, TARGETS


def score_metrics(metrics: dict) -> dict:
    """
    Compute composite score from metrics.

    Returns:
        {"composite": float (0-100), "grade": str, "component_scores": dict,
         "targets_met": dict}
    """
    component_scores = {}
    total = 0.0

    for metric, weight in SCORE_WEIGHTS.items():
        raw = metrics.get(metric, 0)
        if raw is None:
            raw = 0

        lo, hi = SCORE_RANGES.get(metric, (0, 1))

        if lo < hi:  # higher is better
            normalized = max(0, min(1, (raw - lo) / (hi - lo)))
        else:  # inverted: lower is better (e.g., drawdown)
            normalized = max(0, min(1, (lo - raw) / (lo - hi)))

        weighted = normalized * weight
        component_scores[metric] = round(weighted * 100, 2)
        total += weighted

    composite = round(total * 100, 1)
    grade = _grade(composite)

    # Check targets
    targets_met = {
        "max_drawdown_under_15": metrics.get("max_drawdown_pct", 100) < TARGETS["max_drawdown_pct"],
        "profit_factor_over_1_8": metrics.get("profit_factor", 0) > TARGETS["profit_factor"],
        "expectancy_r_over_0_5": metrics.get("expectancy_r", 0) > TARGETS["expectancy_r"],
        "trades_over_100": metrics.get("total_trades", 0) > TARGETS["total_trades"],
    }
    targets_met["all_passed"] = all(targets_met.values())

    return {
        "composite": composite,
        "grade": grade,
        "component_scores": component_scores,
        "targets_met": targets_met,
    }


def _grade(score: float) -> str:
    if score >= 80:
        return "A+"
    if score >= 65:
        return "A"
    if score >= 50:
        return "B"
    if score >= 35:
        return "C"
    return "X"
