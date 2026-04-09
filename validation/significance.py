"""
Statistical significance tests for backtest results.

Tests:
1. t-test: Is mean return significantly > 0?
2. Bootstrap CI: 95% confidence interval on Sharpe ratio
3. SQN: Van Tharp's System Quality Number
4. Deflated Sharpe Ratio: Adjusts for multiple testing
5. Minimum Backtest Length: Enough data for significance?
"""

from __future__ import annotations
import numpy as np
from scipy import stats
from backtester.strategies.base import BacktestResult


def run_significance_tests(result: BacktestResult, n_strategies_tested: int = 6) -> dict:
    """
    Run all statistical significance tests.

    Args:
        result: BacktestResult with trades
        n_strategies_tested: how many strategies were tested (for deflated Sharpe)

    Returns dict with all test results.
    """
    trades = result.trades
    metrics = result.metrics or {}

    if not trades or len(trades) < 10:
        return _not_enough_data()

    pnls = np.array([t.pnl for t in trades])
    r_multiples = np.array([t.r_multiple for t in trades])
    n = len(pnls)

    results = {}

    # 1. t-test: mean PnL > 0?
    t_stat, p_value_two = stats.ttest_1samp(pnls, 0)
    p_value = p_value_two / 2  # one-tailed (we care if > 0)
    results["t_test"] = {
        "t_statistic": round(float(t_stat), 4),
        "p_value": round(float(p_value), 6),
        "significant_at_05": p_value < 0.05,
        "significant_at_01": p_value < 0.01,
        "interpretation": "SIGNIFICANT" if p_value < 0.05 else "NOT SIGNIFICANT",
    }

    # 2. Bootstrap CI on Sharpe ratio
    sharpe = metrics.get("sharpe_ratio", 0)
    bootstrap_sharpes = []
    rng = np.random.default_rng(42)
    for _ in range(5000):
        sample = rng.choice(pnls, size=n, replace=True)
        if np.std(sample) > 0:
            bootstrap_sharpes.append(np.mean(sample) / np.std(sample) * np.sqrt(252))

    if bootstrap_sharpes:
        ci_low = np.percentile(bootstrap_sharpes, 2.5)
        ci_high = np.percentile(bootstrap_sharpes, 97.5)
        results["bootstrap_sharpe"] = {
            "observed_sharpe": round(sharpe, 4),
            "ci_95_low": round(float(ci_low), 4),
            "ci_95_high": round(float(ci_high), 4),
            "ci_includes_zero": ci_low <= 0,
            "interpretation": "ROBUST" if ci_low > 0 else "UNCERTAIN",
        }
    else:
        results["bootstrap_sharpe"] = {"interpretation": "INSUFFICIENT_DATA"}

    # 3. SQN (System Quality Number)
    if np.std(r_multiples) > 0:
        sqn = np.mean(r_multiples) / np.std(r_multiples) * np.sqrt(min(n, 100))
        sqn_interp = (
            "EXCELLENT" if sqn >= 3.0 else
            "GOOD" if sqn >= 2.0 else
            "AVERAGE" if sqn >= 1.5 else
            "POOR" if sqn >= 1.0 else
            "BAD"
        )
    else:
        sqn = 0
        sqn_interp = "BAD"

    results["sqn"] = {
        "value": round(float(sqn), 4),
        "n_trades": n,
        "interpretation": sqn_interp,
        "thresholds": {"excellent": 3.0, "good": 2.0, "average": 1.5, "poor": 1.0},
    }

    # 4. Deflated Sharpe Ratio (adjusts for multiple testing)
    # DSR = P(SR > 0 | SR*, T, N_tests)
    if sharpe > 0 and n > 1:
        # Expected max Sharpe under null hypothesis (Euler-Mascheroni + harmonic)
        euler_mascheroni = 0.5772
        expected_max_sr = np.sqrt(2 * np.log(n_strategies_tested)) - \
                          (euler_mascheroni + np.log(np.pi/2)) / \
                          (2 * np.sqrt(2 * np.log(max(n_strategies_tested, 2))))

        # Standard error of Sharpe
        se_sharpe = np.sqrt((1 + 0.5 * sharpe**2) / n)

        # DSR
        dsr_z = (sharpe - expected_max_sr) / se_sharpe
        dsr = float(stats.norm.cdf(dsr_z))

        results["deflated_sharpe"] = {
            "observed_sharpe": round(sharpe, 4),
            "expected_max_sharpe": round(float(expected_max_sr), 4),
            "deflated_sharpe_ratio": round(dsr, 4),
            "n_strategies_tested": n_strategies_tested,
            "significant": dsr > 0.95,
            "interpretation": "SURVIVES MULTIPLE TESTING" if dsr > 0.95 else "MAY BE OVERFITTED",
        }
    else:
        results["deflated_sharpe"] = {"interpretation": "NEGATIVE_SHARPE"}

    # 5. Minimum Backtest Length
    # Bailey & Lopez de Prado formula
    if sharpe > 0:
        # MinBTL = (1 + sharpe^2/4) * (z_alpha / sharpe)^2 * periods_per_year
        z_alpha = 1.96  # 95% confidence
        min_trades = int(np.ceil((1 + 0.25 * sharpe**2) * (z_alpha / sharpe)**2))
        results["min_backtest_length"] = {
            "min_trades_needed": min_trades,
            "actual_trades": n,
            "sufficient": n >= min_trades,
            "interpretation": "SUFFICIENT DATA" if n >= min_trades else f"NEED {min_trades - n} MORE TRADES",
        }
    else:
        results["min_backtest_length"] = {
            "interpretation": "NEGATIVE_SHARPE",
            "actual_trades": n,
        }

    # Overall verdict
    sig_count = sum([
        results["t_test"]["significant_at_05"],
        results.get("bootstrap_sharpe", {}).get("interpretation") == "ROBUST",
        sqn >= 2.0,
        results.get("deflated_sharpe", {}).get("significant", False),
        results.get("min_backtest_length", {}).get("sufficient", False),
    ])

    results["overall"] = {
        "tests_passed": sig_count,
        "tests_total": 5,
        "verdict": (
            "STRONG EVIDENCE" if sig_count >= 4 else
            "MODERATE EVIDENCE" if sig_count >= 3 else
            "WEAK EVIDENCE" if sig_count >= 2 else
            "INSUFFICIENT EVIDENCE"
        ),
    }

    return results


def _not_enough_data() -> dict:
    return {
        "t_test": {"interpretation": "INSUFFICIENT_DATA"},
        "bootstrap_sharpe": {"interpretation": "INSUFFICIENT_DATA"},
        "sqn": {"interpretation": "INSUFFICIENT_DATA"},
        "deflated_sharpe": {"interpretation": "INSUFFICIENT_DATA"},
        "min_backtest_length": {"interpretation": "INSUFFICIENT_DATA"},
        "overall": {"tests_passed": 0, "tests_total": 5, "verdict": "INSUFFICIENT DATA"},
    }
