"""Sanity checks for the backtester itself.

    python test_backtest.py

A backtest that reports a loss is only worth believing if it would have reported
a profit on a spread that genuinely mean-reverts. These tests build synthetic
prices with a known answer and check the harness recovers it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pairs.trade.backtest import backtest_pair
from pairs.core.signal import Params

NY_OPEN_UTC = "13:30:00"  # 09:30 New York
BARS = 390


def synthetic_prices(days: int, half_life: float | None, seed: int = 0) -> pd.DataFrame:
    """Two stocks whose spread has a KNOWN mean-reversion speed.

    x is a random walk. y = beta*x + spread, where spread is an AR(1) that pulls
    back toward zero at a rate set by half_life (in bars). Pass half_life=None
    for a spread that is itself a pure random walk -- no reversion at all, so
    there is nothing for any strategy to capture.
    """
    rng = np.random.default_rng(seed)
    n = days * BARS
    beta = 0.6

    x = 100 + np.cumsum(rng.normal(0, 0.05, n))

    phi = 1.0 if half_life is None else 0.5 ** (1.0 / half_life)
    spread = np.zeros(n)
    for i in range(1, n):
        spread[i] = phi * spread[i - 1] + rng.normal(0, 0.30)

    y = beta * x + spread

    # Lay the bars out on real trading sessions so the session-end logic engages.
    sessions = pd.bdate_range("2024-01-02", periods=days, tz="UTC")
    index = pd.DatetimeIndex(
        [d + pd.Timedelta(NY_OPEN_UTC) + pd.Timedelta(minutes=m) for d in sessions for m in range(BARS)]
    )
    return pd.DataFrame({"Y": y, "X": x}, index=index)


def run_case(name: str, half_life: float | None, cost_bps: float, expect_profit: bool) -> bool:
    """cost_bps is the one-way cost of TAKING, so it enters as a negative execution."""
    prices = synthetic_prices(days=120, half_life=half_life)
    p = Params(entry_exec_bps=-cost_bps, exit_exec_bps=-cost_bps)
    trades = pd.DataFrame(backtest_pair(prices, "Y", "X", p))

    if trades.empty:
        print(f"  FAIL  {name}: no trades generated at all")
        return False

    avg = trades["ret"].mean()
    win = (trades["ret"] > 0).mean()
    profitable = avg > 0
    ok = profitable == expect_profit

    print(
        f"  {'PASS' if ok else 'FAIL'}  {name}\n"
        f"        {len(trades):>4} trades | avg {avg:+.4%} | win rate {win:.1%} "
        f"| expected {'profit' if expect_profit else 'loss'}"
    )
    return ok


def main() -> None:
    print("Backtester sanity checks\n")

    results = [
        # A spread that snaps back within the hour, with no costs, must be profitable.
        # If this fails, the harness has the sign of the trade backwards.
        run_case("fast reversion (half-life 30 bars), no costs", 30, 0.0, expect_profit=True),

        # The same signal must still be profitable at a realistic cost, because the
        # reversion is large relative to the spread we pay to capture it.
        run_case("fast reversion (half-life 30 bars), 2bps/side", 30, 2.0, expect_profit=True),

        # The one that matters most. A spread with NO mean reversion offers nothing
        # to capture, so a strategy paying costs to trade it must lose. A backtester
        # that shows a profit here is lying, and every other number it prints is
        # worthless.
        run_case("NO reversion (pure random walk), 2bps/side", None, 2.0, expect_profit=False),
    ]

    # Execution is SIGNED, and the sign has to survive the round trip. A posted
    # entry is paid the spread rather than paying it, so on an identical signal it
    # must beat a taken entry by exactly the difference between the two -- no more,
    # and in particular not zero, which is what happened when the code could only
    # ever subtract a cost.
    prices = synthetic_prices(days=120, half_life=30)
    taken = pd.DataFrame(backtest_pair(prices, "Y", "X", Params(entry_exec_bps=-1.64, exit_exec_bps=-1.64)))
    posted = pd.DataFrame(backtest_pair(prices, "Y", "X", Params(entry_exec_bps=+1.50, exit_exec_bps=-1.64)))

    gain = (posted["ret"].mean() - taken["ret"].mean()) * 1e4
    ok = abs(gain - 3.14) < 0.01 and len(taken) == len(posted)
    print(
        f"\n  {'PASS' if ok else 'FAIL'}  posting the entry earns the spread instead of paying it\n"
        f"        taken {taken['ret'].mean()*1e4:+.2f} bps -> posted {posted['ret'].mean()*1e4:+.2f} bps "
        f"= {gain:+.2f} bps (expected +3.14)"
    )
    results.append(ok)

    passed = sum(results)
    print(f"\n{passed}/{len(results)} passed")
    if passed != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
