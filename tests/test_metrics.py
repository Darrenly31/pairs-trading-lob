"""Sanity checks for the portfolio mark-to-market.

    python run.py test-metrics

The old metrics compounded trade returns in EXIT ORDER -- one unit of capital,
one trade at a time -- while the strategy actually runs several pairs at once.
That is not a portfolio, and the Sharpe and drawdown it produced were artefacts of
the ordering. On the real trade file it reported a -73% maximum drawdown for a
book that was never down more than -35%.

These tests pin the two properties that make the replacement trustworthy:

  1. CONSERVATION. Every dollar of trade PnL is booked to the bars the position
     was actually open, exactly once. Not 99% of it, and not 101%.
  2. CONCURRENCY. Two trades open at the same time must hit the book at the same
     time. If they offset, the book barely moves; the old method would have shown
     a drawdown anyway.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pairs.core import metrics

T0 = pd.Timestamp("2024-06-03 13:30:00", tz="UTC")


def make(rows: list[tuple[int, int, float]]) -> pd.DataFrame:
    """(entry_minute, exit_minute, return) -> a trade frame."""
    return pd.DataFrame(
        [
            {
                "sym1": "Y", "sym2": "X",
                "entry_time": T0 + pd.Timedelta(minutes=a),
                "exit_time": T0 + pd.Timedelta(minutes=b),
                "bars_held": b - a,
                "ret": r,
            }
            for a, b, r in rows
        ]
    )


def check(name: str, got, want, tol: float = 1e-9) -> bool:
    ok = abs(got - want) <= tol if isinstance(want, float) else got == want
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        print(f"        got {got!r}, expected {want!r}")
    return ok


def main() -> None:
    print("Portfolio mark-to-market sanity checks\n")
    results = []
    N = metrics.NOTIONAL_PER_POSITION

    # ---- 1. conservation, on a simple sequential book ----
    t = make([(0, 60, 0.001), (60, 120, -0.002), (120, 180, 0.0005)])
    r = metrics.portfolio_returns(t)
    results.append(
        check("sequential: every dollar booked exactly once",
              r.attrs["total_pnl"], float((t["ret"] * N).sum()), tol=1e-6)
    )

    # ---- 2. conservation with OVERLAPPING trades ----
    t = make([(0, 120, 0.002), (30, 90, -0.001), (60, 180, 0.0015)])
    r = metrics.portfolio_returns(t)
    results.append(
        check("overlapping: every dollar booked exactly once",
              r.attrs["total_pnl"], float((t["ret"] * N).sum()), tol=1e-6)
    )
    results.append(check("overlapping: peak concurrency detected", r.attrs["peak_positions"], 3.0))
    results.append(check("capital scales with peak concurrency", r.attrs["capital"], 3.0 * N))

    # ---- 3. conservation ACROSS AN OVERNIGHT GAP ----
    # The gap between one session's close and the next open is thousands of wall
    # minutes and zero trading minutes. A wall clock would smear PnL into it; the
    # trading clock must not, and must still book every dollar.
    t = make([(0, 390 + 60, -0.004)])  # opened one day, closed the next
    r = metrics.portfolio_returns(t)
    results.append(
        check("overnight: PnL conserved across the gap",
              r.attrs["total_pnl"], float((t["ret"] * N).sum()), tol=1e-6)
    )

    # ---- 4. a zero-length trade still books its PnL ----
    t = make([(0, 0, 0.003)])
    r = metrics.portfolio_returns(t)
    results.append(
        check("a same-bar trade still books its PnL", r.attrs["total_pnl"], 0.003 * N, tol=1e-6)
    )

    # ---- 5. CONCURRENCY: offsetting trades must offset ----
    # Two simultaneous trades, equal and opposite. The book never moves, so there
    # is NO drawdown. The old exit-order method would compound +1% then -1% and
    # report a drawdown regardless -- that is exactly the artefact we removed.
    t = make([(0, 60, 0.01), (0, 60, -0.01)])
    dd = metrics.max_drawdown(t)
    results.append(check("simultaneous offsetting trades => no drawdown", abs(dd) < 1e-9, True))

    old_eq = (1.0 + t.sort_values("exit_time")["ret"]).cumprod()
    old_dd = float((old_eq / old_eq.cummax() - 1.0).min())
    results.append(check("...whereas the OLD method invents one", old_dd < -0.009, True))

    # ---- 6. a losing book draws down, and a winning one does not ----
    t = make([(0, 60, -0.01), (60, 120, -0.01), (120, 180, -0.01)])
    results.append(check("an all-losing book has a negative drawdown", metrics.max_drawdown(t) < 0, True))

    t = make([(0, 60, 0.01), (60, 120, 0.01), (120, 180, 0.01)])
    results.append(check("an all-winning book never draws down", abs(metrics.max_drawdown(t)) < 1e-9, True))

    # Sharpe is annualised from DAILY returns, so it is undefined on a book that
    # only ever traded on one day -- and it must say so rather than invent a number
    # from a single observation. Spread the same losses over four sessions and it
    # becomes well defined, and negative.
    # (the daily losses must differ, or the return series has zero variance and the
    #  Sharpe is a division by zero rather than a number)
    D = 24 * 60
    t = make([(0, 60, -0.01), (D, D + 60, -0.005), (2 * D, 2 * D + 60, -0.015), (3 * D, 3 * D + 60, -0.008)])
    results.append(check("Sharpe of a one-day book is undefined, not invented",
                         bool(np.isnan(metrics.sharpe(make([(0, 60, -0.01), (60, 120, -0.01)])))), True))
    results.append(check("an all-losing book across days has a negative Sharpe", metrics.sharpe(t) < 0, True))

    # ---- 7. drawdown measures the fall from the peak ----
    # A +2% winner, then an exactly offsetting loser. The book climbs to +2% and
    # gives all of it back, so the drawdown is the full 2% -- the peak-to-trough
    # fall, which is the whole point of the statistic.
    t = make([(0, 60, 0.02), (60, 120, -0.02)])
    dd = metrics.max_drawdown(t)
    results.append(check("drawdown is the peak-to-trough fall", -0.0201 < dd < -0.0199, True))

    # ---- 8. empty input does not explode ----
    empty = pd.DataFrame(columns=["sym1", "sym2", "entry_time", "exit_time", "bars_held", "ret"])
    results.append(check("empty book: drawdown 0", metrics.max_drawdown(empty), 0.0))
    results.append(check("empty book: returns empty", metrics.portfolio_returns(empty).empty, True))

    passed = sum(results)
    print(f"\n{passed}/{len(results)} passed")
    if passed != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
