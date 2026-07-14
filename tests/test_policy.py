"""Sanity checks for the pair-execution policy.

    python run.py test-policy

policy.py decides what to do when a pairs trade is really two orders and the
market treats them as two orders even though the signal treats them as one. It
had zero test coverage before this file, and it is about to be refactored to let
`open_pair` post one leg and take the other -- these tests exist to pin down
what it does TODAY so that refactor has a floor to stand on.

These build tiny synthetic books where the answer is arithmetic, not judgement,
in the same spirit as test_fill.py.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from pairs.exec.fill import Fill
from pairs.exec.policy import LEG_TIMEOUT_S, PairFill, Style, close_pair, open_pair

T0 = pd.Timestamp("2024-06-03 14:30:00", tz="UTC")


def quotes(rows: list[tuple[float, float, float, float, float]]) -> pd.DataFrame:
    """(seconds, bid, bid_lots, ask, ask_lots) -> a quote frame."""
    return pd.DataFrame(
        {
            "timestamp": [T0 + pd.Timedelta(seconds=s) for s, *_ in rows],
            "bid_price": [b for _, b, _, _, _ in rows],
            "bid_size": [bl for _, _, bl, _, _ in rows],
            "ask_price": [a for _, _, _, a, _ in rows],
            "ask_size": [al for _, _, _, _, al in rows],
            "bid_exchange": ["N"] * len(rows),
            "ask_exchange": ["N"] * len(rows),
        }
    )


def trades(rows: list[tuple[float, float, float, str]]) -> pd.DataFrame:
    """(seconds, price, shares, exchange) -> a trade frame."""
    return pd.DataFrame(
        {
            "timestamp": [T0 + pd.Timedelta(seconds=s) for s, *_ in rows],
            "price": [p for _, p, _, _ in rows],
            "size": [z for _, _, z, _ in rows],
            "exchange": [e for _, _, _, e in rows],
        }
    )


def check(name: str, got, want, tol: float = 1e-9) -> bool:
    ok = (abs(got - want) <= tol) if isinstance(want, float) else (got == want)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        print(f"        got {got!r}, expected {want!r}")
    return ok


def main() -> None:
    print("Execution-policy sanity checks\n")
    results = []

    # Two flat books leg1 trades near 100, leg2 near 50. Wide enough windows
    # (0..600s) that every scenario below has an honest quote to price against.
    q1_flat = quotes([(s, 100.00, 3, 100.02, 3) for s in range(0, 600, 10)])
    q2_flat = quotes([(s, 50.00, 3, 50.02, 3) for s in range(0, 600, 10)])

    # ================================================================
    # Style.TAKE: both legs cross the spread, both legs pay for it.
    # ================================================================
    pf = open_pair(
        q1_flat, trades([]), q2_flat, trades([]),
        side=1, at=T0 + pd.Timedelta(seconds=5),
        qty1=100, qty2=100, style=Style.TAKE,
    )
    results.append(check("TAKE: both legs fill", pf.ok, True))
    results.append(check("TAKE: reason is 'taken'", pf.reason, "taken"))
    results.append(check("TAKE: leg1 (buy) pays the offer", pf.leg1.price, 100.02))
    results.append(check("TAKE: leg2 (sell) receives the bid", pf.leg2.price, 50.00))
    results.append(check("TAKE: leg1 pays -- negative spread_captured_bps", pf.leg1.spread_captured_bps < 0, True))
    results.append(check("TAKE: leg2 pays -- negative spread_captured_bps", pf.leg2.spread_captured_bps < 0, True))

    # ================================================================
    # Style.POST, both legs fill inside the leg timeout of each other:
    # a clean "posted" pair, paid on both legs.
    # ================================================================
    # bid_size=0 lots so leg1 (a BUY posted at the bid) has nothing queued ahead
    # of it: the first qualifying print fills it outright.
    q1_thin_bid = quotes([(s, 100.00, 0, 100.02, 3) for s in range(0, 600, 10)])
    t1_fast = trades([(5, 100.00, 100, "N")])   # fills leg1 at t=5s

    # ask_size=0 lots: same trick for leg2, a SELL posted at the ask.
    q2_thin_ask = quotes([(s, 50.00, 3, 50.02, 0) for s in range(0, 600, 10)])
    t2_fast = trades([(10, 50.02, 100, "N")])   # fills leg2 at t=10s

    pf = open_pair(
        q1_thin_bid, t1_fast, q2_thin_ask, t2_fast,
        side=1, at=T0,
        qty1=100, qty2=100, style=Style.POST,
    )
    results.append(check("POST both-fill: ok", pf.ok, True))
    results.append(check("POST both-fill: reason is 'posted'", pf.reason, "posted"))
    results.append(check("POST both-fill: not chased", pf.chased, False))
    results.append(check("POST both-fill: leg1 filled at 5s", pf.leg1.seconds, 5.0))
    results.append(check("POST both-fill: leg2 filled at 10s", pf.leg2.seconds, 10.0))
    results.append(check("POST both-fill: leg1 filled at OUR bid", pf.leg1.price, 100.00))
    results.append(check("POST both-fill: leg2 filled at OUR ask", pf.leg2.price, 50.02))
    results.append(check("POST both-fill: paid the spread -- cost_bps is POSITIVE", pf.cost_bps > 0, True))

    # ================================================================
    # LEG_TIMEOUT_S: the clock starts at the FIRST leg's fill, not at order
    # entry. leg1 fills fast (t=5s). leg2 also fills via post(), but well
    # past t_first(5) + LEG_TIMEOUT_S -- the deadline computed below. That
    # late fill must be DISCARDED, not booked as a clean passive fill, and
    # replaced by a take() at the deadline. This is the 46%-of-round-trips
    # bug: both legs used to keep the full 300s entry timeout and a late
    # fill would have been booked as "posted", earning the passive spread.
    # ================================================================
    # ask_size=1 lot (100 shares) queued ahead of leg2 this time, so it takes
    # more volume, and longer, to clear. leg1 fills at t=5s, so the deadline is
    # 5 + LEG_TIMEOUT_S; place the clearing print comfortably past it.
    deadline = 5.0 + LEG_TIMEOUT_S
    late_fill_s = deadline + 65.0
    assert late_fill_s < 600, "late fill must land inside the synthetic book's time range"
    q2_slow_ask = quotes([(s, 50.00, 3, 50.02, 1) for s in range(0, 600, 10)])
    t2_slow = trades([(late_fill_s, 50.02, 200, "N")])  # 100 ahead + 100 ours = 200

    pf = open_pair(
        q1_thin_bid, t1_fast, q2_slow_ask, t2_slow,
        side=1, at=T0,
        qty1=100, qty2=100, style=Style.POST,
    )
    results.append(check("late leg: leg1 still posted, unaffected", pf.leg1.seconds, 5.0))
    results.append(check("late leg: reason is 'legged_chased'", pf.reason, "legged_chased"))
    results.append(check("late leg: chased is True", pf.chased, True))
    results.append(check("late leg: pair still ends up hedged (ok)", pf.ok, True))
    # The late post() fill (at late_fill_s, well past the deadline) must be gone.
    # What replaces it is a take(), and take() always reports seconds=0.0 --
    # proof the stale fill was thrown away rather than kept because it
    # eventually "came back".
    results.append(check("late leg: the late post fill was discarded", pf.leg2.seconds, 0.0))
    # leg2 is a SELL (side=+1 buys leg1, sells leg2); take() on a SELL hits the
    # bid, same as it would in the plain TAKE case above.
    results.append(check("late leg: chased leg2 hits the bid (taken)", pf.leg2.price, 50.00))

    # ================================================================
    # Neither leg fills at all -> missed_both, ok == False.
    # ================================================================
    pf = open_pair(
        q1_flat, trades([]), q2_flat, trades([]),
        side=1, at=T0,
        qty1=100, qty2=100, style=Style.POST,
    )
    results.append(check("missed_both: ok is False", pf.ok, False))
    results.append(check("missed_both: reason is 'missed_both'", pf.reason, "missed_both"))

    # ================================================================
    # Style.POST_STRICT: abandon a half-filled pair instead of chasing.
    # Reuse the exact "late leg" setup above -- one leg posted cleanly,
    # the other only clears the queue too late -- but under the strict
    # control this must NOT chase.
    # ================================================================
    pf = open_pair(
        q1_thin_bid, t1_fast, q2_slow_ask, t2_slow,
        side=1, at=T0,
        qty1=100, qty2=100, style=Style.POST_STRICT,
    )
    results.append(check("POST_STRICT: does not chase", pf.chased, False))
    results.append(check("POST_STRICT: ok is False", pf.ok, False))
    results.append(check("POST_STRICT: reason is 'missed_one_leg'", pf.reason, "missed_one_leg"))

    # ================================================================
    # PairFill.cost_bps: notional-weighting across two legs of unequal
    # price and quantity, and NaN when the pair did not come together.
    # ================================================================
    # leg1: BUY, filled 100.00 against a mid of 100.01 -- paid, small edge.
    leg1 = Fill(filled=True, price=100.00, mid_at_post=100.01, side_sign=1)
    # leg2: SELL, filled 50.02 against a mid of 50.01 -- paid, different edge,
    # and a different price/qty so the two legs' notionals are unequal too.
    leg2 = Fill(filled=True, price=50.02, mid_at_post=50.01, side_sign=-1)
    qty1, qty2 = 100.0, 50.0

    v1 = abs(leg1.price * qty1)
    v2 = abs(leg2.price * qty2)
    gross = v1 + v2
    expected = (
        leg1.spread_captured_bps * v1 / gross
        + leg2.spread_captured_bps * v2 / gross
    )
    pf_weighted = PairFill(ok=True, leg1=leg1, leg2=leg2, _q1=qty1, _q2=qty2)
    results.append(check("cost_bps: unequal legs notional-weight correctly", pf_weighted.cost_bps, expected))

    pf_failed = PairFill(ok=False, leg1=leg1, leg2=leg2, _q1=qty1, _q2=qty2)
    results.append(check("cost_bps: NaN when ok is False", math.isnan(pf_failed.cost_bps), True))

    # ================================================================
    # close_pair always TAKES both legs -- exiting is urgent. There is no
    # `trades` argument to close_pair at all, which is itself the proof:
    # a queue-based post() fill is not even reachable from this function.
    # ================================================================
    pf = close_pair(q1_flat, q2_flat, side=1, at=T0 + pd.Timedelta(seconds=5), qty1=100, qty2=100)
    results.append(check("close_pair: ok", pf.ok, True))
    results.append(check("close_pair: reason is 'taken'", pf.reason, "taken"))
    # side=+1 was opened by buying leg1 / selling leg2, so closing reverses it:
    # sell leg1 (hits the bid), buy leg2 (lifts the offer).
    results.append(check("close_pair: leg1 SELLS at the bid", pf.leg1.price, 100.00))
    results.append(check("close_pair: leg2 BUYS at the offer", pf.leg2.price, 50.02))
    results.append(check("close_pair: leg1 fills instantly (taken, not queued)", pf.leg1.seconds, 0.0))
    results.append(check("close_pair: leg2 fills instantly (taken, not queued)", pf.leg2.seconds, 0.0))

    passed = sum(results)
    print(f"\n{passed}/{len(results)} passed")
    if passed != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
