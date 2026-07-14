"""Sanity checks for the fill model.

    python run.py test-fill

A fill model is a machine for producing optimistic numbers. Every simplification
in it -- consolidated queue instead of per-venue, no hidden liquidity, no market
impact -- pushes the same way: toward filling more easily than reality allows. So
it has to be checked against cases where the right answer is known by construction,
or it will quietly hand back a strategy that only works on paper.

These build tiny synthetic books where the answer is arithmetic, not judgement.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pairs.exec.fill import OFF_EXCHANGE, SHARES_PER_LOT, Side, post, take

T0 = pd.Timestamp("2024-06-03 14:30:00", tz="UTC")


def quotes(rows: list[tuple[float, float, float, float, float]], bid_exch: str = "N", ask_exch: str = "N") -> pd.DataFrame:
    """(seconds, bid, bid_lots, ask, ask_lots) -> a quote frame.

    `bid_exch` / `ask_exch` default to "N" everywhere, matching every quote frame
    built before venue-awareness existed -- so every call site that does not pass
    them is unchanged, byte for byte.
    """
    return pd.DataFrame(
        {
            "timestamp": [T0 + pd.Timedelta(seconds=s) for s, *_ in rows],
            "bid_price": [b for _, b, _, _, _ in rows],
            "bid_size": [bl for _, _, bl, _, _ in rows],
            "ask_price": [a for _, _, _, a, _ in rows],
            "ask_size": [al for _, _, _, _, al in rows],
            "bid_exchange": [bid_exch] * len(rows),
            "ask_exchange": [ask_exch] * len(rows),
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
    print("Fill-model sanity checks\n")
    results = []

    # A flat book: bid 100.00 (3 lots = 300 shares), ask 100.02. Mid = 100.01.
    book = quotes([(s, 100.00, 3, 100.02, 3) for s in range(0, 600, 10)])

    # ---- taking always fills, and always pays exactly the half-spread ----
    f = take(book, Side.BUY, T0 + pd.Timedelta(seconds=5))
    results.append(check("take BUY fills", f.filled, True))
    results.append(check("take BUY pays the offer", f.price, 100.02))
    # half-spread = 0.01 on a 100.01 mid = 0.9999 bps, and we PAID it, so negative.
    results.append(check("take BUY captures a NEGATIVE spread", f.spread_captured_bps < 0, True))
    results.append(
        check("take BUY cost == half-spread in bps", f.spread_captured_bps, -0.01 / 100.01 * 1e4, tol=1e-6)
    )

    # ---- the queue must be drained before we fill ----
    # 300 shares rest ahead of us at 100.00 and we want 100, so 400 shares have to
    # sell into the bid before we are done. Sellers hit it for 150, 150, 100:
    # cumulative 150, 300, 400. We fill on the THIRD print and not before.
    t = trades([(20, 100.00, 150, "N"), (30, 100.00, 150, "N"), (40, 100.00, 100, "N")])
    f = post(book, t, Side.BUY, T0, timeout_s=300, shares=100)
    results.append(check("post BUY fills once the queue clears", f.filled, True))
    results.append(check("post BUY fills at OUR limit, not the offer", f.price, 100.00))
    results.append(check("queue ahead was 300 shares", f.queue_ahead, 3 * SHARES_PER_LOT))
    results.append(check("filled on the THIRD print (t=40s), not the first", f.seconds, 40.0))
    results.append(check("post BUY captures a POSITIVE spread", f.spread_captured_bps > 0, True))

    # ---- not enough volume to clear the queue: no fill ----
    t = trades([(20, 100.00, 100, "N"), (30, 100.00, 100, "N")])  # only 200 of the 300
    f = post(book, t, Side.BUY, T0, timeout_s=300)
    results.append(check("post BUY does NOT fill on a half-drained queue", f.filled, False))

    # ---- OUR OWN SIZE has to trade too, not just the queue in front of us ----
    # 300 ahead of us, and we want 500 shares. A print of exactly 300 reaches the
    # front of the line but fills us with nothing. We need 300 + 500 = 800 to go
    # through. Filling on the 300 would be free optimism that grows with our size.
    f = post(book, trades([(20, 100.00, 300, "N")]), Side.BUY, T0, timeout_s=300, shares=500)
    results.append(check("clearing the queue alone does NOT fill our 500 shares", f.filled, False))

    f = post(book, trades([(20, 100.00, 700, "N")]), Side.BUY, T0, timeout_s=300, shares=500)
    results.append(check("...nor does 700 (we need 300 ahead + 500 ours)", f.filled, False))

    f = post(book, trades([(20, 100.00, 800, "N")]), Side.BUY, T0, timeout_s=300, shares=500)
    results.append(check("...but 800 does", f.filled, True))

    # ---- THE ONE THAT MATTERS: off-exchange prints cannot fill us ----
    # Same volume, but every print is on FINRA's TRF ('D'): dark, internalised,
    # never touched the lit book. It must not drain our queue. Around half of all
    # real prints carry this code, so getting it wrong makes fills look twice as
    # easy as they are.
    t = trades([(20, 100.00, 500, "D"), (30, 100.00, 500, "D")])
    f = post(book, t, Side.BUY, T0, timeout_s=300)
    results.append(check("off-exchange (D) prints do NOT fill a resting bid", f.filled, False))
    results.append(check("'D' is treated as off-exchange", "D" in OFF_EXCHANGE, True))

    # ...and the identical volume ON an exchange does fill us.
    t = trades([(20, 100.00, 500, "N")])
    f = post(book, t, Side.BUY, T0, timeout_s=300)
    results.append(check("the same volume ON-exchange DOES fill us", f.filled, True))

    # ---- a buyer lifting the offer does not fill our bid ----
    t = trades([(20, 100.02, 900, "N"), (30, 100.02, 900, "N")])
    f = post(book, t, Side.BUY, T0, timeout_s=300)
    results.append(check("prints at the OFFER do not fill our BID", f.filled, False))

    # ---- the mirror case: a resting ask is filled by buyers ----
    t = trades([(20, 100.02, 500, "N")])
    f = post(book, t, Side.SELL, T0, timeout_s=300)
    results.append(check("post SELL fills on a print at the offer", f.filled, True))
    results.append(check("post SELL fills at our limit", f.price, 100.02))
    results.append(check("post SELL captures a POSITIVE spread", f.spread_captured_bps > 0, True))

    # ---- timeout ----
    t = trades([(400, 100.00, 500, "N")])  # the fill would come, but too late
    f = post(book, t, Side.BUY, T0, timeout_s=300)
    results.append(check("an order that fills after the timeout does not fill", f.filled, False))

    # ---- adverse selection is measured, and has the right SIGN ----
    # We buy at 100.00, and the market then collapses. The mid falls, so the move
    # went AGAINST us: adverse selection must come out POSITIVE.
    falling = quotes(
        [(s, 100.00, 3, 100.02, 3) for s in range(0, 40, 10)]
        + [(s, 99.50, 3, 99.52, 3) for s in range(40, 600, 10)]
    )
    t = trades([(20, 100.00, 500, "N")])
    f = post(falling, t, Side.BUY, T0, timeout_s=300, adverse_horizon_s=300)
    results.append(check("we filled the buy", f.filled, True))
    results.append(check("buying into a falling market = POSITIVE adverse selection", f.adverse_bps > 0, True))

    # And the reverse: we SELL, and the market falls -- that move helped us.
    f = post(falling, trades([(20, 100.02, 500, "N")]), Side.SELL, T0, timeout_s=300)
    results.append(check("selling into a falling market = NEGATIVE adverse selection", f.adverse_bps < 0, True))

    # ---- a crossed / missing book yields no honest price ----
    bad = quotes([(s, 100.05, 3, 100.00, 3) for s in range(0, 600, 10)])  # bid above ask
    results.append(check("a crossed book does not produce a fill", post(bad, t, Side.BUY, T0).filled, False))
    results.append(check("a crossed book does not produce a take", take(bad, Side.BUY, T0).filled, False))

    # ---- venue-aware queue: a real order rests on ONE exchange, not the NBBO ----
    # Same flat book as the very first check (bid 100.00 x 3 lots, ask 100.02 x 3
    # lots), except now we know WHICH exchange is setting it: 'P' on both sides.
    venue_book = quotes([(s, 100.00, 3, 100.02, 3) for s in range(0, 600, 10)], bid_exch="P", ask_exch="P")

    # venue=None (the default) is untouched by any of this: consolidated size,
    # every lit print drains it, exactly like the very first queue check above.
    t = trades([(20, 100.00, 150, "P"), (30, 100.00, 150, "P"), (40, 100.00, 100, "P")])
    f = post(venue_book, t, Side.BUY, T0, timeout_s=300, shares=100)
    results.append(check("venue=None (default): fills exactly as the consolidated model always has", f.filled, True))
    results.append(check("venue=None (default): fills on the third print, same as before", f.seconds, 40.0))

    # venue='P': resting on the exchange that IS at the touch. The same prints,
    # now restricted to exchange 'P', still clear the queue and fill us.
    f = post(venue_book, t, Side.BUY, T0, timeout_s=300, shares=100, venue="P")
    results.append(check("venue='P': a same-venue print drains our queue and fills us", f.filled, True))
    results.append(check("venue='P': fills at OUR limit, not the offer", f.price, 100.00))

    # The IDENTICAL prints, same size and timing, but on a DIFFERENT exchange ('Z').
    # They never touched the book we are resting in and must not drain our queue.
    t_other = trades([(20, 100.00, 150, "Z"), (30, 100.00, 150, "Z"), (40, 100.00, 100, "Z")])
    f = post(venue_book, t_other, Side.BUY, T0, timeout_s=300, shares=100, venue="P")
    results.append(check("venue='P': the identical print on a DIFFERENT venue does NOT fill us", f.filled, False))

    # venue='touch' reads the resting exchange off the prevailing quote instead of a
    # fixed code. On this book that is 'P', so it behaves exactly like venue='P'.
    f = post(venue_book, t, Side.BUY, T0, timeout_s=300, shares=100, venue="touch")
    results.append(check("venue='touch' picks up 'P' from bid_exchange and fills on a 'P' print", f.filled, True))
    f = post(venue_book, t_other, Side.BUY, T0, timeout_s=300, shares=100, venue="touch")
    results.append(check("venue='touch' on a 'P' book: a 'Z' print does not fill", f.filled, False))

    # bid_exchange and ask_exchange can legitimately differ -- that is precisely why
    # these are NBBO rows and not one venue's book (see ticks.py / fill.py docstrings).
    # venue='touch' must read the SIDE we are actually resting on: bid_exchange for a
    # BUY, ask_exchange for a SELL -- not always the same column.
    mixed_book = quotes([(s, 100.00, 3, 100.02, 3) for s in range(0, 600, 10)], bid_exch="P", ask_exch="Z")
    f = post(mixed_book, trades([(20, 100.02, 500, "Z")]), Side.SELL, T0, timeout_s=300, venue="touch")
    results.append(check("venue='touch' SELL rests on ask_exchange ('Z'); a 'Z' print fills it", f.filled, True))
    f = post(mixed_book, trades([(20, 100.02, 500, "P")]), Side.SELL, T0, timeout_s=300, venue="touch")
    results.append(check("venue='touch' SELL on 'Z': a print on the BID venue ('P') does not fill", f.filled, False))

    # ---- resting on a FIXED venue that is NOT at the touch: behind the NBBO ----
    # 'P' is at the touch on `venue_book`. Asking to rest on 'Z' instead means we are
    # behind the touch -- NBBO snapshots cannot show us a venue's queue once it falls
    # behind (see the module docstring), so this must not fill, even though a 'Z'
    # print of ample size to clear the (consolidated) queue is right there.
    f = post(venue_book, trades([(20, 100.00, 500, "Z")]), Side.BUY, T0, timeout_s=300, venue="Z")
    results.append(check("venue='Z' when 'P' is at the touch: no fill, we're behind the NBBO", f.filled, False))

    passed = sum(results)
    print(f"\n{passed}/{len(results)} passed")
    if passed != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
