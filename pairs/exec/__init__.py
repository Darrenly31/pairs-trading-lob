"""Execution: what actually happens to an order.

The signal layer decides WHAT to trade. This layer decides what that decision
COST -- and, when the order is a limit order, whether it happened at all.

    fill.py       replay the real tape: queue position, fill or no fill, adverse selection
    policy.py     post to enter, take to exit; what to do when one leg fills and the other doesn't
    calibrate.py  turn a sample of the tape into the numbers the backtest needs

Why this layer exists at all: measured on this data, the strategy's gross edge is
under 1 bp intraday and about 1.4 bps at a two-hour hold, while TAKING liquidity
costs ~4.3 bps for the round trip. There is no holding period, z-window or entry
threshold at which paying the spread clears. The only lever large enough to matter
is to stop paying the spread and start earning it -- which means posting, which
means fills stop being guaranteed. This package measures what that trade is worth.

The answer, measured over 25 sessions and 96 real round trips: posting the entry is
worth about +3.1 bps against taking it, which turns a reliably losing strategy into
one that is not distinguishable from zero. And THE LEGGING IS THE COST -- both legs
have to fill within seconds of each other or we are holding an unhedged single
stock, and on the real tape that happens only 23% of the time. The other 74% we
chase, and give the half-spread back. That is the number to attack next.
"""
