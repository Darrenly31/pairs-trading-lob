"""What happens to a limit order, replayed against the real tape.

The backtest's flat `cost_bps` assumes two things that are both false for a limit
order: that we always fill, and that we always pay. This module replaces the
assumption with a simulation against recorded quotes and trades.

    order = post(quotes, trades, side=BUY, at=t, timeout_s=300)
    -> Fill(filled=True, price=500.00, seconds=42.1, adverse_bps=0.8, queue_ahead=2700)

THE QUEUE IS THE WHOLE THING
----------------------------
When you post a bid at 500.00 you do not get filled because the price "touched"
500.00. You get filled when every share that was already resting at 500.00 ahead
of you has been sold, and then somebody sells one more. You are at the BACK of a
line you did not choose, and the line is usually long: on V the displayed size at
the touch runs to several hundred shares, and most of the queue never clears
before the price moves.

This is precisely what Alpaca's paper account cannot simulate. It fills a limit
order the instant the price trades through it, which would hand back a beautiful
and entirely fictional equity curve. So we count the queue.

HALF THE TAPE CANNOT FILL YOU
-----------------------------
Around 49% of prints on this data carry exchange code `D` -- FINRA's TRF, which is
where off-exchange volume reports: dark pools, wholesalers, internalisers. Those
trades never touched the lit book, so they cannot consume the queue ahead of a
displayed order. Counting them would make fills look roughly twice as easy as they
are. They are excluded.

WHAT THIS MODEL GETS WRONG, ON PURPOSE
--------------------------------------
Stated plainly, because a fill model that hides its assumptions is worse than no
fill model at all:

  * By default we queue against the NBBO's displayed size, not a specific venue's
    book. A real order rests on ONE exchange and is filled only by trades on THAT
    exchange. Modelling it against consolidated size is OPTIMISTIC. `post()` takes
    a `venue` argument that turns this off -- see below.
  * We ignore hidden and iceberg liquidity resting ahead of us. Also OPTIMISTIC.
  * We ignore our own market impact, and we assume our arrival does not change
    anyone else's behaviour.
  * We assume we join at the BACK of the queue, which is right, and that we never
    improve our price to jump it, which is a policy choice made in policy.py.

The first two biases both point the same way: this model FLATTERS posting. If a
strategy cannot clear its costs even under a model that makes filling easier than
it really is, that is a strong result, and it is the result we care about.

WHAT A SINGLE VENUE'S QUEUE CAN AND CANNOT BE, GIVEN THIS DATA
----------------------------------------------------------------
The recorded quotes are CONSOLIDATED NBBO snapshots (see ticks.py) -- one row per
change to the national best bid/offer, with `bid_exchange` / `ask_exchange` naming
whichever venue is SETTING that side right now. They are not per-exchange quote
updates, so we can see one venue's displayed size only WHILE that venue is at the
touch. The instant it falls behind -- still resting, at a worse price than the new
touch -- it vanishes from this data entirely. A true single-venue limit order book
cannot be reconstructed from NBBO snapshots, and `post(venue=...)` does not try to;
it only ever claims to know a venue's queue while that venue IS the touch, and
says "no fill" the moment that stops being true. That is strictly more pessimistic
than the default, never more optimistic.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd

# FINRA TRF. Off-exchange prints: they never interacted with a displayed order, so
# they cannot drain the queue ahead of ours.
OFF_EXCHANGE = {"D"}

# Alpaca reports quote sizes in round lots.
SHARES_PER_LOT = 100

# How far ahead of the fill we look to see whether the market moved against us.
ADVERSE_HORIZON_S = 300.0  # 5 minutes


class Side(Enum):
    BUY = 1
    SELL = -1


@dataclass(frozen=True)
class Fill:
    """The outcome of one order. `filled=False` means we never traded."""

    filled: bool
    price: float = float("nan")       # what we actually paid / received
    seconds: float = float("nan")     # how long we waited
    queue_ahead: float = float("nan") # shares resting in front of us when we posted
    mid_at_post: float = float("nan")
    mid_at_fill: float = float("nan")
    mid_after: float = float("nan")   # the mid ADVERSE_HORIZON_S after we filled

    @property
    def spread_captured_bps(self) -> float:
        """How much better than the mid we transacted, in bps. Negative = we paid.

        Posting and getting filled at the bid when the mid is a half-cent higher
        means we bought BELOW fair value: we earned the half-spread instead of
        paying it. That is the entire point of the exercise.
        """
        if not self.filled or not np.isfinite(self.mid_at_post):
            return float("nan")
        # For a BUY, paying less than the mid is good; for a SELL, receiving more is.
        edge = self.mid_at_post - self.price if self.side_sign > 0 else self.price - self.mid_at_post
        return edge / self.mid_at_post * 1e4

    @property
    def adverse_bps(self) -> float:
        """How far the mid moved AGAINST us in the minutes after we filled.

        Positive means the market went the way we did not want -- we bought and it
        fell, or we sold and it rose. This is adverse selection, and it is the
        reason posting is not free money: the person who filled you often did so
        BECAUSE the price was about to move.
        """
        if not self.filled or not (np.isfinite(self.mid_at_fill) and np.isfinite(self.mid_after)):
            return float("nan")
        move = self.mid_after - self.mid_at_fill
        return -self.side_sign * move / self.mid_at_fill * 1e4

    # set by post(); kept out of the dataclass fields so the repr stays readable
    side_sign: int = 1


# How stale a quote may be and still be treated as the prevailing market. Past this,
# we have no honest price and must say so rather than reuse the last one we saw.
MAX_QUOTE_STALENESS_NS = int(120 * 1e9)  # 2 minutes


def _prevailing(ts_ns: np.ndarray, at_ns: int) -> int | None:
    """Index of the last quote at or before `at_ns`. None if there isn't an honest one.

    The staleness guard matters. searchsorted(..., 'right') - 1 will happily return
    the LAST index for any time after the data ends, so asking for a price an hour
    past the end of the file silently returns the final quote as though it were
    current. That is not a stale price, it is a fabricated one. Quote files get
    truncated -- ticks.py stops at the SIP delay -- so this WILL happen.
    """
    i = int(np.searchsorted(ts_ns, at_ns, side="right")) - 1
    if i < 0:
        return None
    if at_ns - int(ts_ns[i]) > MAX_QUOTE_STALENESS_NS:
        return None
    return i


def post(
    quotes: pd.DataFrame,
    trades: pd.DataFrame,
    side: Side,
    at: pd.Timestamp,
    timeout_s: float = 300.0,
    shares: float = 100.0,
    adverse_horizon_s: float = ADVERSE_HORIZON_S,
    venue: str | None = None,
) -> Fill:
    """Rest a limit order at the near touch and replay the tape to see what happened.

    We post at the near touch -- the bid if we are buying, the ask if we are
    selling. That is the passive price: we are joining the queue, not crossing it.
    We do NOT price-improve (bidding a cent higher to jump the line), because that
    gives away part of the spread we came to collect.

    `venue` controls which book we claim to rest on -- see the module docstring for
    why this data can only ever support the WHILE-AT-THE-TOUCH cases below, never a
    genuine off-touch order book:

        venue=None (default)  today's behaviour: queue against consolidated NBBO
                               size, drain it with every lit print regardless of
                               exchange. The optimistic ceiling; must not move.
        venue="touch"         rest on whichever exchange is setting our side of the
                               touch when we post (`bid_exchange` for a BUY,
                               `ask_exchange` for a SELL). Queue ahead is the size
                               the SIP attributes to that exchange; only prints ON
                               that exchange can drain it.
        venue="<CODE>"        rest on a fixed exchange, e.g. "P" (ARCA), "Z" (BZX),
                               "K" (EDGX). If that exchange is not AT the touch when
                               we post, we are behind the NBBO and this data cannot
                               show us its queue -- we do not fill, rather than
                               pretend we are at the front of a line we can't see.

    Returns a Fill. `filled=False` means the order timed out untouched, which is a
    real and frequent outcome and must be counted -- the trades you MISS are not
    a random sample of the trades you wanted.
    """
    if quotes.empty or trades.empty:
        return Fill(filled=False, side_sign=side.value)

    qts = quotes["timestamp"].to_numpy(dtype="datetime64[ns]").astype("int64")
    at_ns = pd.Timestamp(at).value

    i = _prevailing(qts, at_ns)
    if i is None:
        return Fill(filled=False, side_sign=side.value)

    bid = float(quotes["bid_price"].iloc[i])
    ask = float(quotes["ask_price"].iloc[i])
    if not (np.isfinite(bid) and np.isfinite(ask)) or ask <= bid:
        return Fill(filled=False, side_sign=side.value)  # crossed or missing: no honest price

    mid_at_post = (bid + ask) / 2.0
    limit = bid if side is Side.BUY else ask
    size_col = "bid_size" if side is Side.BUY else "ask_size"
    exch_col = "bid_exchange" if side is Side.BUY else "ask_exchange"
    queue_ahead = float(quotes[size_col].iloc[i]) * SHARES_PER_LOT

    # `resting_venue`: which exchange's prints are allowed to drain our queue.
    # None means "any lit exchange", i.e. today's consolidated-book behaviour.
    resting_venue: str | None = None
    if venue is not None:
        touch_venue = quotes[exch_col].iloc[i]
        if venue == "touch":
            resting_venue = touch_venue
        elif venue != touch_venue:
            # We asked to rest on an exchange that is not setting this side of the
            # NBBO right now. NBBO snapshots only ever show a venue's size WHILE it
            # is at the touch (see the module docstring) -- behind the touch we have
            # no honest queue to simulate, so we do not fabricate one. No fill.
            return Fill(filled=False, mid_at_post=mid_at_post, side_sign=side.value)
        else:
            resting_venue = venue

    deadline_ns = at_ns + int(timeout_s * 1e9)

    # --- the events that can fill us, in time order ---
    tts = trades["timestamp"].to_numpy(dtype="datetime64[ns]").astype("int64")
    t0 = int(np.searchsorted(tts, at_ns, side="right"))
    t1 = int(np.searchsorted(tts, deadline_ns, side="right"))

    tpx = trades["price"].to_numpy(dtype=float)
    tsz = trades["size"].to_numpy(dtype=float)
    texch = trades["exchange"].to_numpy()

    # Quote updates in the same window tell us when the market has moved away from,
    # or through, our resting price.
    q0 = int(np.searchsorted(qts, at_ns, side="right"))
    q1 = int(np.searchsorted(qts, deadline_ns, side="right"))
    qbid = quotes["bid_price"].to_numpy(dtype=float)
    qask = quotes["ask_price"].to_numpy(dtype=float)

    # `queue_ahead` is what we found when we arrived and is reported as-is.
    # `ahead` is what is still in front of us, and it moves.
    ahead = queue_ahead
    consumed = 0.0
    qi = q0

    for k in range(t0, t1):
        # Advance the book to this trade's timestamp, so we know where the market
        # was standing when the print happened.
        while qi < q1 and qts[qi] <= tts[k]:
            nb, na = qbid[qi], qask[qi]
            if np.isfinite(nb) and np.isfinite(na) and na > nb:
                if (side is Side.BUY and nb < limit) or (side is Side.SELL and na > limit):
                    # The market has moved THROUGH our price: the best bid has fallen
                    # below where we are bidding (or the offer has risen above where we
                    # are offering). Everyone queued ahead of us is gone, and our order
                    # is now alone at the front of the book.
                    #
                    # This is also the moment adverse selection is born. We are about to
                    # be filled precisely BECAUSE the market is walking away from us,
                    # which is the least attractive moment to trade.
                    ahead = 0.0
                    consumed = 0.0
            qi += 1

        if texch[k] in OFF_EXCHANGE:
            continue  # dark / internalised: never touched the lit book, cannot fill us

        if resting_venue is not None and texch[k] != resting_venue:
            continue  # printed on a different exchange: never reached the book we rest in

        px, sz = tpx[k], tsz[k]
        if not (np.isfinite(px) and np.isfinite(sz)):
            continue

        # A resting BID is executed by someone SELLING into it -- a print at or
        # below our price. A resting ASK is executed by someone BUYING up into it.
        hits_us = (px <= limit) if side is Side.BUY else (px >= limit)
        if not hits_us:
            continue

        # The queue in front of us must clear AND our own size must then trade. An
        # order for 500 shares is not filled by the single print that reaches the
        # front of the line; it is filled by the prints that come after. Ignoring our
        # own size would fill us on the first share that reaches us -- free optimism,
        # and it grows with the size we trade.
        consumed += sz
        if consumed >= ahead + shares:
            fill_ns = int(tts[k])
            return Fill(
                filled=True,
                price=limit,
                seconds=(fill_ns - at_ns) / 1e9,
                queue_ahead=queue_ahead,
                mid_at_post=mid_at_post,
                mid_at_fill=_mid_at(quotes, qts, fill_ns),
                mid_after=_mid_at(quotes, qts, fill_ns + int(adverse_horizon_s * 1e9)),
                side_sign=side.value,
            )

    return Fill(
        filled=False,
        queue_ahead=queue_ahead,
        mid_at_post=mid_at_post,
        side_sign=side.value,
    )


def _mid_at(quotes: pd.DataFrame, qts: np.ndarray, ns: int) -> float:
    i = _prevailing(qts, ns)
    if i is None:
        return float("nan")
    b = float(quotes["bid_price"].iloc[i])
    a = float(quotes["ask_price"].iloc[i])
    if not (np.isfinite(a) and np.isfinite(b)) or a <= b:
        return float("nan")
    return (a + b) / 2.0


def take(
    quotes: pd.DataFrame,
    side: Side,
    at: pd.Timestamp,
    adverse_horizon_s: float = ADVERSE_HORIZON_S,
) -> Fill:
    """Cross the spread. Always fills, always pays -- the baseline to beat.

    This is what the backtest has been assuming all along, except that it charged a
    flat constant rather than the spread that was actually quoted at the time.

    Adverse selection is MEASURED here, not assumed to be zero. It used to be
    hardcoded (mid_after = mid_at_fill), which made every taken leg report exactly
    +0.00 bps of adverse selection as though that were a finding. It also quietly
    diluted the pair figure toward zero on every trade where we chased a leg --
    which is a third of them.
    """
    if quotes.empty:
        return Fill(filled=False, side_sign=side.value)

    qts = quotes["timestamp"].to_numpy(dtype="datetime64[ns]").astype("int64")
    at_ns = pd.Timestamp(at).value
    i = _prevailing(qts, at_ns)
    if i is None:
        return Fill(filled=False, side_sign=side.value)

    bid = float(quotes["bid_price"].iloc[i])
    ask = float(quotes["ask_price"].iloc[i])
    if not (np.isfinite(bid) and np.isfinite(ask)) or ask <= bid:
        return Fill(filled=False, side_sign=side.value)

    mid = (bid + ask) / 2.0
    price = ask if side is Side.BUY else bid  # we lift the offer / hit the bid
    return Fill(
        filled=True,
        price=price,
        seconds=0.0,
        queue_ahead=0.0,
        mid_at_post=mid,
        mid_at_fill=mid,
        mid_after=_mid_at(quotes, qts, at_ns + int(adverse_horizon_s * 1e9)),
        side_sign=side.value,
    )
