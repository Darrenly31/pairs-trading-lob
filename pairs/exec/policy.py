"""How to get into and out of a pair, and what to do when only half of it works.

A pairs trade is two orders. The signal treats them as one decision; the market
does not. Posting both legs and hoping is how you end up accidentally long a
single stock, which is the exact risk the whole strategy exists to avoid.

THE ASYMMETRY THAT MAKES THIS WORK
----------------------------------
Entering is PATIENT. The z-score does not evaporate: if the spread is 2 sigma
cheap at 10:03 it is still roughly 2 sigma cheap at 10:07, so we can afford to
rest an order and let the market come to us. If it never comes, we shrug and skip
the trade -- there will be another.

Exiting is URGENT. We have decided to be flat. A resting sell order that never
fills leaves us holding a position we have already judged to be over, with all of
its risk and none of its conviction. So we cross the spread and pay.

That asymmetry is the whole design:

    round trip = 4 crossings of the spread (2 legs in, 2 legs out)
    take all four            -> pay ~3.3 bps of notional
    POST in, TAKE out        -> pay ~0.3 bps        <- this file
    post all four            -> EARN ~2.6 bps       (market making; not modelled here)

THE LEGGING PROBLEM
-------------------
Post both legs and one fills while the other does not. Now we are naked long one
stock -- a directional bet, unhedged, in a strategy whose entire premise is that
it has no directional exposure. There are only two honest choices and both cost
money:

    CHASE   cross the spread on the missing leg. We get the pair we wanted, but we
            pay the toll on that leg -- exactly the toll we were posting to avoid.
    UNWIND  cross back out of the leg that filled. We are flat and safe, but we
            have paid the spread twice for nothing.

We chase, and we chase quickly. The reasoning: we posted because the entry is
patient, but once one leg is on, the clock starts -- every second unhedged is
naked single-stock risk, which is far larger than the spread we are arguing over.
`LEG_TIMEOUT_S` is how long the second leg gets before we stop being patient.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd

from pairs.exec.fill import Fill, Side, _prevailing, post, take


class Style(Enum):
    """How to work an order."""

    TAKE = "take"                # cross the spread. Always fills, always pays.
    POST = "post"                # rest at the touch; chase the second leg if only one fills.
    POST_THEN_TAKE = "post_take" # rest, then cross if it hasn't filled by the timeout.
    POST_STRICT = "post_strict"  # rest, and if EITHER leg misses, abandon the trade entirely.
    POST_ONE = "post_one"        # post ONE leg; take the other the INSTANT it fills.
    #
    # POST_STRICT exists to measure, not to trade. Under POST we chase the missing
    # leg, so we almost never miss a pair outright -- which is correct risk
    # management and useless as an experiment, because it hides the question we
    # need answered: are the trades where the market runs away from our limit the
    # trades that would have MADE money? POST_STRICT abandons them instead of
    # chasing, so they can be counted and compared. Do not trade it: it is the
    # control, not the strategy.
    #
    # POST_ONE never has a leg to chase, by construction: only one leg is ever
    # posted, and the other is taken the moment the posted leg fills -- not at
    # order-entry time, which would hedge a position we did not yet have. This is
    # what the 74% "legged_chased" bucket already looks like by accident (one leg
    # posted, one taken), and that bucket nets +0.02 bps: a wash. Doing it on
    # purpose does not raise the mean -- there is nothing to raise it from -- but
    # it collapses the naked-single-stock window from up to `leg_timeout_s` to
    # essentially zero. A risk trade, not a profit lever. See `post_leg` below for
    # which side gets posted.


# How long a resting entry order waits before we give up on it entirely.
ENTRY_TIMEOUT_S = 300.0   # 5 minutes

# How long the SECOND leg gets to fill once the FIRST one has, before we chase it.
# Short on purpose: an unhedged leg is single-stock risk, which dwarfs the spread.
LEG_TIMEOUT_S = 30.0


@dataclass(frozen=True)
class PairFill:
    """The outcome of trying to open or close one pair position."""

    ok: bool                    # did we end up with BOTH legs, correctly hedged?
    leg1: Fill
    leg2: Fill
    chased: bool = False        # did we have to cross the spread on a leg we meant to post?
    unwound: bool = False       # did we have to undo a half-filled pair?
    reason: str = ""

    @property
    def cost_bps(self) -> float:
        """Execution cost of this pair fill, in bps of the pair's gross notional.

        NEGATIVE means it cost us; POSITIVE means we were paid. This is the number
        the backtest actually needs, and it is the number the flat `cost_bps`
        constant was standing in for.

        Both legs are expressed against the combined notional, so the two legs'
        bps figures can simply be weighted by their share of it. That is why the
        pair's cost comes out on the same scale as its return.
        """
        if not self.ok:
            return float("nan")

        v1 = abs(self.leg1.price * self._q1)
        v2 = abs(self.leg2.price * self._q2)
        gross = v1 + v2
        if gross <= 0:
            return float("nan")

        # spread_captured_bps is per-leg, against that leg's own price. Re-weight
        # onto the pair's notional.
        e1 = self.leg1.spread_captured_bps * v1 / gross
        e2 = self.leg2.spread_captured_bps * v2 / gross
        return float(e1 + e2)

    @property
    def adverse_bps(self) -> float:
        """Adverse selection across both legs, weighted onto the pair's notional."""
        if not self.ok:
            return float("nan")
        v1 = abs(self.leg1.price * self._q1)
        v2 = abs(self.leg2.price * self._q2)
        gross = v1 + v2
        if gross <= 0:
            return float("nan")
        a1 = np.nan_to_num(self.leg1.adverse_bps) * v1 / gross
        a2 = np.nan_to_num(self.leg2.adverse_bps) * v2 / gross
        return float(a1 + a2)

    _q1: float = 1.0
    _q2: float = 1.0


def _half_spread_bps(quotes: pd.DataFrame, at: pd.Timestamp) -> float:
    """(ask - bid) / mid, in bps, from the PREVAILING quote at `at`. NaN if none.

    Reuses fill.py's staleness-guarded `_prevailing` so leg selection is judged
    against exactly the same "honest price or nothing" rule the fills themselves
    are subject to -- never a peek at a quote the order could not really be priced
    against.
    """
    if quotes.empty:
        return float("nan")
    qts = quotes["timestamp"].to_numpy(dtype="datetime64[ns]").astype("int64")
    i = _prevailing(qts, pd.Timestamp(at).value)
    if i is None:
        return float("nan")
    bid = float(quotes["bid_price"].iloc[i])
    ask = float(quotes["ask_price"].iloc[i])
    if not (np.isfinite(bid) and np.isfinite(ask)) or ask <= bid:
        return float("nan")
    mid = (bid + ask) / 2.0
    return (ask - bid) / mid * 1e4 / 2.0


def _choose_post_leg(q1: pd.DataFrame, q2: pd.DataFrame, at: pd.Timestamp, post_leg: str) -> int:
    """Which leg (1 or 2) gets posted under Style.POST_ONE. Returns 1 or 2.

    Decided on the PREVAILING quote at `at` -- never on hindsight, and never on
    which leg happens to fill. 'wide' posts the leg with the wider half-spread
    (more to collect by resting there); 'tight' is the inverse, kept as a control
    that should come out worse. '1'/'2' pin the choice regardless of spread, also
    controls.
    """
    if post_leg == "1":
        return 1
    if post_leg == "2":
        return 2

    hs1 = _half_spread_bps(q1, at)
    hs2 = _half_spread_bps(q2, at)
    # No honest quote on one (or both) sides to compare: default to leg 1. post()
    # looks up the same quote again below and will correctly report
    # 'missed_post_leg' if it can't price the order either.
    wide = 1 if not (np.isfinite(hs1) and np.isfinite(hs2)) or hs1 >= hs2 else 2
    return wide if post_leg == "wide" else (3 - wide)  # 'tight': the other leg


def open_pair(
    q1: pd.DataFrame, t1: pd.DataFrame,
    q2: pd.DataFrame, t2: pd.DataFrame,
    side: int,                  # +1 = long the spread (buy leg1, sell leg2)
    at: pd.Timestamp,
    qty1: float, qty2: float,
    style: Style = Style.POST,
    entry_timeout_s: float = ENTRY_TIMEOUT_S,
    leg_timeout_s: float = LEG_TIMEOUT_S,
    post_leg: str = "wide",     # Style.POST_ONE only: 'wide' | 'tight' | '1' | '2'
    venue: str | None = None,   # forwarded to every post() call below; see fill.post()
) -> PairFill:
    """Try to open the pair. Returns what actually happened, including nothing.

    A `PairFill` with ok=False and reason='missed' is not a failure of the code --
    it is the single most important output of this module. The trades you do not
    get are not a random sample of the trades you wanted, and pretending they
    filled is how a posted strategy gets backtested into a fantasy.
    """
    s1 = Side.BUY if side > 0 else Side.SELL     # leg 1: buy the spread = buy y
    s2 = Side.SELL if side > 0 else Side.BUY     # leg 2: hedge with the opposite

    if style is Style.TAKE:
        f1 = take(q1, s1, at)
        f2 = take(q2, s2, at)
        ok = f1.filled and f2.filled
        return PairFill(ok, f1, f2, reason="taken" if ok else "no_quote", _q1=qty1, _q2=qty2)

    if style is Style.POST_ONE:
        # Post ONE leg only. The other is not even attempted until the posted leg
        # fills -- taking it at `at` or at order-entry time would hedge a position
        # we did not yet have, which is the look-ahead-ish cheat that would
        # silently flatter this result. The take timestamp is the POSTED LEG'S
        # FILL TIME, full stop.
        leg = _choose_post_leg(q1, q2, at, post_leg)
        if leg == 1:
            f_post = post(q1, t1, s1, at, timeout_s=entry_timeout_s, shares=qty1, venue=venue)
        else:
            f_post = post(q2, t2, s2, at, timeout_s=entry_timeout_s, shares=qty2, venue=venue)

        if not f_post.filled:
            other_side = s2 if leg == 1 else s1
            f_other = Fill(filled=False, side_sign=other_side.value)
            f1, f2 = (f_post, f_other) if leg == 1 else (f_other, f_post)
            return PairFill(False, f1, f2, reason="missed_post_leg", _q1=qty1, _q2=qty2)

        take_at = pd.Timestamp(at) + pd.Timedelta(seconds=f_post.seconds)
        if leg == 1:
            f_take = take(q2, s2, take_at)
            f1, f2 = f_post, f_take
        else:
            f_take = take(q1, s1, take_at)
            f1, f2 = f_take, f_post

        ok = f_take.filled
        # ok is False only if the hedge leg has no honest quote at take_at -- the
        # posted leg is on and we are left holding it naked, needing an unwind.
        return PairFill(ok, f1, f2, unwound=not ok, reason="post_one" if ok else "no_quote",
                         _q1=qty1, _q2=qty2)

    # Post both legs simultaneously and see which comes back.
    f1 = post(q1, t1, s1, at, timeout_s=entry_timeout_s, shares=qty1, venue=venue)
    f2 = post(q2, t2, s2, at, timeout_s=entry_timeout_s, shares=qty2, venue=venue)

    # Neither leg came back: we simply did not trade.
    if not f1.filled and not f2.filled:
        if style is Style.POST_THEN_TAKE:
            f1, f2 = take(q1, s1, at), take(q2, s2, at)
            ok = f1.filled and f2.filled
            return PairFill(ok, f1, f2, chased=True, reason="chased_both" if ok else "no_quote",
                            _q1=qty1, _q2=qty2)
        return PairFill(False, f1, f2, reason="missed_both", _q1=qty1, _q2=qty2)

    # --- HOW LONG WERE WE NAKED? ---
    #
    # The clock that matters starts when the FIRST leg fills, because that is the
    # moment we are holding an unhedged single stock. The second leg gets
    # `leg_timeout_s` from THAT instant -- not from when we sent the orders, and not
    # the full entry timeout.
    #
    # Getting this wrong was a real bug and it flattered the results twice over. Both
    # legs used to be posted with the full 300s timeout and, if both eventually came
    # back, the pair was booked as a clean "posted" fill earning the passive spread on
    # BOTH legs -- however far apart they filled. On the real tick sample that was 46%
    # of round trips filling more than 30s apart, worst case 280s. The module claimed
    # "every second unhedged is naked single-stock risk" and then sat naked for four
    # minutes while booking the fill as though it had not.
    t_first = min(f1.seconds if f1.filled else np.inf, f2.seconds if f2.filled else np.inf)
    deadline = t_first + leg_timeout_s

    late1 = f1.filled and f1.seconds > deadline
    late2 = f2.filled and f2.seconds > deadline
    missing1, missing2 = not f1.filled, not f2.filled

    # A leg that filled LATE would not have been left resting -- we would already
    # have crossed. Treat it exactly like a leg that never filled.
    need_chase1 = missing1 or late1
    need_chase2 = missing2 or late2

    if not need_chase1 and not need_chase2:
        return PairFill(True, f1, f2, reason="posted", _q1=qty1, _q2=qty2)

    # Under the strict control we abandon a half-filled pair rather than chase it, so
    # that the trades the market ran away from can be counted. See Style.
    if style is Style.POST_STRICT:
        return PairFill(False, f1, f2, reason="missed_one_leg", _q1=qty1, _q2=qty2)

    # --- LEGGED. Cross the spread on whatever is not on yet. ---
    #
    # We give back the half-spread we were trying to earn, but we get the hedge on,
    # and an unhedged position is a far bigger number than a half-spread.
    chase_at = pd.Timestamp(at) + pd.Timedelta(seconds=deadline)
    if need_chase1:
        f1 = take(q1, s1, chase_at)
    if need_chase2:
        f2 = take(q2, s2, chase_at)

    ok = f1.filled and f2.filled
    if ok:
        return PairFill(True, f1, f2, chased=True, reason="legged_chased", _q1=qty1, _q2=qty2)

    # Could not even chase (no quote). Unwind the leg we do hold rather than carry an
    # unhedged position.
    return PairFill(False, f1, f2, unwound=True, reason="legged_unwound", _q1=qty1, _q2=qty2)


def close_pair(
    q1: pd.DataFrame, q2: pd.DataFrame,
    side: int,
    at: pd.Timestamp,
    qty1: float, qty2: float,
) -> PairFill:
    """Close the pair. Always by taking -- exiting is urgent, see the module docstring."""
    s1 = Side.SELL if side > 0 else Side.BUY     # the reverse of how we opened
    s2 = Side.BUY if side > 0 else Side.SELL

    f1 = take(q1, s1, at)
    f2 = take(q2, s2, at)
    ok = f1.filled and f2.filled
    return PairFill(ok, f1, f2, reason="taken" if ok else "no_quote", _q1=qty1, _q2=qty2)
