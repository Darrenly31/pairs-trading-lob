"""Run the real signal against the real tape, and find out what posting is worth.

    python run.py calibrate
    python run.py calibrate --hold 120 --style post

This is the experiment the whole project has been building toward. The backtest
assumes a flat execution cost per side and a fill that always happens. Both
assumptions are replaced here with a measurement against the recorded tape.

For every entry the signal actually generated on a day we hold tick data for, we
post the order into the recorded book, count the queue, and see what became of it.
Then we compare what we GOT with what the signal SAID -- and, crucially, with what
we would have made on the trades we never got.

THE THREE UNKNOWNS
------------------
1. FILL RATE. Of the orders we post, how many come back? Every one that does not
   is a trade the signal wanted and we did not take.

2. ADVERSE SELECTION. When someone does sell to us, why? Often because the price
   is about to fall. If the market systematically moves against our fills, the
   half-spread we thought we earned is an illusion.

3. MISSED-TRADE BIAS -- the dangerous one. The trades we miss are the ones where
   the price ran away from our limit. Those may be exactly the trades where the
   spread snapped back hardest: the winners. If we systematically fill the losers
   and miss the winners, then posting is not cheaper execution, it is a filter
   that selects against us, and the measured edge is worthless.

   This is the number that decides whether any of this works, and it is the one
   thing a flat cost assumption can never see.

WHAT IS SIMULATED AND WHAT IS NOT
---------------------------------
Entry AND exit are both simulated against the tape, so a round trip here is a real
round trip. To make that possible we only take entries with a full holding period
left in the session, which means the results describe an intraday round trip. The
tick sample is a set of days spread across the out-of-sample period, not the whole
history -- microstructure is far more stable across time than prices are, but the
sample is stated in the output and it is not hidden.
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd

from pairs.core.signal import BARS_PER_SESSION, NY, Params, entry_signal, signals
from pairs.data.ticks import available_days, load_day
from pairs.exec.fees import fees_bps
from pairs.exec.fill import SHARES_PER_LOT, Fill, Side, _mid_at, _prevailing
from pairs.exec.policy import ENTRY_TIMEOUT_S, LEG_TIMEOUT_S, PairFill, Style, close_pair, open_pair
from pairs.trade.backtest import PAIRS_IN, load_pairs
from pairs.research.screen import load_universe

NOTIONAL_PER_LEG = 10_000.0
DEFAULT_HOLD = 120


def adjustment_factor(quotes: pd.DataFrame, bar_px: float, at: pd.Timestamp) -> float:
    """P_adjusted / P_raw for one symbol on one day.

    THE TWO PRICE SPACES, AND WHY THEY MUST NOT BE MIXED
    ---------------------------------------------------
    `fetch.py` asks Alpaca for `adjustment="all"`, so the minute bars are corrected
    backwards for every dividend and split since. The quote and trade endpoints
    cannot do that -- a tape print is what actually changed hands, so
    stock_data/ticks/ is RAW.

    The two differ by up to 10%, by a different amount per symbol, drifting over
    time. That is harmless as long as you stay in one space: the signal, the beta
    and the backtest all live in adjusted space and are self-consistent. It is
    ruinous the moment you cross over, which is exactly what this module does --
    it fits beta on adjusted bars and then trades it against the raw tape.

    Left uncorrected, the hedge ratio actually filled was off by a median 2.7% and
    up to 6.2%, and a pair carrying a 6% residual single-stock delta is not
    market-neutral. Single-stock volatility dwarfs the 1-3 bps of edge we are
    arguing about, so this error is far larger than the thing being measured.

    Since the adjustment is a single multiplicative factor per symbol-day, we can
    recover it from the data itself: compare the adjusted bar to the raw mid at the
    same instant. Then

        beta_raw = beta_adj * (f2 / f1)

    because  y_adj - b_adj * x_adj  =  f1 * (y_raw - b_adj * (f2/f1) * x_raw).
    """
    qts = quotes["timestamp"].to_numpy(dtype="datetime64[ns]").astype("int64")
    i = _prevailing(qts, pd.Timestamp(at).value)
    if i is None:
        return float("nan")
    bid = float(quotes["bid_price"].iloc[i])
    ask = float(quotes["ask_price"].iloc[i])
    if not (np.isfinite(bid) and np.isfinite(ask)) or ask <= bid:
        return float("nan")
    raw_mid = (bid + ask) / 2.0
    if raw_mid <= 0 or not np.isfinite(bar_px) or bar_px <= 0:
        return float("nan")
    return bar_px / raw_mid


def pair_pnl_bps(opened: PairFill, closed: PairFill, side: int, qty1: float, qty2: float) -> float:
    """Net PnL of one round trip, from the FOUR PRICES WE ACTUALLY TRADED AT.

    This is the whole point of the module and it was, embarrassingly, not what the
    module used to compute. It measured the gross edge from minute-bar CLOSES and
    then added the execution on top -- but Alpaca stamps a bar at its START and
    fetch.py keeps the CLOSE, so `px[k]` is the price a full minute AFTER the moment
    we executed. The error is one-sided, too: a resting bid only fills when the
    market comes DOWN to it, so by the bar's close the price has already moved the
    way that caused the fill. The anchor was systematically better than the price we
    got, and it overstated the result by +3.1 bps (t = +3.9) -- enough to flip the
    verdict from "not an edge" to "significant".

    Four fills, four real prices, the quantities we actually traded. Nothing else.
    """
    if not (opened.ok and closed.ok):
        return float("nan")

    # side = +1 means we bought leg1 and sold leg2 on the way in, and reversed out.
    entry_value = side * (opened.leg1.price * qty1 - opened.leg2.price * qty2)
    exit_value = side * (closed.leg1.price * qty1 - closed.leg2.price * qty2)
    pnl = exit_value - entry_value

    gross = abs(opened.leg1.price * qty1) + abs(opened.leg2.price * qty2)
    return pnl / gross * 1e4 if gross > 0 else float("nan")


def _queue_depth(quotes: pd.DataFrame, side: Side, at: pd.Timestamp) -> float:
    """Shares resting ahead of us if we posted at the near touch RIGHT NOW. NaN if
    there is no honest quote to price against.

    This is the exact lookup post() does before it ever touches the trade tape
    (fill.py's `queue_ahead`, computed before any replay) -- duplicated here,
    read-only, so `--queue-max` can decide whether to ATTEMPT the entry at all,
    before any fill machinery runs. A filter, not new fill machinery: it never
    decides who fills, only whether we try.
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
    size_col = "bid_size" if side is Side.BUY else "ask_size"
    return float(quotes[size_col].iloc[i]) * SHARES_PER_LOT


def _leg_liquidity(fill: Fill) -> float | str:
    """'maker' if this leg was posted and filled passively, 'taker' if it crossed the
    spread. NaN if the leg never filled -- liquidity does not apply.

    take() always reports seconds=0.0 -- a hardcoded constant (fill.py:363), not a
    measurement -- while a genuine post() fill's seconds is real elapsed wait time,
    non-zero for every real print on this data (a trade landing at the exact
    nanosecond of the bar boundary we posted at has probability ~0). test_policy.py
    already leans on this identical signal to prove a stale post() fill was
    discarded and replaced by a take(): "the late post fill was discarded ... What
    replaces it is a take(), and take() always reports seconds=0.0".
    """
    if not fill.filled:
        return float("nan")
    return "taker" if fill.seconds == 0.0 else "maker"


def _naked_window(
    opened: PairFill, leg_timeout_s: float,
    q1: pd.DataFrame, q2: pd.DataFrame, at: pd.Timestamp,
) -> tuple[float, float]:
    """(naked_s, naked_drift_bps): how long we sat unhedged, and the signed drift of
    the single stock we were holding during that window. Positive drift = the market
    moved AGAINST the leg we were carrying naked.

    Two different formulas, not one, because the hedge leg's `seconds` field is not
    always a real measurement (see _leg_liquidity). Under 'posted' both legs are
    genuine post() fills, so the gap between their real fill times IS the naked
    window. Under 'legged_chased' and 'post_one' the hedge leg is a take(), whose
    `seconds` is hardcoded to 0.0 and carries no timing information -- so a naive
    |leg1_fill_s - leg2_fill_s| would UNDERSTATE the window there. The real window in
    those cases is fixed BY CONSTRUCTION of policy.py, not measured: 'legged_chased'
    always chases exactly `leg_timeout_s` after the first fill (open_pair's
    `deadline = t_first + leg_timeout_s`), and 'post_one' always hedges at the
    instant the posted leg fills (`take_at = at + f_post.seconds`) -- zero naked
    window, which is the entire point of that style (see Style.POST_ONE's
    docstring). 'taken' (Style.TAKE) legs both cross at the same instant `at`, so
    there is no window at all.

    naked_drift_bps is the drift of whichever leg was naked FIRST -- the leg that
    created the exposure, since that is the position we were actually carrying --
    measured over THE NAKED WINDOW ITSELF.

    It must NOT be Fill.adverse_bps. adverse_bps is anchored to ADVERSE_HORIZON_S, a
    fixed 300s baked in by post(), so it cannot respond to leg_timeout_s at all: the
    first A2 sweep reported naked_drift_bps = 6.088497 in ALL SIX cells, identical to
    16 significant figures, while the exposure it claimed to price ranged over 4.8s to
    166.8s. A cost axis that is constant in the variable being swept is not a
    measurement. Measure the window we actually sat in.
    """
    if opened.reason == "taken":
        return 0.0, 0.0

    if opened.reason == "posted":
        if not (opened.leg1.filled and opened.leg2.filled):
            return float("nan"), float("nan")
        s1, s2 = opened.leg1.seconds, opened.leg2.seconds
        first, fq = (opened.leg1, q1) if s1 <= s2 else (opened.leg2, q2)
        naked_s = abs(s1 - s2)
        return naked_s, _leg_drift_bps(fq, first, at, first.seconds, naked_s)

    if opened.reason in ("legged_chased", "post_one"):
        liq1, liq2 = _leg_liquidity(opened.leg1), _leg_liquidity(opened.leg2)
        if liq1 == "maker" and liq2 == "taker":
            first, fq = opened.leg1, q1
        elif liq2 == "maker" and liq1 == "taker":
            first, fq = opened.leg2, q2
        else:
            return float("nan"), float("nan")  # not the shape this reason should have
        # 'post_one' hedges AT the posted leg's fill instant, so the window is zero by
        # construction -- that is the entire point of the style. 'legged_chased' chases
        # at deadline = t_first + leg_timeout_s (open_pair), so the window is the timeout.
        naked_s = 0.0 if opened.reason == "post_one" else leg_timeout_s
        return naked_s, _leg_drift_bps(fq, first, at, first.seconds, naked_s)

    return float("nan"), float("nan")


def _leg_drift_bps(
    quotes: pd.DataFrame, fill: Fill, at: pd.Timestamp, start_s: float, window_s: float
) -> float:
    """Signed mid move of one leg over [at+start_s, at+start_s+window_s], in bps.

    POSITIVE = the market moved AGAINST the side we were holding. This is the cost of
    being unhedged, and it is the counterweight to waiting longer for the second leg.
    """
    if not fill.filled:
        return float("nan")
    if window_s <= 0:
        return 0.0                      # no window, no exposure. Not missing -- zero.

    qts = quotes["timestamp"].to_numpy(dtype="datetime64[ns]").astype("int64")
    t0 = pd.Timestamp(at).value + int(start_s * 1e9)
    m0 = _mid_at(quotes, qts, t0)
    m1 = _mid_at(quotes, qts, t0 + int(window_s * 1e9))
    if not (np.isfinite(m0) and np.isfinite(m1)) or m0 <= 0:
        return float("nan")
    return -fill.side_sign * (m1 - m0) / m0 * 1e4


def _entry_edge_bps(opened: PairFill, qty1: float, qty2: float) -> float:
    """Execution edge on the entry, measured against fair value AT THE MOMENT WE FILLED.

    This is the metric that tells the truth about resting an order, and entry_cost_bps
    is not. The difference is the anchor, and the anchor is everything.

    entry_cost_bps (PairFill.cost_bps -> Fill.spread_captured_bps) scores each fill
    against `mid_at_post`: the mid at the instant the order went OUT. Post a buy at the
    bid and, whenever it eventually fills, that formula says you earned the half-spread
    -- by construction, because the limit price and the reference mid were both fixed at
    post time. It cannot see what happened in between.

    But a resting order fills BECAUSE THE MARKET CAME TO IT. Post a buy at 100.00 with
    the mid at 100.01, wait four minutes, and you fill only once the mid has fallen to
    99.90. entry_cost_bps books that as +1 bp of captured half-spread. In reality you
    bought 10 bps ABOVE contemporaneous fair value. You were adversely selected, and the
    longer you rest, the more selected you are: that is the whole reason posting is not
    free money (see Fill.adverse_bps).

    So this anchors on `mid_at_fill` -- fair value at the instant of the transaction,
    which is the standard effective-spread measure. It nets the half-spread we earned
    against the selection drift we ate to earn it.

    The first A2 sweep is the cautionary tale: entry_cost_bps climbed +0.08 -> +2.28 bps
    across the timeout sweep and the sweep was declared a monotonic win -- while net_bps
    sat flat at 4.22 -> 4.44 the entire time. The "capture" never reached the P&L,
    because it was never capture.

    POSITIVE = we transacted better than the contemporaneous mid. Notional-weighted onto
    the pair's gross, exactly as PairFill.cost_bps does, so the two are comparable.

    Not a look-ahead: mid_at_fill is the market at the moment we traded, not after it.
    """
    if not opened.ok:
        return float("nan")

    legs = ((opened.leg1, qty1), (opened.leg2, qty2))
    if not all(np.isfinite(f.mid_at_fill) and np.isfinite(f.price) and f.mid_at_fill > 0
               for f, _ in legs):
        return float("nan")

    gross = sum(abs(f.price * q) for f, q in legs)
    if gross <= 0:
        return float("nan")

    total = 0.0
    for f, q in legs:
        # For a BUY, paying below the prevailing mid is edge; for a SELL, selling above it.
        edge = f.side_sign * (f.mid_at_fill - f.price) / f.mid_at_fill * 1e4
        total += edge * abs(f.price * q) / gross
    return float(total)


def _round_trip_fees_bps(
    opened: PairFill, closed: PairFill, side: int, qty1: float, qty2: float,
    leg1_liquidity: str, leg2_liquidity: str, schedule: str,
) -> float:
    """Fee impact of all FOUR legs, in bps of the pair's ENTRY gross notional -- the
    same denominator pair_pnl_bps() uses for net_bps, so the two are directly
    comparable and summable (net_of_fees = net_bps + fees_bps).

    Liquidity classification: a POSTED leg that filled passively is MAKER; a TAKEN
    or CHASED leg is TAKER (see _leg_liquidity -- these are the entry legs' actual
    classification). Both EXIT legs are always TAKER: close_pair only ever calls
    take() (exiting is urgent -- see policy.py's module docstring), so there is no
    ambiguity to classify on the way out.
    """
    if schedule == "none":
        return 0.0
    if not (opened.ok and closed.ok):
        return float("nan")
    if leg1_liquidity not in ("maker", "taker") or leg2_liquidity not in ("maker", "taker"):
        return float("nan")  # a leg with no honest classification: do not guess

    entry_side1 = "buy" if side > 0 else "sell"      # side=+1: buy leg1, sell leg2 on entry
    entry_side2 = "sell" if side > 0 else "buy"
    exit_side1 = "sell" if side > 0 else "buy"        # closing always reverses the entry
    exit_side2 = "buy" if side > 0 else "sell"

    legs = [
        (opened.leg1, qty1, entry_side1, leg1_liquidity),
        (opened.leg2, qty2, entry_side2, leg2_liquidity),
        (closed.leg1, qty1, exit_side1, "taker"),
        (closed.leg2, qty2, exit_side2, "taker"),
    ]

    gross = abs(opened.leg1.price * qty1) + abs(opened.leg2.price * qty2)
    if gross <= 0:
        return float("nan")

    total_dollars = sum(
        fees_bps(fill.price, qty, side_str, liq, schedule) / 1e4 * (fill.price * qty)
        for fill, qty, side_str, liq in legs
    )
    return total_dollars / gross * 1e4


def trade_on(
    prices: pd.DataFrame, s1: str, s2: str, day: pd.Timestamp, p: Params, hold: int, style: Style,
    entry_timeout_s: float = ENTRY_TIMEOUT_S,
    leg_timeout_s: float = LEG_TIMEOUT_S,
    post_leg: str = "wide",
    venue: str | None = None,
    queue_max: float | None = None,
    fees_schedule: str = "none",
) -> list[dict]:
    """Every entry the signal fired on this day, and what the tape did with it."""
    q1, t1 = load_day(s1, day)
    q2, t2 = load_day(s2, day)
    if q1.empty or q2.empty or t1.empty or t2.empty:
        return []

    try:
        s = signals(prices, s1, s2, p)
    except (ValueError, KeyError):
        return []

    # The bars belonging to this session.
    ny = s.index.tz_convert(NY)
    on_day = ny.normalize() == day.normalize()
    idx = np.flatnonzero(on_day)
    if len(idx) < hold + 5:
        return []

    z = s["z"].to_numpy()
    beta = s["beta"].to_numpy()
    px1 = s[s1].to_numpy()
    px2 = s[s2].to_numpy()
    times = s.index

    out: list[dict] = []
    i = 0
    while i < len(idx) - hold - 1:
        k = idx[i]  # position in the full frame
        side = entry_signal(z[k], beta[k], p)
        if side == 0:
            i += 1
            continue

        b_adj = beta[k]
        entry_k, exit_k = k + 1, k + 1 + hold   # decided on bar k, worked from bar k+1
        at_entry, at_exit = times[entry_k], times[exit_k]

        # Cross from adjusted-bar space into raw-tape space before touching the tape.
        f1 = adjustment_factor(q1, px1[entry_k], at_entry)
        f2 = adjustment_factor(q2, px2[entry_k], at_entry)
        if not (np.isfinite(f1) and np.isfinite(f2)) or f1 <= 0 or f2 <= 0:
            i += 1
            continue

        b = b_adj * (f2 / f1)                    # the hedge ratio we can actually trade
        raw_px1 = px1[entry_k] / f1              # what leg 1 really costs
        qty1 = max(1.0, round(NOTIONAL_PER_LEG / raw_px1))
        qty2 = max(1.0, round(b * qty1))

        # What the SIGNAL says this trade is worth, gross, before any execution. This
        # is measured in adjusted space -- it is the signal's own claim, and it is what
        # we compare the trades we CAUGHT against the ones that got away. It is NOT the
        # PnL; that comes from the fills.
        notional = abs(px1[entry_k]) + abs(b_adj * px2[entry_k])
        gross_bps = side * (
            (px1[exit_k] - b_adj * px2[exit_k]) - (px1[entry_k] - b_adj * px2[entry_k])
        ) / notional * 1e4

        # --- THE QUEUE-AWARE ENTRY FILTER ---
        # A filter, not new fill machinery: it decides whether we ATTEMPT the entry,
        # using the exact queue-ahead lookup post() itself does (fill.py's
        # `queue_ahead`), before any tape replay runs. Skipped entries are recorded
        # with their own reason and counted -- never silently dropped, so UNKNOWN 1
        # (fill rate) and UNKNOWN 3 (selection bias) still see them.
        if queue_max is not None:
            s1_side = Side.BUY if side > 0 else Side.SELL
            s2_side = Side.SELL if side > 0 else Side.BUY
            depth1 = _queue_depth(q1, s1_side, at_entry)
            depth2 = _queue_depth(q2, s2_side, at_entry)
            too_deep1 = np.isfinite(depth1) and depth1 > queue_max
            too_deep2 = np.isfinite(depth2) and depth2 > queue_max
            if too_deep1 or too_deep2:
                deepest = np.nanmax([depth1, depth2])
                out.append({
                    "sym1": s1, "sym2": s2, "day": day.date(), "side": side,
                    "entry_time": at_entry, "z": z[k], "beta": b, "beta_adj": b_adj,
                    "gross_bps": gross_bps,
                    "filled": False, "reason": "queue_too_deep", "chased": False,
                    "queue_ahead": deepest, "wait_s": np.nan,
                    "entry_cost_bps": np.nan, "entry_adverse_bps": np.nan,
                    "exit_cost_bps": np.nan, "net_bps": np.nan,
                    "leg1_venue": np.nan, "leg2_venue": np.nan,
                    "leg1_liquidity": np.nan, "leg2_liquidity": np.nan,
                    "leg1_fill_s": np.nan, "leg2_fill_s": np.nan,
                    "naked_s": np.nan, "naked_drift_bps": np.nan,
                    "fees_bps": np.nan,
                })
                i += 1
                continue

        opened = open_pair(
            q1, t1, q2, t2, side, at_entry, qty1, qty2, style=style,
            entry_timeout_s=entry_timeout_s, leg_timeout_s=leg_timeout_s,
            post_leg=post_leg, venue=venue,
        )

        # Per-leg liquidity flag: MAKER if that leg was posted and filled passively,
        # TAKER if it crossed the spread (outright, or as a chase). See
        # _leg_liquidity. `venue` only ever constrains a POSTED order (fill.post()),
        # so it is only meaningful attached to a maker leg -- a taken leg crossed the
        # spread regardless of which exchange we would have rested on.
        leg1_liq = _leg_liquidity(opened.leg1)
        leg2_liq = _leg_liquidity(opened.leg2)

        row = {
            "sym1": s1, "sym2": s2, "day": day.date(), "side": side,
            "entry_time": at_entry, "z": z[k], "beta": b, "beta_adj": b_adj,
            "gross_bps": gross_bps,          # what the signal CLAIMED, fill or no fill
            "filled": opened.ok,
            "reason": opened.reason,
            "chased": opened.chased,
            "queue_ahead": opened.leg1.queue_ahead,
            "wait_s": opened.leg1.seconds if opened.leg1.filled else np.nan,
            "entry_cost_bps": np.nan,
            "entry_adverse_bps": np.nan,
            "exit_cost_bps": np.nan,
            "net_bps": np.nan,
            "leg1_venue": venue if leg1_liq == "maker" else np.nan,
            "leg2_venue": venue if leg2_liq == "maker" else np.nan,
            "leg1_liquidity": leg1_liq,
            "leg2_liquidity": leg2_liq,
            "leg1_fill_s": opened.leg1.seconds if opened.leg1.filled else np.nan,
            "leg2_fill_s": opened.leg2.seconds if opened.leg2.filled else np.nan,
            "naked_s": np.nan,
            "naked_drift_bps": np.nan,
            "entry_edge_bps": np.nan,
            "fees_bps": np.nan,
        }
        row["naked_s"], row["naked_drift_bps"] = _naked_window(
            opened, leg_timeout_s, q1, q2, at_entry
        )

        if opened.ok:
            closed = close_pair(q1, q2, side, at_exit, qty1, qty2)
            if closed.ok:
                row["entry_cost_bps"] = opened.cost_bps       # + = we earned the spread
                row["entry_adverse_bps"] = opened.adverse_bps # + = market moved against us
                # The honest entry metric when the knob changes WHEN we fill: execution
                # edge against the mid AT THE FILL, not at the post. entry_cost_bps
                # cannot see the selection drift we ate while resting, and that drift is
                # the entire cost of being patient. See _entry_edge_bps.
                row["entry_edge_bps"] = _entry_edge_bps(opened, qty1, qty2)
                row["exit_cost_bps"] = closed.cost_bps        # - = we paid, always
                # THE NUMBER THAT MATTERS: the PnL of the four prices we traded at.
                row["net_bps"] = pair_pnl_bps(opened, closed, side, qty1, qty2)
                row["fees_bps"] = _round_trip_fees_bps(
                    opened, closed, side, qty1, qty2, leg1_liq, leg2_liq, fees_schedule
                )
            else:
                # We opened and could not close on the tape. That is a data gap, not a
                # missed trade -- do not feed it to the selection-bias test as one.
                row["reason"] = "no_exit_quote"

        out.append(row)
        i += hold + 1 if opened.ok else 1  # if we got on, we are busy until the exit

    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default=PAIRS_IN)
    ap.add_argument("--hold", type=int, default=DEFAULT_HOLD, help="holding period in bars")
    ap.add_argument("--window", type=int, default=5 * BARS_PER_SESSION)
    ap.add_argument("--entry-z", type=float, default=2.0)
    ap.add_argument("--style", default="post", choices=[s.value for s in Style])
    ap.add_argument("--timeout", type=float, default=ENTRY_TIMEOUT_S, help="seconds to rest an entry order")
    ap.add_argument("--leg-timeout", type=float, default=LEG_TIMEOUT_S,
                     help="seconds the SECOND leg gets once the first has filled, before we chase it (policy.py)")
    ap.add_argument("--post-leg", default="wide", choices=["wide", "tight", "1", "2"],
                     help="Style.POST_ONE only -- which leg to post (policy.py:_choose_post_leg)")
    ap.add_argument("--venue", default="none",
                     help="'none' (consolidated NBBO, today's default), 'touch' (the exchange at our "
                          "side of the touch), or a fixed exchange code e.g. 'P'/'Z'/'K' (fill.py:post)")
    ap.add_argument("--queue-max", type=float, default=None,
                     help="skip the entry if queue_ahead exceeds this many shares on EITHER leg "
                          "(the queue-aware entry filter; default None = off)")
    ap.add_argument("--fees", default="none", choices=["none", "retail", "dma"],
                     help="fee schedule layered on top of the spread economics (fees.py); "
                          "'none' is a true no-op and protects the baseline")
    ap.add_argument("--label", default="",
                     help="tag stamped on every row, so parallel experiment runs can be told apart "
                          "after concatenating fills.csv files")
    ap.add_argument("--out", default="results/fills.csv")
    args = ap.parse_args()

    p = Params(window=args.window, entry_z=args.entry_z, max_hold=args.hold)
    style = Style(args.style)
    venue = None if args.venue == "none" else args.venue

    pairs = load_pairs(args.pairs)
    prices = load_universe()

    # Only days for which we hold ticks on BOTH legs of at least one pair.
    syms = sorted({s for pair in pairs for s in pair})
    days = sorted(set.intersection(*[set(available_days(s)) for s in syms])) if syms else []
    if not days:
        raise SystemExit(
            "No tick data. The fill model has nothing to replay.\n"
            "Run:  python run.py ticks --days 25"
        )

    print(f"Pairs   : {', '.join(f'{a}/{b}' for a, b in pairs)}")
    print(f"Sessions: {len(days)} with ticks on every leg ({days[0].date()} -> {days[-1].date()})")
    print(f"Style   : {style.value.upper()} to enter, TAKE to exit")
    print(f"Hold    : {args.hold} bars, entry at |z| >= {args.entry_z}")
    print(f"Timeout : entry {args.timeout:.0f}s, leg {args.leg_timeout:.0f}s"
          + (f", post_leg={args.post_leg}" if style is Style.POST_ONE else ""))
    print(f"Venue   : {args.venue}" + (f"   queue-max {args.queue_max:.0f} shares" if args.queue_max is not None else ""))
    print(f"Fees    : {args.fees}" + (f"   label={args.label!r}" if args.label else "") + "\n")

    rows: list[dict] = []
    for day in days:
        n_before = len(rows)
        for s1, s2 in pairs:
            rows.extend(trade_on(
                prices, s1, s2, day, p, args.hold, style,
                entry_timeout_s=args.timeout, leg_timeout_s=args.leg_timeout,
                post_leg=args.post_leg, venue=venue, queue_max=args.queue_max,
                fees_schedule=args.fees,
            ))
        print(f"  {day.date()}  {len(rows) - n_before:>3} entries")

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("\nThe signal fired on no entries at all across the tick sample.")

    if args.label:
        df.insert(0, "label", args.label)

    df.to_csv(args.out, index=False)
    report(df, style, args.fees)
    print(f"\nWrote {len(df):,} attempted entries to {args.out}")


def report(df: pd.DataFrame, style: Style, fees_schedule: str = "none") -> None:
    filled = df[df.filled]
    missed = df[~df.filled]
    n = len(df)

    line = "=" * 70
    print(f"\n{line}\nUNKNOWN 1 — FILL RATE\n{line}")
    print(f"\n  entries the signal wanted : {n:,}")
    print(f"  we actually got           : {len(filled):,}  ({len(filled)/n:.0%})")
    print(f"  we missed                 : {len(missed):,}  ({len(missed)/n:.0%})")
    print("\n  how they ended:")
    for reason, c in df["reason"].value_counts().items():
        print(f"    {reason:<18} {c:>5}  ({c/n:.0%})")
    if filled["wait_s"].notna().any():
        print(f"\n  median wait to fill : {filled['wait_s'].median():.0f}s")
        print(f"  median queue ahead  : {filled['queue_ahead'].median():.0f} shares")

    if filled.empty:
        print("\n  Nothing filled. There is nothing further to measure.")
        return

    print(f"\n{line}\nUNKNOWN 2 — ADVERSE SELECTION\n{line}")
    adv = filled["entry_adverse_bps"].dropna()
    cap = filled["entry_cost_bps"].dropna()
    print(f"\n  spread captured on entry  : {cap.mean():+.2f} bps   (positive = we EARNED it)")
    print(f"  adverse selection         : {adv.mean():+.2f} bps   (positive = market moved AGAINST us)")
    print(f"  net entry execution       : {cap.mean() - adv.mean():+.2f} bps")
    print(f"  spread paid on exit       : {filled['exit_cost_bps'].mean():+.2f} bps   (always negative: we take)")
    print("\n  Adverse selection is the price of the fill. Someone chose to trade with us at")
    print("  that moment, and often they did so because they knew where the price was going.")

    print(f"\n{line}\nUNKNOWN 3 — SELECTION BIAS IN THE FILL   <-- the one that decides it\n{line}")
    print("\n  Are the trades the market ran away from -- the ones our limit did not catch --")
    print("  the trades that would have MADE money? If so, posting is not cheaper execution;")
    print("  it is a filter that hands us the losers.\n")

    def compare(a: pd.Series, b: pd.Series, la: str, lb: str) -> None:
        if len(a) < 2 or len(b) < 2:
            print(f"  ({lb}: n={len(b)} — too few to compare)")
            return
        diff = a.mean() - b.mean()
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        t = diff / se if se > 0 else np.nan
        print(f"  signal worth, {la:<28} {a.mean():+7.2f} bps  (n={len(a):,})")
        print(f"  signal worth, {lb:<28} {b.mean():+7.2f} bps  (n={len(b):,})")
        print(f"  {'difference':<42} {diff:+7.2f} bps  (t = {t:+.2f})\n")

        # NOTE ON THE THRESHOLD. A small sample failing to PROVE a problem is not
        # the same as a sample showing there ISN'T one, and this is precisely the
        # place where confusing the two would be fatal -- adverse selection is the
        # mechanism that kills posted strategies, and it is exactly what a passive
        # fill is expected to produce. So we warn well before |t| = 2, and we say
        # what we are unsure about rather than reporting a clean bill of health.
        if np.isfinite(t) and t < -2:
            print("  *** THE ONES THAT GOT AWAY WERE THE GOOD ONES. ***")
            print("  Posting selects against the signal. The measured edge is NOT available")
            print("  to a strategy that rests its orders, and the backtest is a fantasy.")
        elif np.isfinite(t) and t < -1:
            print("  *** WARNING: THIS IS POINTING THE WRONG WAY. ***")
            print("  The trades the market ran away from look WORTH MORE than the ones we")
            print("  caught sitting still, which is the signature of adverse selection: our")
            print("  limit gets hit when the spread is NOT about to revert, and gets left")
            print("  behind when it is. Not significant at this sample size -- and 'not yet")
            print("  significant' is not 'not there'. Get more tick days before believing")
            print("  any posted backtest.")
        elif np.isfinite(t) and t > 2:
            print("  We caught the BETTER trades. Surprising -- suspect it before celebrating it.")
        else:
            print("  No detectable difference: the fill does not appear to select against the")
            print("  signal. Posting would cost us VOLUME, not EDGE. Note this is the ABSENCE")
            print("  of evidence, not evidence of absence, until the sample is large.")

    # Under POST we chase, so an outright miss is rare and the informative split is
    # posted-clean vs had-to-chase: the chased trades are precisely the ones where
    # the market moved away from our resting price.
    clean = df[df.reason == "posted"]["gross_bps"]
    ranaway = df[df.reason.isin(["legged_chased", "legged_unwound", "missed_one_leg", "missed_both"])]["gross_bps"]
    compare(clean, ranaway, "caught at our limit :", "market ran away    :")

    if len(missed) > 1:
        print()
        compare(filled["gross_bps"], missed["gross_bps"], "trades we GOT       :", "trades we MISSED   :")

    print(f"\n{line}\nTHE ONLY NUMBER THAT IS REAL\n{line}\n")
    net = filled["net_bps"].dropna()
    if net.empty:
        print("  No completed round trips.")
        return

    print("  net_bps is the PnL of the FOUR PRICES WE ACTUALLY TRADED AT -- the two")
    print("  entry fills and the two exit fills, at the quantities really traded.")
    print("  It is not the signal's gross edge with an execution cost bolted on.\n")

    print(f"  {'what the signal claimed (gross)':<34} {filled['gross_bps'].mean():+7.2f} bps")
    print(f"  {'spread earned on entry':<34} {cap.mean():+7.2f} bps")
    print(f"  {'spread paid on exit':<34} {filled['exit_cost_bps'].mean():+7.2f} bps")
    print(f"  {'-'*34} {'-'*7}")
    print(f"  {'NET, FROM THE ACTUAL FILLS':<34} {net.mean():+7.2f} bps")

    se = net.std(ddof=1) / np.sqrt(len(net))
    t = net.mean() / se if se > 0 else np.nan
    print(f"\n  n = {len(net):,} round trips, t = {t:+.2f}")
    if abs(t) < 2:
        print("  VERDICT: indistinguishable from zero. Not an edge.")
    elif t > 0:
        print("  VERDICT: positive and significant. Worth pushing on.")
    else:
        print("  VERDICT: reliably losing.")

    print("\n  The three lines above do not sum to the net, and they are not supposed to.")
    print("  The gross is measured on adjusted minute-bar closes; the net is measured on")
    print("  raw fill prices at the instant we traded. They live in different price")
    print("  spaces and are anchored a minute apart. Mixing them is what the old code")
    print("  did, and it overstated the result by +3.1 bps (t = +3.9) -- enough on its")
    print("  own to turn 'not an edge' into 'significant'. Trust the net.")

    print(f"\n{line}\nFEES  (schedule = {fees_schedule!r})\n{line}")
    if fees_schedule == "none":
        print("\n  schedule='none' -- no fee model applied. Every number above is spread")
        print("  execution only; net_bps above already IS net-of-fees for this schedule,")
        print("  because fees.fees_bps(..., schedule='none') is 0.0 for every fill by")
        print("  construction. Pass --fees retail or --fees dma to see the fee line.")
    else:
        both = filled[["net_bps", "fees_bps"]].dropna()
        if len(both) < 2:
            print(f"\n  n={len(both)} completed round trips with a fee figure -- too few to report.")
        else:
            fee = both["fees_bps"]
            fee_se = fee.std(ddof=1) / np.sqrt(len(fee))
            net_of_fees = both["net_bps"] + fee
            nf_se = net_of_fees.std(ddof=1) / np.sqrt(len(net_of_fees))
            nf_t = net_of_fees.mean() / nf_se if nf_se > 0 else np.nan
            print(f"\n  mean fee impact, round trip : {fee.mean():+.2f} bps  (SE={fee_se:.2f}, n={len(fee):,})")
            print(f"  net_bps, fills alone         {both['net_bps'].mean():+7.2f} bps")
            print(f"  {'+ fees':<28} {fee.mean():+7.2f} bps")
            print(f"  {'-'*28} {'-'*7}")
            print(f"  {'NET, AFTER FEES':<28} {net_of_fees.mean():+7.2f} bps")
            print(f"\n  t (net after fees) = {nf_t:+.2f}")
            print("\n  This fee line rides on TOP of the spread economics above; it does not")
            print("  replace them. See fees.py's module docstring for what 'retail' and 'dma'")
            print("  do and do not model, and fill.py for the signed-cost convention.")

    print(f"\n{line}\nNAKED WINDOW  -- the cost of waiting for the second leg\n{line}")
    naked = filled[["naked_s", "naked_drift_bps"]].dropna()
    if len(naked) < 2:
        print(f"\n  n={len(naked)} round trips with a naked-window figure -- too few to report.")
    else:
        drift = naked["naked_drift_bps"]
        d_se = drift.std(ddof=1) / np.sqrt(len(drift))
        d_t = drift.mean() / d_se if d_se > 0 else np.nan
        print(f"\n  median naked window   : {naked['naked_s'].median():.1f} s")
        print(f"  mean naked window     : {naked['naked_s'].mean():.1f} s")
        print(f"  mean drift while naked: {drift.mean():+.2f} bps  (t = {d_t:+.2f}, n={len(drift):,})")
        print("\n  Positive = the market moved AGAINST the single stock we were holding while")
        print("  we waited on the hedge -- the cost of the gap between the two legs, distinct")
        print("  from the spread we pay or earn crossing it. This has never been measured in")
        print("  this project before; it is the number the A2 (leg-timeout) experiment needs.")


if __name__ == "__main__":
    main()
