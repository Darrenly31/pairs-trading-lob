"""The pairs-trading signal.

Pure functions over a price frame: no file I/O, no broker, no state. Both
backtest.py and live.py import from here, so there is exactly one definition of
what the strategy does and the two cannot silently drift apart.

The signal
----------
For a pair (y, x) we regress y on x over a rolling window to get a hedge ratio
beta, then track the spread  s = y - beta * x  and its z-score against a rolling
mean and standard deviation. The spread is assumed to be mean-reverting, so:

    z <= -entry_z   spread is cheap    -> LONG  it (buy y, sell beta of x)
    z >= +entry_z   spread is rich     -> SHORT it (sell y, buy beta of x)

and we close when it reverts (z back to the mean), or cut the trade if it keeps
diverging (stop_z), takes too long (max_hold), or the session ends.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NY = "America/New_York"
BARS_PER_SESSION = 390  # 09:30-16:00 in one-minute bars


@dataclass(frozen=True)
class Params:
    """Every knob the strategy has. Defaults are a starting point, not gospel."""

    window: int = BARS_PER_SESSION       # bars for the spread's rolling mean/std
    beta_window: int = 20 * BARS_PER_SESSION  # bars for the hedge ratio (~1 month)
    entry_z: float = 2.0                 # enter once |z| reaches this
    exit_z: float = 0.0                  # exit once z is back within this of the mean
    stop_z: float = 4.0                  # cut the trade if |z| reaches this instead
    max_hold: int = 5 * BARS_PER_SESSION  # cut the trade after this many bars
    flat_by_close: bool = True           # close everything at the session end

    # EXECUTION, in bps of gross notional. Sign convention: POSITIVE means the
    # market paid US, negative means we paid it.
    #
    # The defaults are what it costs to TAKE liquidity -- to cross the spread on
    # both legs -- measured from the real NBBO in stock_data/ticks/, not guessed.
    # Taking is what the strategy did for its entire history, and it is why it
    # never made money: the round trip costs ~4.3 bps and the signal is worth
    # about 1.4 bps at a two-hour hold.
    #
    # Set entry_exec_bps POSITIVE to model POSTING the entry -- resting a limit
    # order at the touch and being paid the spread instead of paying it. Measured,
    # that is worth +0.97 bps (`run.py backtest --post-entry`), and it is worth far
    # less than the naive half-spread because the LEGGING is the cost: both legs
    # must fill within seconds of each other or we are naked in a single stock, and
    # on the real tape that only happens 23% of the time.
    #
    # `run.py calibrate` re-derives both numbers against the tape. Do not tune them,
    # and DO re-derive them whenever the pair list changes -- the cost of crossing is
    # a property of the names you trade, not a universal constant. Adding GS to the
    # book moved it from -1.59 to -2.15 a side, because GS is a $1,000 stock whose
    # penny spread is a lot of basis points.
    entry_exec_bps: float = -2.15        # take both legs in
    exit_exec_bps: float = -2.15         # take both legs out


def rolling_beta(y: pd.Series, x: pd.Series, window: int) -> pd.Series:
    """Rolling hedge ratio, estimated from price CHANGES rather than price levels.

    This is the single most important line in the project. Regressing one price
    LEVEL on another is a spurious regression between two random walks: the
    coefficient wanders enormously (it swung between -1.85 and +1.81 for V/MA,
    two companies in the same business), and measured on this data, hedging with
    it leaves you MORE exposed than not hedging at all -- a variance reduction of
    -33%. Differencing first gives a well-behaved regression: +15%.

    Note what does NOT change: we difference the prices only to ESTIMATE beta,
    then apply that beta to the actual price LEVELS to form the spread. The
    position is worth (P_y - beta * P_x) in dollars, and cointegration -- the
    thing that pulls the spread back -- is a property of the levels. See
    signals().

    The shift(1) makes beta at bar t depend only on bars strictly before t.
    """
    dy, dx = y.diff(), x.diff()
    var_dx = dx.rolling(window).var(ddof=1)
    cov = dy.rolling(window).cov(dx, ddof=1)
    return (cov / var_dx.where(var_dx > 1e-12)).shift(1)


def signals(prices: pd.DataFrame, sym1: str, sym2: str, p: Params) -> pd.DataFrame:
    """Per-bar hedge ratio, spread and z-score for one pair.

    Every value at bar t is computed from bars <= t only, so the output is safe
    to feed straight into a backtest without leaking the future.

    ONE BETA PER Z-SCORE
    --------------------
    The z-score at bar t uses a single beta -- today's -- applied across the whole
    lookback window. The obvious alternative, letting each bar in the window keep
    the beta that was current when it happened, quietly destroys the strategy.
    Differencing spread_t = y_t - beta_t * x_t gives

        d(spread) = dy - beta*dx  -  d(beta) * x
                                     ^^^^^^^^^^^

    and that last term is poison: x is a several-hundred-dollar stock, so a beta
    jitter of 0.001 moves the "spread" by 30 cents for reasons that have nothing
    to do with either company. Measured on this data, beta drift contributes ~10%
    of the spread's entire movement, and because it is a random walk it swamps
    the reversion. Variance ratio of the V/MA spread at 60 bars:

        beta fixed             0.52   (strongly mean-reverting)
        beta rolling per bar   1.23   (a trending random walk)

    Even BRK.B against BRK.A -- literally the same company, cointegrated at a
    fixed 1:1500 conversion -- reads 0.52 fixed and 1.21 rolling. Any estimator
    that cannot see mean reversion between two share classes of Berkshire is
    broken.

    It was also an internal contradiction: trade_pnl() freezes beta at entry, so
    the PnL was always earned on a frozen-beta spread while the signal was being
    read off a rolling-beta one. The strategy measured one quantity and got paid
    for another.

    With beta_t held constant across the window, the rolling mean and standard
    deviation of the spread fall out of the rolling moments of y and x:

        mean = E[y] - b*E[x]
        var  = Var[y] - 2b*Cov[y,x] + b^2*Var[x]

    so this stays fully vectorised.

    Returns a frame indexed by timestamp with columns:
        sym1, sym2, beta, spread, z, session_end
    """
    df = prices[[sym1, sym2]].dropna()
    if df.empty:
        raise ValueError(f"No overlapping price data for {sym1} and {sym2}.")

    y = df[sym1].astype(float)
    x = df[sym2].astype(float)

    beta = rolling_beta(y, x, p.beta_window)

    w = p.window
    mean_y, mean_x = y.rolling(w).mean(), x.rolling(w).mean()
    var_y, var_x = y.rolling(w).var(ddof=1), x.rolling(w).var(ddof=1)
    cov_yx = y.rolling(w).cov(x, ddof=1)

    # The window's spread statistics, all under today's beta.
    var_spread = var_y - 2 * beta * cov_yx + beta**2 * var_x
    std_spread = np.sqrt(var_spread.where(var_spread > 1e-12))

    spread = y - beta * x
    centred = (y - mean_y) - beta * (x - mean_x)  # spread_t minus the window mean

    out = pd.DataFrame(
        {
            sym1: y,
            sym2: x,
            "beta": beta,
            "spread": spread,
            "z": centred / std_spread,
        }
    )

    # We never hold overnight, so mark the last bar of each New York session.
    day = pd.Series(out.index.tz_convert(NY).date, index=out.index)
    out["session_end"] = day != day.shift(-1)
    out.iloc[-1, out.columns.get_loc("session_end")] = True

    return out


def entry_signal(z: float, beta: float, p: Params) -> int:
    """+1 to go long the spread, -1 to short it, 0 to stay flat.

    A non-positive beta means the two names are not moving together, which is
    the one case where the whole premise of the pair has broken down.
    """
    if not (pd.notna(z) and pd.notna(beta)) or beta <= 0:
        return 0

    # Never open a position that is already past its own stop loss. Entry fires
    # at |z| >= entry_z and the stop fires at |z| >= stop_z, so without this
    # guard a spread sitting at z = -5 is opened and then stopped out on the very
    # next bar. That single oversight accounted for 3,023 of 3,310 trades at long
    # windows, every one of them a one-bar loss.
    if abs(z) >= p.stop_z:
        return 0

    if z <= -p.entry_z:
        return 1
    if z >= p.entry_z:
        return -1
    return 0


def exit_reason(position: int, z: float, bars_held: int, at_session_end: bool, p: Params) -> str | None:
    """Why we should close an open position right now, or None to keep holding.

    Checked in order of urgency: a forced close beats a stop, a stop beats a
    profit target.

    A word on stop_z. A z-score stop is in tension with mean reversion: when the
    spread moves against you it has, by the strategy's own logic, become a BETTER
    trade, not a worse one -- so the stop systematically cuts the positions with
    the most expected profit. It is here as a risk control against the pair
    genuinely breaking down, not as an edge. Widen it or disable it (stop_z=inf)
    and measure, rather than assuming it helps.
    """
    if at_session_end and p.flat_by_close:
        return "session_end"
    if bars_held >= p.max_hold:
        return "time_stop"
    if pd.isna(z):
        return None
    if position == 1:
        if z <= -p.stop_z:
            return "stop"
        if z >= -p.exit_z:
            return "target"
    elif position == -1:
        if z >= p.stop_z:
            return "stop"
        if z <= p.exit_z:
            return "target"
    return None


def trade_pnl(
    position: int,
    beta: float,
    entry_px1: float,
    entry_px2: float,
    exit_px1: float,
    exit_px2: float,
    p: Params,
) -> tuple[float, float, float]:
    """PnL for one round trip of a one-unit position in the spread.

    beta is frozen at entry: we hold beta shares of x for the life of the trade,
    so the PnL is exactly the change in the spread, and re-estimating beta while
    the position is open cannot corrupt the accounting.

    EXECUTION IS ADDED, NOT SUBTRACTED. entry_exec_bps and exit_exec_bps are
    signed: negative when we cross the spread and pay it, positive when we rest an
    order and are paid it. The old code could only subtract a cost, which quietly
    ruled out the one strategy that measurement says can work.

    Returns (net_pnl, gross_notional, return_on_notional).
    """
    entry_spread = entry_px1 - beta * entry_px2
    exit_spread = exit_px1 - beta * exit_px2
    gross_pnl = position * (exit_spread - entry_spread)

    notional = abs(entry_px1) + abs(beta * entry_px2)
    execution = (p.entry_exec_bps + p.exit_exec_bps) / 1e4 * notional
    net_pnl = gross_pnl + execution

    return net_pnl, notional, (net_pnl / notional if notional > 0 else 0.0)
