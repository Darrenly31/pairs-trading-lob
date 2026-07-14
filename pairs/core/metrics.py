"""Performance metrics for a table of completed trades.

Shared by the backtester and the live trader so both report the same numbers.

WHAT WAS WRONG WITH THE OLD VERSION
-----------------------------------
It built the equity curve by compounding trade returns in EXIT ORDER:

    (1 + r1) * (1 + r2) * ... in the order the trades happened to close

That describes one unit of capital, recycled through one trade at a time. The
strategy does not do that -- several pairs are open simultaneously, and a trade
that is open for two days overlaps a dozen others. So the Sharpe and the drawdown
it printed were not the Sharpe and drawdown of any portfolio that could be held.
They were an artefact of the ordering.

Concretely: a -39% "max drawdown" computed that way can be produced by a handful
of consecutive bad exits, even if the book as a whole was never down 39% at any
moment. And the sign can go the other way too -- overlapping winners inflate the
compounding.

WHAT THIS VERSION DOES
----------------------
It marks the actual book to market, bar by bar. At every minute we know which
trades are open, so we know what the portfolio is worth. From that we get a real
return series, and from that a real Sharpe and a real maximum drawdown.

The one thing that must be decided is CAPITAL: a return needs a denominator. We
size every trade to the same gross notional and hold a fixed pot of capital, so
the portfolio return in a bar is

    sum over open trades of (that trade's dollar PnL in this bar)  /  capital

with capital = max_concurrent_positions * notional_per_position. That is the
capital you would actually have to post to run the book without ever being unable
to take a signal. It is a choice, it is stated, and it is applied consistently --
which is all a comparable score needs to be.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252
BARS_PER_SESSION = 390

# Every position is sized to the same gross notional, so one unit of "position"
# means the same thing across pairs and across time.
NOTIONAL_PER_POSITION = 10_000.0


# ---------------------------------------------------------------- trade-level

def trade_stats(trades: pd.DataFrame) -> dict:
    """Per-trade summary. This part was never wrong -- a mean and an error bar."""
    r = trades["ret"].to_numpy()
    n = len(r)
    mean_bps = float(r.mean() * 1e4)
    se_bps = float(r.std(ddof=1) / np.sqrt(n) * 1e4) if n > 1 else float("nan")
    return {
        "trades": n,
        "win_rate": float((r > 0).mean()),
        "avg_bps": mean_bps,
        "se_bps": se_bps,
        "t_stat": mean_bps / se_bps if se_bps and se_bps > 0 else float("nan"),
        "median_bars": float(trades["bars_held"].median()) if "bars_held" in trades else float("nan"),
    }


# ------------------------------------------------------------ portfolio-level

def portfolio_returns(
    trades: pd.DataFrame,
    notional: float = NOTIONAL_PER_POSITION,
    capital: float | None = None,
) -> pd.Series:
    """Per-bar return of the actual book, with concurrent positions.

    Each trade's PnL is spread across the bars it was actually open, in proportion
    to how the spread moved -- which we do not have bar by bar here, so we
    attribute it linearly across the holding period. That is exact for the total
    (every dollar is booked exactly once, on the bars the position existed) and
    approximate for the path within a trade.

    The approximation matters for the SHAPE of the intra-trade drawdown and not
    for its existence: a trade that ends -410 bps still puts -410 bps through the
    book, on the bars it was open, overlapping whatever else was open then. That
    is the thing the old exit-order curve could not see at all.
    """
    if trades.empty:
        return pd.Series(dtype=float)

    t = trades.copy()
    t["entry_time"] = pd.to_datetime(t["entry_time"], utc=True)
    t["exit_time"] = pd.to_datetime(t["exit_time"], utc=True)

    # One unit of position = `notional` of gross exposure, so a trade returning
    # `ret` on its own notional earns `ret * notional` dollars.
    t["dollars"] = t["ret"] * notional

    grid = pd.DatetimeIndex(sorted(set(t["entry_time"]) | set(t["exit_time"])))

    # A TRADING-TIME CLOCK, not a wall clock. The gap between Friday's close and
    # Monday's open is 3,900 wall minutes and zero trading minutes; charging PnL
    # against it would smear a weekend into the curve. Cap each interval at one
    # session's worth of bars.
    dt = pd.Series(grid, index=grid).diff().dt.total_seconds().div(60).fillna(0.0)
    dt = dt.clip(upper=BARS_PER_SESSION)
    clock = dt.cumsum()

    # Accrue each trade's dollars at a constant rate over ITS OWN span on that same
    # clock. Because the rate is dollars/span and we then integrate the rate over
    # exactly that span, every trade books precisely its own PnL and not a cent
    # more -- see the conservation check in tests. Deriving the rate from
    # bars_held instead would NOT conserve, because bars_held and the clipped
    # clock disagree across overnight gaps.
    span = clock.reindex(t["exit_time"]).to_numpy() - clock.reindex(t["entry_time"]).to_numpy()
    dollars = t["dollars"].to_numpy()

    delta_pnl = pd.Series(0.0, index=grid)
    delta_open = pd.Series(0.0, index=grid)
    instant = pd.Series(0.0, index=grid)  # zero-span trades: book at the exit

    for entry, exit_, d, s in zip(t["entry_time"], t["exit_time"], dollars, span):
        if s > 0:
            rate = d / s
            delta_pnl.loc[entry] += rate
            delta_pnl.loc[exit_] -= rate
        else:
            instant.loc[exit_] += d
        delta_open.loc[entry] += 1
        delta_open.loc[exit_] -= 1

    rate = delta_pnl.cumsum()          # dollars per trading-minute, at each moment
    open_count = delta_open.cumsum()   # how many positions are open

    # The rate prevailing over interval j is the one set at grid point j-1.
    pnl = rate.shift(1).fillna(0.0) * dt + instant

    if capital is None:
        peak = float(open_count.max())
        capital = max(peak, 1.0) * notional

    out = pnl / capital
    out.attrs["capital"] = capital
    out.attrs["peak_positions"] = float(open_count.max())
    out.attrs["total_pnl"] = float(pnl.sum())
    return out


def equity_curve(trades: pd.DataFrame, **kw) -> pd.Series:
    """Compounded equity of the marked-to-market book, starting from 1.0."""
    r = portfolio_returns(trades, **kw)
    if r.empty:
        return pd.Series(dtype=float)
    eq = (1.0 + r).cumprod()
    eq.attrs.update(r.attrs)
    return eq


def sharpe(trades: pd.DataFrame, **kw) -> float:
    """Annualised Sharpe of the book's DAILY returns.

    Daily, not per-bar: a per-bar Sharpe annualised by sqrt(390*252) is a number
    that assumes minute returns are independent, and they are not.
    """
    r = portfolio_returns(trades, **kw)
    if len(r) < 3:
        return float("nan")
    daily = r.resample("1D").sum()
    daily = daily[daily != 0.0]  # non-trading days are not observations
    if len(daily) < 2 or daily.std(ddof=1) == 0:
        return float("nan")
    return float(daily.mean() / daily.std(ddof=1) * np.sqrt(TRADING_DAYS))


def max_drawdown(trades: pd.DataFrame, **kw) -> float:
    """Worst peak-to-trough fall of the marked-to-market book, as a negative fraction."""
    eq = equity_curve(trades, **kw)
    if eq.empty:
        return 0.0
    return float((eq / eq.cummax() - 1.0).min())


# ------------------------------------------------------------------ reporting

def summarise(trades: pd.DataFrame, by: str | list[str] | None = None) -> pd.DataFrame:
    """One row of headline stats per group (or one row overall if by is None).

    Every row is scored against the SAME capital -- the whole book's -- so the rows
    can be compared to each other and to the overall line. Letting each group derive
    its own capital from its own peak concurrency made them incomparable: a pair that
    never ran more than one position at a time was scored on $10k while a pair running
    three was scored on $30k, so a pair making $200 on two sequential trades reported a
    higher total return than one making $300 on three simultaneous ones.
    """
    if trades.empty:
        return pd.DataFrame()

    book_capital = portfolio_returns(trades).attrs["capital"]

    def stats(g: pd.DataFrame) -> dict:
        ts = trade_stats(g)
        eq = equity_curve(g, capital=book_capital)
        return {
            "trades": ts["trades"],
            "win_rate": ts["win_rate"],
            "avg_bps": ts["avg_bps"],
            "t_stat": ts["t_stat"],
            "total_return": float(eq.iloc[-1] - 1.0) if not eq.empty else 0.0,
            "sharpe": sharpe(g, capital=book_capital),
            "max_drawdown": max_drawdown(g, capital=book_capital),
        }

    if by is None:
        return pd.DataFrame([{"group": "ALL", **stats(trades)}])

    rows = []
    for key, group in trades.groupby(by):
        label = key if isinstance(key, str) else "-".join(map(str, key))
        rows.append({"group": label, **stats(group)})

    return pd.DataFrame(rows).sort_values("avg_bps", ascending=False)


def report(trades: pd.DataFrame, title: str = "Performance") -> pd.DataFrame:
    """Print the per-pair and overall breakdown. Returns the per-pair table."""
    print(f"\n=== {title} ===")
    if trades.empty:
        print("No completed trades.")
        return pd.DataFrame()

    fmt = {
        "win_rate": "{:.1%}".format,
        "avg_bps": "{:+.2f}".format,
        "t_stat": "{:+.2f}".format,
        "total_return": "{:.2%}".format,
        "sharpe": "{:.2f}".format,
        "max_drawdown": "{:.2%}".format,
    }

    per_pair = summarise(trades, by=["sym1", "sym2"])
    print("\nBy pair:")
    print(per_pair.to_string(index=False, formatters=fmt))

    print("\nOverall:")
    overall = summarise(trades)
    print(overall.to_string(index=False, formatters=fmt))

    eq = equity_curve(trades)
    if not eq.empty:
        print(
            f"\nPortfolio: marked to market bar by bar, "
            f"{eq.attrs['peak_positions']:.0f} positions open at the peak, "
            f"${eq.attrs['capital']:,.0f} of capital."
        )
        print("  (Sharpe and drawdown are of THAT book -- not of trade returns compounded in exit order.)")

    if "exit_reason" in trades.columns:
        print("\nHow trades ended:")
        counts = trades["exit_reason"].value_counts()
        avg = trades.groupby("exit_reason")["ret"].mean() * 1e4
        print(
            pd.DataFrame({"count": counts, "avg_bps": avg})
            .sort_values("count", ascending=False)
            .to_string(formatters={"avg_bps": "{:+.2f}".format})
        )

    return per_pair


def significance(trades: pd.DataFrame) -> None:
    """Is the average return distinguishable from zero, or is it just noise?

    Printed on every run because a mean return without an error bar is not a
    result. With per-trade volatility around 26bps, a few thousand trades give a
    standard error of roughly 1bp -- so any 'edge' under about 2bps is
    indistinguishable from luck no matter how good the equity curve looks.
    """
    if len(trades) < 30:
        print("\nToo few trades to say anything about significance.")
        return

    s = trade_stats(trades)
    m, se, t = s["avg_bps"], s["se_bps"], s["t_stat"]

    print("\n=== Is this real? ===")
    print(f"  mean net return : {m:+.2f} bps/trade")
    print(f"  95% interval    : [{m - 1.96*se:+.2f}, {m + 1.96*se:+.2f}] bps")
    print(f"  t-statistic     : {t:.2f}")
    if abs(t) < 2:
        print("  VERDICT: indistinguishable from zero. Not an edge.")
    else:
        print(f"  VERDICT: significant at |t| > 2. {'Positive.' if t > 0 else 'Reliably LOSING.'}")


def plot_equity(trades: pd.DataFrame, title: str = "Equity curve") -> None:
    """Plot the marked-to-market equity curve. Import is local so headless runs work."""
    import matplotlib.pyplot as plt

    eq = equity_curve(trades)
    if eq.empty:
        print("Nothing to plot.")
        return

    dd = eq / eq.cummax() - 1.0

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    ax1.plot(eq.index, eq.values, linewidth=1.2)
    ax1.axhline(1.0, linestyle=":", linewidth=1, color="grey")
    ax1.set_title(f"{title} — {len(trades)} trades, {eq.iloc[-1] - 1:.2%} total, Sharpe {sharpe(trades):.2f}")
    ax1.set_ylabel("Equity (start = 1.0)")
    ax1.grid(alpha=0.3)

    ax2.fill_between(dd.index, dd.values, 0, alpha=0.4, color="firebrick")
    ax2.set_ylabel("Drawdown")
    ax2.set_xlabel("Time")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()
