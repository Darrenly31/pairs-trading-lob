"""Does the screener actually pick pairs that make money?

    python run.py validate
    python run.py validate --hold 120      # score against a 2-hour holding period

Screening is a PREDICTION. `screen.py` looks at the first half of the history and
says "these pairs will revert". This file checks whether that prediction came
true in the second half -- which nothing in the project had ever done.

It matters because the answer turned out to be no. BAC/GS ranked THIRD by the
screener's own criterion (in-sample variance ratio 0.72) and, out of sample, its
spread TRENDS: the forward return from a |z| >= 2 entry is negative at every
horizon. It is a momentum pair being traded as a reversion pair, and it was the
biggest loser in the book.

A screening rule that cannot beat picking pairs at random is not a screening
rule, and everything downstream of it -- the backtest, the fill model, the live
trader -- is then operating on an arbitrary list. So we measure it.

HOW
---
For every pair in the universe:

    in-sample  : compute each candidate CRITERION (variance ratio, cointegration
                 p-value, realised edge, ...) on the first half only.
    out-of-sample: compute the REALISED EDGE on the second half -- the honest,
                 fixed-horizon kind: enter at |z| >= 2, exit H bars later no
                 matter what. No conditional exit, because a conditional exit
                 books the winners and lets the losers run, which flatters any
                 pair you point it at.

Then ask: does the criterion rank pairs the way the future did? Rank correlation,
plus the question that actually matters -- if you had picked the top 3 by this
criterion, what would you have earned versus picking 3 at random?
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.tsa.stattools import coint

from pairs.core.signal import BARS_PER_SESSION, NY, Params, signals
from pairs.research.screen import VR_HORIZON, load_universe, score_pair, variance_ratio

DEFAULT_HOLD = 120  # bars. 2 hours -- the horizon with the most trades that clears.


def forward_edge(
    prices: pd.DataFrame, sym1: str, sym2: str, p: Params, hold: int
) -> tuple[float, float, int]:
    """The honest edge: enter at |z| >= p.entry_z, exit `hold` bars later, no matter what.

    Returns (mean_bps, t_stat, n_trades) on NON-OVERLAPPING trades -- once a
    position is open we cannot open another until it closes, exactly as in real
    life. Overlapping windows would inflate the t-statistic enormously by
    counting the same market move many times.

    This is deliberately NOT the backtest's number. The backtest exits when z
    reverts to zero, which SELECTS the trades that worked and leaves the ones that
    did not to run into the stop or the close. That conditional exit is why the
    strategy looked like it had a ~+7 bps gross edge when a fixed horizon says the
    real figure is under 1 bp intraday.

    Two things this function got wrong, both of which mattered because it is now the
    SOLE selection criterion in screen.py:

      * It took `entry_z` as its own argument and ignored `p.entry_z`. Every caller
        omitted it, so `run.py screen --entry-z 3` printed "entry |z| >= 3.0" and
        then went right on ranking at 2.0. The threshold now comes from Params, so
        there is exactly one place it can be set.

      * It counted rows, so a trade opened near the close ran straight through the
        overnight gap -- 22% of V/MA's "trades" were held across a session break,
        one of them for 19.5 hours, all booked as a 120-bar hold. `Params.flat_by_close`
        is True and the calibrator only takes intraday round trips, so the criterion
        was scoring a strategy that cannot be traded. Trades that cannot close in the
        same session are now skipped.
    """
    try:
        s = signals(prices, sym1, sym2, p).dropna(subset=["z", "beta"])
    except (ValueError, KeyError):
        return float("nan"), float("nan"), 0

    z = s["z"].to_numpy()
    b = s["beta"].to_numpy()
    y = s[sym1].to_numpy()
    x = s[sym2].to_numpy()
    n = len(z)

    # Which session each bar belongs to. A trade may not span two of them.
    day = s.index.tz_convert(NY).normalize().to_numpy()

    rets: list[float] = []
    i = 0
    while i < n - hold - 2:
        zi, bi = z[i], b[i]
        # Same gate as the live entry: no entry past the stop, and a non-positive
        # beta means the pair has stopped moving together at all.
        if not (np.isfinite(zi) and np.isfinite(bi) and bi > 0 and p.entry_z <= abs(zi) < p.stop_z):
            i += 1
            continue

        e, xt = i + 1, i + 1 + hold   # decided on bar i, filled on bar i+1
        if p.flat_by_close and day[xt] != day[e]:
            i += 1                    # we could not hold this to its exit. Skip it.
            continue

        side = 1 if zi <= -p.entry_z else -1
        notional = abs(y[e]) + abs(bi * x[e])
        if notional > 0:
            entry_spread = y[e] - bi * x[e]
            exit_spread = y[xt] - bi * x[xt]
            r = side * (exit_spread - entry_spread) / notional * 1e4
            if np.isfinite(r):
                rets.append(float(r))
        i = xt   # flat again only after the exit: no overlapping trades

    if len(rets) < 30:
        return float("nan"), float("nan"), len(rets)

    r = np.array(rets)
    se = r.std(ddof=1) / np.sqrt(len(r))
    return float(r.mean()), float(r.mean() / se) if se > 0 else float("nan"), len(r)


def criteria(px_in: pd.DataFrame, daily: pd.DataFrame, s1: str, s2: str, p: Params, hold: int) -> dict | None:
    """Every candidate screening rule, all computed on the IN-SAMPLE half only."""
    base = score_pair(px_in, daily, s1, s2)
    if base is None:
        return None

    # The screener's variance ratio is measured at a fixed 60 bars, which is not
    # the horizon we trade. Measure it at the holding period too, and see whether
    # matching the horizon to the trade helps.
    beta = base["beta"]
    spread = (px_in[s1] - beta * px_in[s2]).dropna()

    in_edge, in_t, in_n = forward_edge(px_in, s1, s2, p, hold)

    return {
        "sym1": s1,
        "sym2": s2,
        "vr_60": base["var_ratio"],
        "vr_hold": variance_ratio(spread, hold),
        "coint_p": base["coint_p"],
        "in_edge_bps": in_edge,
        "in_t": in_t,
        "in_trades": in_n,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hold", type=int, default=DEFAULT_HOLD, help="holding period in bars")
    ap.add_argument("--window", type=int, default=5 * BARS_PER_SESSION, help="z-score window")
    ap.add_argument("--entry-z", type=float, default=2.0)
    ap.add_argument("--top", type=int, default=3, help="how many pairs a screen would keep")
    args = ap.parse_args()

    p = Params(window=args.window, entry_z=args.entry_z)

    px = load_universe()
    split_i = len(px) // 2
    split = px.index[split_i]
    px_in = px.loc[:split]

    # The out-of-sample half needs a run-in so the rolling windows are warm.
    warmup = max(p.beta_window, p.window)
    px_out = px.iloc[max(0, split_i - warmup):]

    syms = sorted(px.columns)
    daily = px_in.resample("1D").last().dropna()

    print(f"Universe : {len(syms)} symbols -> {len(syms)*(len(syms)-1)//2} pairs")
    print(f"In-sample: {px.index[0].date()} -> {split.date()}   (criteria measured here)")
    print(f"Out      : {split.date()} -> {px.index[-1].date()}   (edge measured here)")
    print(f"Holding  : {args.hold} bars, entry at |z| >= {args.entry_z}, z-window {args.window}\n")

    rows = []
    for s1, s2 in itertools.combinations(syms, 2):
        c = criteria(px_in, daily, s1, s2, p, args.hold)
        if c is None:
            continue
        out_edge, out_t, out_n = forward_edge(px_out, s1, s2, p, args.hold)
        c |= {"out_edge_bps": out_edge, "out_t": out_t, "out_trades": out_n}
        rows.append(c)
        print(f"  {s1}/{s2:<7} in {c['in_edge_bps']:+6.2f}  ->  out {out_edge:+6.2f} bps  ({out_n} trades)")

    df = pd.DataFrame(rows).dropna(subset=["out_edge_bps"])
    if len(df) < 5:
        raise SystemExit("\nToo few scorable pairs to validate anything.")

    print(f"\n{'='*68}\nDOES THE CRITERION PREDICT THE FUTURE?\n{'='*68}")
    print(f"\n{len(df)} pairs with a measurable out-of-sample edge.")
    print("Rank correlation with the realised out-of-sample edge (Spearman).")
    print("A screening rule is only worth having if this is clearly positive.\n")

    # Lower variance ratio and lower p-value are supposed to be BETTER, so negate
    # them to put every criterion on the same "higher is better" footing.
    tests = {
        "variance ratio @60 bars (what screen.py uses)": -df["vr_60"],
        f"variance ratio @{args.hold} bars (horizon-matched)": -df["vr_hold"],
        "cointegration p-value (daily)": -df["coint_p"],
        "in-sample realised edge": df["in_edge_bps"],
    }

    print(f"  {'criterion':<48}{'rho':>8}{'p':>9}")
    print(f"  {'-'*48}{'-'*8}{'-'*9}")
    best = None
    for name, series in tests.items():
        ok = series.notna() & df["out_edge_bps"].notna()
        if ok.sum() < 5:
            print(f"  {name:<48}{'n/a':>8}")
            continue
        rho, pv = spearmanr(series[ok], df["out_edge_bps"][ok])
        flag = "  <-- predicts" if rho > 0 and pv < 0.10 else ""
        print(f"  {name:<48}{rho:>+8.2f}{pv:>9.3f}{flag}")
        if best is None or rho > best[1]:
            best = (name, rho)

    # The question that actually pays: what would each rule have EARNED?
    print(f"\n{'='*68}\nWHAT WOULD EACH RULE HAVE EARNED?\n{'='*68}")
    print(f"\nPick the top {args.top} pairs by each criterion, in-sample.")
    print(f"Then look at what those pairs actually did out of sample.\n")

    print(f"  {'rule':<48}{'out edge':>10}{'picks':>7}")
    print(f"  {'-'*48}{'-'*10}{'-'*7}")
    for name, series in tests.items():
        ok = series.notna()
        if ok.sum() < args.top:
            continue
        picks = df[ok].assign(_s=series[ok]).nlargest(args.top, "_s")
        got = picks["out_edge_bps"].mean()
        names = ",".join(f"{a}/{b}" for a, b in zip(picks.sym1, picks.sym2))
        print(f"  {name:<48}{got:>+9.2f}b {args.top:>6}")
        print(f"      -> {names}")

    universe_mean = df["out_edge_bps"].mean()
    print(f"\n  {'ALL pairs (i.e. no screening at all)':<48}{universe_mean:>+9.2f}b {len(df):>6}")
    print(f"  {'best possible (perfect hindsight)':<48}"
          f"{df.nlargest(args.top, 'out_edge_bps')['out_edge_bps'].mean():>+9.2f}b {args.top:>6}")

    print(f"\n{'='*68}")
    print("READ IT LIKE THIS. If a rule's out-of-sample edge is no better than the")
    print("'ALL pairs' line, the rule is adding nothing: you would have done just as")
    print("well throwing a dart. Screening is only worth its complexity if it beats")
    print("that line, and beats it by more than the spread of the noise.")

    out = "results/validation.csv"
    df.to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
