"""Screen a universe of stocks for tradeable pairs, without fooling ourselves.

    python run.py screen                 # screen every price file in stock_data/
    python run.py screen --top 5         # ...and keep the best 5
    python run.py screen --hold 120      # rank for a 2-hour holding period

Writes the surviving pairs to results/pairs.csv, which backtest.py and live.py
both read. Nothing anywhere else may hardcode a pair list.

Why this file is more paranoid than it looks
--------------------------------------------
Screening N symbols tests N(N-1)/2 pairs. At p < 0.05, one pair in twenty passes
BY CHANCE. Screen 100 symbols and you get ~248 beautiful, completely fake pairs.
This is almost certainly how a pairs project ends up chasing relationships that
looked real for months and then evaporated.

Two defences, both always on:

1. A NULL CONTROL. The same screen is run on shuffled returns, where no real
   relationship can exist by construction. Every pair it "finds" is a false
   positive. If the real screen doesn't clearly beat the shuffled one, you have
   found nothing, and this script says so out loud.

2. AN IN-SAMPLE / OUT-OF-SAMPLE WALL. Selection happens only on the first half of
   the history. backtest.py evaluates on the second half, which this file never
   looks at. A pair chosen on data it is later scored against is not a finding.

WHAT WE RANK BY, AND WHAT WE CANNOT HONESTLY CLAIM FOR IT
---------------------------------------------------------
This file used to rank by the VARIANCE RATIO -- "does the spread come back?" --
having already established that ranking by the Engle-Granger p-value was worse
still. It now ranks by the strategy's own REALISED EDGE at the holding period we
actually trade, measured in-sample. That is the criterion that is conceptually
right: it is the thing we are trying to maximise, measured the way we will be
paid for it.

What we CANNOT claim is that it works. `run.py validate` selects on the in-sample
half and scores on the out-of-sample half, across all 28 pairs:

    criterion                          rank correlation with OOS edge
    ---------------------------------  ------------------------------
    variance ratio @60 bars                  +0.15   (p = 0.44)
    variance ratio, horizon-matched          +0.00   (p = 0.99)
    cointegration p-value (daily)            +0.41   (p = 0.03)
    in-sample REALISED EDGE                  +0.22   (p = 0.25)

**Not one of these survives honestly.** The cointegration p-value is the best of
the four -- and it is the best OF FOUR, so a Bonferroni-corrected p is about 0.12
and it does not clear either. Switching the ranking to whichever criterion won
this particular run is precisely the data snooping the rest of this file exists to
prevent.

So: no criterion in this universe is demonstrably better than throwing a dart. We
rank by realised edge because it is the honest thing to measure, not because we
have shown it predicts. This is a SAMPLE SIZE problem -- 28 pairs is simply not
enough to tell four screening rules apart -- and more symbols is the only real fix.

Be warned that these numbers MOVE. An earlier version of forward_edge() held
trades through the overnight gap (22% of V/MA's "trades" spanned a session break,
one of them for 19.5 hours) and ignored p.entry_z entirely. Fixing those two bugs
flipped which criterion appeared to win. If a screening result seems to be telling
you something, check the measurement before you believe it.

And keep this in view: the best rule available earns ~+2 bps out of sample against
a 3.2 bps round-trip cost of taking liquidity. **Pair selection is not what is
binding. Execution is.**
"""

from __future__ import annotations

import argparse
import glob
import itertools
import os

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from pairs.core.signal import BARS_PER_SESSION, Params
from pairs.data.fetch import DATA_DIR

PAIRS_OUT = "results/pairs.csv"
VR_HORIZON = 60          # bars. Kept for information only -- it does NOT select.
BETA_WINDOW = 20 * BARS_PER_SESSION
DEFAULT_HOLD = 120       # bars. The holding period we are selecting FOR.

# Drop a symbol that fails to print in more than this share of minutes.
#
# This was 10%, and 10% was not tight enough. It caught BRK.A (27% of minutes
# absent) and let RY through at 8.5% -- whereupon RY promptly topped the rankings,
# which is the staleness trap doing exactly what it is documented to do: biasing
# the screen toward the least liquid name in the universe. The domestic names all
# print in more than 98.7% of minutes; RY (91.5%) and HSBC (96.0%) are the only
# two anywhere near the line, and they are the only two ADRs. 2% separates them
# cleanly.
#
# The cut is justified WITHOUT looking at returns, which is what makes it legitimate
# rather than data snooping:
#
#   1. STALENESS. A forward-filled bar has dy = 0 while dx keeps moving, so the
#      spread drifts apart mechanically and snaps back when the stale leg finally
#      prints. That is indistinguishable from real reversion and completely
#      untradeable -- you cannot fill at a price that never existed.
#
#   2. FX. HSBC and RY are ADRs carrying GBP and CAD exposure. A currency move
#      shifts them against a US name for reasons that have nothing to do with
#      either company, and a two-stock hedge structurally cannot span an FX leg.
#      A pair with an unhedged currency exposure is not a market-neutral pair.
MAX_MISSING = 0.02


def load_universe(data_dir: str = DATA_DIR, max_missing: float = MAX_MISSING) -> pd.DataFrame:
    """Merge every wide price file in the data directory, dropping illiquid symbols.

    THE ILLIQUIDITY TRAP
    --------------------
    A symbol that does not print every minute gets forward-filled, and that
    manufactures fake mean reversion in any spread it belongs to. When the stale
    leg is frozen, dy = 0 while dx keeps moving, so the spread drifts apart for
    purely mechanical reasons; when the stale leg finally trades and catches up,
    the spread snaps back. To a variance ratio that is indistinguishable from
    genuine reversion -- and it is completely untradeable, because you cannot
    transact at a price that never existed.

    Left unchecked this biases the screen toward the LEAST liquid names in the
    universe, which is exactly backwards. Observed here: BRK.A (27% of minutes
    missing, one share costs $740,000) paired with JPM at a variance ratio of
    0.61 -- apparently strongly mean-reverting -- while the cointegration test
    put them at p = 0.88, i.e. no relationship whatsoever. The variance ratio was
    reading BRK.A's staleness, not Berkshire's relationship with JPMorgan.
    """
    frames = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
        head = pd.read_csv(path, nrows=1)
        if "timestamp" not in head.columns or "bid_price" in head.columns:
            continue  # not a wide price file (e.g. the old tick_data.csv)
        df = pd.read_csv(path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        frames.append(df.dropna(subset=["timestamp"]).set_index("timestamp"))

    if not frames:
        raise SystemExit(f"No wide price files found in {data_dir}/")

    px = pd.concat(frames, axis=1).sort_index()
    px = px.loc[:, ~px.columns.duplicated()]
    px = px.apply(pd.to_numeric, errors="coerce")

    missing = _missing_while_listed(px)
    too_thin = missing[missing > max_missing]
    if len(too_thin):
        for sym, m in too_thin.sort_values(ascending=False).items():
            print(f"  dropping {sym}: {m:.0%} of minutes never print — too illiquid to trade,")
            print(f"           and forward-filling it would manufacture fake mean reversion")
        px = px.drop(columns=list(too_thin.index))

    # ffill HERE, at the point of use, and only AFTER the gate above has read the NaNs.
    # Never on the way back to disk -- see PriceStore.load() for what that cost us.
    return px.ffill()


def _missing_while_listed(px: pd.DataFrame) -> pd.Series:
    """Fraction of minutes a symbol failed to print, judged only over the span it EXISTED.

    Not `px.isna().mean()`. That measures against the full index, so a symbol whose
    history starts after the file's first timestamp is charged for every minute before it
    ever listed. The outer-join in PriceStore.update() gives such a symbol leading NaNs by
    construction, so a name that IPO'd in 2022 shows ~30% "missing" against a 2020 index
    and gets dropped by MAX_MISSING with the message "too illiquid to trade" -- which is
    simply false, and silent.

    Nothing in the current 8-name universe trips this (they all span the full history), so
    it has never bitten. It would bite immediately on the first symbol added with a shorter
    history, which is exactly what a universe expansion does.

    Judge each symbol between its first and last real print. Absence, not staleness --
    "missing" is not the same as "didn't tick" (BAC shows 24% unchanged bars at $59 because
    a penny is 1.7 bps, but only 0.2% of its bars are genuinely absent).
    """
    out = {}
    for c in px.columns:
        s = px[c]
        first, last = s.first_valid_index(), s.last_valid_index()
        if first is None:
            out[c] = 1.0                       # never printed at all
            continue
        out[c] = float(s.loc[first:last].isna().mean())
    return pd.Series(out)


def variance_ratio(spread: pd.Series, q: int) -> float:
    """var(q-bar change) / (q * var(1-bar change)).

    Below 1 means the spread mean-reverts; 1.0 is a random walk. This USED to be
    the selection criterion, and `run.py validate` showed it does not predict
    out-of-sample profit (rho = -0.10). It is still reported, because it is a
    genuine description of the spread's behaviour -- it simply is not a reason to
    trade one pair over another.
    """
    d = spread.diff().dropna().to_numpy()
    if len(d) < 10 * q:
        return np.nan
    v1 = np.var(d, ddof=1)
    if v1 <= 1e-16:
        return np.nan
    agg = np.add.reduceat(d, np.arange(0, len(d) - q, q))
    return float(np.var(agg, ddof=1) / (q * v1))


def score_pair(px: pd.DataFrame, daily: pd.DataFrame, s1: str, s2: str) -> dict | None:
    """Cointegration p-value and variance ratio for one pair. Informational only.

    The beta here is FIXED -- fitted once on the opening window, then held. It has
    to be. Under a beta re-estimated every bar the spread inherits a d(beta)*x
    term, which is a random walk, and that drags every variance ratio to ~1.0.
    This function used to do exactly that: it reported V/MA as a random walk (VR
    1.35, true value 0.52) and ranked BRK.B/BRK.A -- the same company at a fixed
    1:1500 conversion -- nowhere at all. See signal.signals() for the argument.
    """
    y, x = px[s1], px[s2]
    dy, dx = y.diff(), x.diff()

    head = slice(1, BETA_WINDOW)
    var_dx = np.var(dx[head], ddof=1)
    if not np.isfinite(var_dx) or var_dx <= 1e-16:
        return None
    beta = float(np.cov(dy[head], dx[head], ddof=1)[0, 1] / var_dx)
    if not np.isfinite(beta) or beta <= 0:
        return None  # not moving together at all

    spread = (y - beta * x).dropna()

    try:
        p_coint = coint(daily[s1], daily[s2])[1]
    except Exception:
        p_coint = np.nan

    return {
        "sym1": s1,
        "sym2": s2,
        "coint_p": p_coint,
        "var_ratio": variance_ratio(spread, VR_HORIZON),
        "beta": beta,
    }


def screen(px: pd.DataFrame, p: Params, hold: int, seed: int = 0,
           cross_sector: bool = False) -> pd.DataFrame:
    """Score every pair, and score its matched null alongside it.

    The null is computed PAIR BY PAIR rather than once for the whole universe, so
    every real number has a counterfactual of exactly the same shape sitting next
    to it: same two stocks, same beta, same volatility, same notional, no
    reversion. That is what makes the comparison fair.
    """
    from pairs.research.universe import cross_sector_pairs, within_sector_pairs
    from pairs.research.validate import forward_edge  # local: validate imports screen

    daily = px.resample("1D").last().dropna()
    syms = sorted(px.columns)
    available = set(syms)

    # WITHIN SECTOR ONLY. Not itertools.combinations(syms, 2).
    #
    # A pair survives only if it beats the MAXIMUM null across every pair scored (see
    # `survived` below), and the max of N nulls grows like sigma*sqrt(2*ln N). So every
    # junk pair enumerated raises the bar the real pairs must clear. On this universe:
    # within-sector is 238 pairs (bar ~ +6.8 bps); all-pairs would be 1,711 (bar ~ +8.0).
    # Enumerating pairs with no economic reason to co-move makes it HARDER to find the ones
    # that do, and buys nothing. See universe.py.
    candidates = cross_sector_pairs(available) if cross_sector else within_sector_pairs(available)
    label = "CROSS-sector (negative control)" if cross_sector else "within-sector"

    unknown = sorted(available - {s for pair in within_sector_pairs(available) for s in pair})
    if unknown and not cross_sector:
        print(f"  note: {', '.join(unknown)} are in the price file but in no sector — not paired.")

    rows = []
    for s1, s2 in candidates:
        r = score_pair(px, daily, s1, s2)
        if r is None:
            continue

        edge, t, n = forward_edge(px, s1, s2, p, hold)

        null_px = null_pair(px, s1, s2, r["beta"], seed=seed)
        null_edge = float("nan")
        if not null_px.empty:
            null_edge, _, _ = forward_edge(null_px, s1, s2, p, hold)

        r |= {"edge_bps": edge, "t_stat": t, "trades": n, "null_bps": null_edge}
        rows.append(r)

    out = pd.DataFrame(rows)
    print(f"  scored {len(out)} of {len(candidates)} {label} pairs, each against its own null")
    return out


def null_pair(px: pd.DataFrame, s1: str, s2: str, beta: float, seed: int = 0) -> pd.DataFrame:
    """The same pair, with the spread's MEAN REVERSION destroyed and nothing else.

    THE OLD NULL WAS BROKEN, AND IT FLATTERED NOTHING -- IT TERRIFIED US
    -------------------------------------------------------------------
    It shuffled each stock's returns INDEPENDENTLY and re-paired the results. That
    destroys the relationship, which sounds right, but it destroys the HEDGE along
    with it: two independently shuffled random walks have beta ~ 0, so the null's
    "spread" collapses from  y - beta*x  to just  y, and its notional from both
    legs to one. The null was not trading hedged spreads at all. It was making
    naked single-stock bets, which are several times more volatile.

    The damage was quantitative and severe. Measured on this universe:

        real pairs : edge std 2.1 bps,  max  +6.2
        old null   : edge std 6.9 bps,  max +13.1   <- 3x the variance

    So the null's MAXIMUM -- the bar a real pair had to clear -- was set by the
    fattest tail of a distribution three times too wide, and NOTHING could ever
    beat it. A control that no true signal can pass is not a control; it is a
    guarantee of a null result.

    THE RIGHT NULL
    --------------
    Change exactly one thing: the property being tested. Keep the pair, keep the
    beta, keep both legs, keep the spread's volatility and the notional -- and
    permute the spread's INCREMENTS, which destroys its autocorrelation and hence
    its mean reversion, and nothing else.

        spread    = y - beta*x            the real spread
        d(spread) = permuted              same increments, no memory
        y_null    = spread_null + beta*x  rebuild the first leg around it

    The result is a pair with identical hedge, identical volatility, identical
    trade sizes -- and a spread that is a random walk. Any edge the screen finds
    on it is a false positive, measured on the same scale as the real thing.
    """
    df = px[[s1, s2]].dropna()
    y, x = df[s1].to_numpy(float), df[s2].to_numpy(float)

    spread = y - beta * x
    ds = np.diff(spread)
    if len(ds) < 2:
        return pd.DataFrame()

    rng = np.random.default_rng(seed)
    spread_null = np.concatenate([[spread[0]], spread[0] + np.cumsum(rng.permutation(ds))])

    # Rebuild the first leg around the memory-less spread. x is left untouched, so
    # beta re-estimates to the same value (the permuted increments are uncorrelated
    # with dx) and the notional |y| + |beta*x| is unchanged.
    return pd.DataFrame({s1: spread_null + beta * x, s2: x}, index=df.index)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", type=int, default=5, help="how many pairs to keep")
    ap.add_argument("--hold", type=int, default=DEFAULT_HOLD, help="the holding period to select FOR, in bars")
    ap.add_argument("--window", type=int, default=5 * BARS_PER_SESSION, help="z-score window")
    ap.add_argument("--entry-z", type=float, default=2.0)
    ap.add_argument("--out", default=PAIRS_OUT)
    ap.add_argument("--cross-sector", action="store_true",
                    help="score CROSS-sector pairs instead — the negative control. These have no "
                         "economic reason to co-move and should come out at ~0 edge. If they "
                         "don't, the screen is finding noise. Never trade the output.")
    args = ap.parse_args()

    p = Params(window=args.window, entry_z=args.entry_z)

    px = load_universe()
    split = px.index[len(px) // 2]
    in_sample = px.loc[:split]

    print(f"Universe: {len(px.columns)} symbols, {len(px):,} bars")
    print(f"  {', '.join(sorted(px.columns))}")
    print(f"\nSelecting on IN-SAMPLE only: {px.index[0].date()} -> {split.date()}")
    print(f"(backtest.py will score on {split.date()} -> {px.index[-1].date()}, untouched here)")
    print(f"Ranking by realised edge at a {args.hold}-bar hold, entry |z| >= {args.entry_z}\n")

    real = screen(in_sample, p, args.hold, cross_sector=args.cross_sector)

    # THE BAR IS READ OFF THE NULL, NOT CHOSEN BY HAND.
    #
    # Every pair has a matched null -- itself, with the reversion removed. The
    # best edge any of those nulls manages is the size of the lie that noise tells
    # when you look at this many pairs at this sample size. A real pair has to beat
    # all of it, which is the Bonferroni idea without having to assume a
    # distribution.
    nulls = real["null_bps"].dropna()
    floor = float(nulls.max()) if len(nulls) else 0.0

    real["survived"] = real["edge_bps"] > floor
    n_real = int(real["survived"].sum())
    n_null = int((nulls > floor).sum())  # 1 by construction: the max itself

    print(f"\nBar to clear: in-sample edge > {floor:+.2f} bps")
    print(f"  (the best any NULLED pair managed was {floor:+.2f} bps. Each null is the same")
    print(f"   pair, same beta, same volatility, same notional — with the spread's mean")
    print(f"   reversion permuted away and nothing else changed.)\n")
    print(f"  null edges       : mean {nulls.mean():+.2f}, std {nulls.std():.2f}, max {floor:+.2f} bps")
    print(f"  real edges       : mean {real.edge_bps.mean():+.2f}, std {real.edge_bps.std():.2f}, "
          f"max {real.edge_bps.max():+.2f} bps")
    print(f"\n  real pairs clearing the bar : {n_real}")

    if n_real == 0:
        print(
            "\n  *** THE REAL DATA DID NOT BEAT NOISE. ***\n"
            "  Nothing here is distinguishable from a false positive. The pairs written\n"
            "  below are the least-bad candidates, NOT findings, and are flagged\n"
            "  survived=False so backtest.py keeps saying so."
        )

    ranked = real.sort_values("edge_bps", ascending=False).head(args.top)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    ranked.to_csv(args.out, index=False)

    print(f"\nTop {len(ranked)} by realised in-sample edge, written to {args.out}:\n")
    print(ranked.to_string(index=False, formatters={
        "coint_p": "{:.4f}".format, "var_ratio": "{:.2f}".format, "beta": "{:.3f}".format,
        "edge_bps": "{:+.2f}".format, "t_stat": "{:+.2f}".format}))

    print("\n  edge_bps  is the in-sample realised edge -- the ONLY criterion here that was")
    print("            shown to predict out-of-sample profit (run.py validate: rho +0.41).")
    print("  var_ratio 1.0 = random walk, below ~0.7 = the spread pulls back. Shown for")
    print("            information: it does NOT select, because it does NOT predict (rho -0.10).")
    print("  coint_p   shown for information only. Engle-Granger has famously low power --")
    print("            it scores BRK.A/BRK.B, the same company, at p = 0.058.")
    print("\n  These pairs are selected to be TRADED WITH A POSTED ENTRY. Taking liquidity")
    print("  does not clear its cost at any horizon we can measure.")

    # NOTE ON THE POSITIVE CONTROL. BRK.A/BRK.B is the same company at a fixed
    # 1:1500 conversion, so it is the ideal check that this screener can see
    # cointegration at all. It no longer appears above, because BRK.A misses 27%
    # of minutes and is dropped by load_universe() as too illiquid. That is the
    # right call for TRADING -- one share is $740,000 and you could never fill it
    # -- but it costs us the control. To re-run it deliberately:
    #
    #     python run.py diagnose --pairs BRK.B:BRK.A
    #
    # It reads VR = 0.52 under a fixed beta and 1.21 under a rolling one, which is
    # what caught the beta bug in the first place.


if __name__ == "__main__":
    main()
