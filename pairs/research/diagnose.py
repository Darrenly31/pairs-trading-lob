"""Is this universe worth trading, and is the data good enough to tell?

    python diagnose.py                          # the default price file
    python diagnose.py --prices stock_data/financials.csv

Four questions, in the order they can kill you. Run this BEFORE screening: a
screen on bad data will happily hand you pairs.

1. STALENESS. What fraction of "minute bars" are just the previous price
   repeated? A stale bar has a return of exactly zero, and zeros correlate with
   nothing -- so staleness mechanically destroys every correlation, beta and
   variance ratio computed downstream. On the old IEX feed, half of GS's bars
   were stale.

2. THE HORIZON (the Epps effect). Return correlation at 1min, 5min, 30min, a
   session, a week. Correlation between two stocks is systematically attenuated
   at short sampling intervals. If the pair only co-moves at long horizons, an
   intraday strategy is trading a relationship that is not there.

3. THE HEDGE RATIO. Does beta estimated on the past window predict the next
   window? Levels-based and returns-based, side by side. Near-zero persistence
   means the estimator is noise and the "spread" is an artifact of it.

4. REVERSION. Variance ratio of the spread. 1.0 is a random walk with nothing to
   trade at any speed; below ~0.7 means the spread genuinely pulls back.
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd

from pairs.data.fetch import DEFAULT_PRICES
from pairs.research.screen import load_universe, variance_ratio
from pairs.core.signal import BARS_PER_SESSION

BETA_WINDOW = 20 * BARS_PER_SESSION


def load(path: str | None) -> pd.DataFrame:
    if path is None:
        return load_universe()
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    return df.apply(pd.to_numeric, errors="coerce")


def staleness(px: pd.DataFrame) -> pd.Series:
    """Missing bars versus bars that legitimately did not tick. These are different.

    A bar MISSING from the feed gets forward-filled, and the fake bar it leaves
    behind has a return of exactly zero -- that is a data defect, and it drags
    every correlation toward zero by arithmetic.

    A bar that is PRESENT but unchanged is usually just a low-priced stock: BAC
    trades near $59, so one cent is 1.7bp and in a quiet minute it genuinely does
    not move. GS at $1,056 ticks every minute. Judging both by "did the price
    change" would condemn BAC for being cheap.

    Only the first column is a data-quality problem.
    """
    print("\n=== 1. Data quality: missing bars vs bars that just didn't tick ===\n")
    print(f"  {'symbol':<8}{'price':>9}{'MISSING':>10}{'unchanged':>11}   ")

    rows = {}
    for c in sorted(px.columns, key=lambda s: -px[s].isna().mean()):
        missing = float(px[c].isna().mean())          # genuinely absent from the feed
        filled = px[c].ffill()
        unchanged = float((filled.diff() == 0).mean())  # includes the missing ones
        price = float(filled.median())
        rows[c] = missing
        flag = "  <- unusable" if missing > 0.4 else ("  <- thin" if missing > 0.15 else "")
        print(f"  {c:<8}{price:>9,.0f}{missing:>9.1%}{unchanged:>11.1%}{flag}")

    print("\n  MISSING is the one that matters: those bars are forward-filled fakes.")
    print("  'unchanged' is mostly a tick-size artifact and is expected for cheap stocks.")
    return pd.Series(rows)


def epps(px: pd.DataFrame, pairs: list[tuple[str, str]]) -> None:
    print("\n\n=== 2. The horizon: does the pair co-move where you want to trade? ===\n")
    freqs = {"1 min": 1, "5 min": 5, "30 min": 30, "1 session": 390, "1 week": 1950}
    print(f"{'pair':<14}" + "".join(f"{k:>11}" for k in freqs))
    for s1, s2 in pairs:
        d = px[[s1, s2]].dropna()
        cells = []
        for step in freqs.values():
            r = d.iloc[::step].pct_change().dropna()
            cells.append(np.corrcoef(r[s1], r[s2])[0, 1] if len(r) > 30 else np.nan)
        print(f"{s1}-{s2:<9}" + "".join(f"{c:>11.2f}" for c in cells))
    print("\n  Rising left-to-right is the Epps effect: the relationship is WEAKEST at")
    print("  the frequency you most want to trade. Flat means the horizon is fine.")


def beta_persistence(px: pd.DataFrame, pairs: list[tuple[str, str]], w: int = BARS_PER_SESSION) -> None:
    print("\n\n=== 3. The hedge ratio: does past beta predict future beta? ===\n")

    def b_levels(y, x):
        v = np.var(x, ddof=1)
        return np.cov(y, x, ddof=1)[0, 1] / v if v > 1e-12 else np.nan

    def b_returns(y, x):
        ry, rx = np.diff(y) / y[:-1], np.diff(x) / x[:-1]
        v = np.var(rx, ddof=1)
        if v <= 1e-16:
            return np.nan
        return np.cov(ry, rx, ddof=1)[0, 1] / v * (y[-1] / x[-1])

    def persist(b):
        past, nxt = b[:-1], b[1:]
        m = np.isfinite(past) & np.isfinite(nxt)
        return np.corrcoef(past[m], nxt[m])[0, 1] if m.sum() >= 30 else np.nan

    print(f"{'pair':<14}{'levels':>10}{'returns':>10}   verdict")
    for s1, s2 in pairs:
        d = px[[s1, s2]].dropna()
        y, x = d[s1].to_numpy(), d[s2].to_numpy()
        n = len(y) // w
        if n < 30:
            continue
        bl = np.array([b_levels(y[i*w:(i+1)*w], x[i*w:(i+1)*w]) for i in range(n)])
        br = np.array([b_returns(y[i*w:(i+1)*w], x[i*w:(i+1)*w]) for i in range(n)])
        rl, rr = persist(bl), persist(br)
        v = "returns beta is estimable" if rr > 0.3 else ("weak" if rr > 0.15 else "both are noise")
        print(f"{s1}-{s2:<9}{rl:>10.2f}{rr:>10.2f}   {v}")
    print("\n  Near zero means the estimator is noise: the 'spread' it produces is an")
    print("  artifact of the regression, not a property of the two companies.")


def reversion(px: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Variance ratio of the spread, under a FIXED beta.

    It must be a fixed beta. Under a beta re-estimated every bar, the spread
    inherits a d(beta)*x term that is a random walk, and it drags every VR to
    ~1.0 -- including BRK.B against BRK.A, which is the same company at a fixed
    1:1500 conversion and therefore cannot possibly be a random walk. That is why
    the pair is in here: it is the positive control, and any change to this
    function that makes BRK read ~1.0 has broken it. See strategy.signals().
    """
    print("\n\n=== 4. Reversion: is there anything to trade? ===\n")
    print(f"{'pair':<14}" + "".join(f"{'VR('+str(q)+')':>9}" for q in [5, 30, 60, 390]) + "   verdict")
    rows = []
    for s1, s2 in pairs:
        d = px[[s1, s2]].dropna()
        y, x = d[s1], d[s2]
        dy, dx = y.diff(), x.diff()

        # One beta, fitted once on the opening window, held fixed thereafter.
        head = slice(1, BETA_WINDOW)
        var = np.var(dx[head], ddof=1)
        beta = np.cov(dy[head], dx[head], ddof=1)[0, 1] / var if var > 1e-16 else np.nan
        spread = (y - beta * x).dropna()

        vrs = [variance_ratio(spread, q) for q in [5, 30, 60, 390]]
        vr60 = vrs[2]
        verdict = ("strongly mean-reverting" if vr60 < 0.7 else
                   "mildly mean-reverting" if vr60 < 0.9 else "random walk — nothing here")
        print(f"{s1}-{s2:<9}" + "".join(f"{v_:>9.2f}" for v_ in vrs) + f"   {verdict}")
        rows.append({"sym1": s1, "sym2": s2, "vr60": vr60})
    print("\n  1.0 = random walk. Below ~0.7 = the spread genuinely pulls back and is")
    print("  worth the cost of trading, IF the move is bigger than the bid-ask spread.")
    print("\n  BRK.B-BRK.A is the positive control: same company, fixed 1:1500 conversion.")
    print("  If it does not come out strongly mean-reverting, this tool is broken.")
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prices", default=DEFAULT_PRICES)
    ap.add_argument("--pairs", nargs="*", default=[], help="e.g. V:MA GS:MS — default is every pair")
    ap.add_argument("--top", type=int, default=12, help="cap how many pairs to show")
    args = ap.parse_args()

    px = load(args.prices)
    print(f"{args.prices}: {len(px):,} bars, {len(px.columns)} symbols")
    print(f"  {px.index[0].date()} -> {px.index[-1].date()}")

    stale = staleness(px)

    if args.pairs:
        pairs = [tuple(p.split(":")) for p in args.pairs]
    else:
        # Drop anything too stale to say anything about, then take every pair.
        usable = [s for s in sorted(px.columns) if stale[s] < 0.5]
        dropped = [s for s in sorted(px.columns) if stale[s] >= 0.5]
        if dropped:
            print(f"\n  Excluding from the pair analysis (>50% stale): {', '.join(dropped)}")
        pairs = list(itertools.combinations(usable, 2))[: args.top]

    # NOTE: staleness() needs the NaNs, so ffill only after it has run.
    px = px.ffill()
    epps(px, pairs)
    beta_persistence(px, pairs)
    reversion(px, pairs)


if __name__ == "__main__":
    main()
