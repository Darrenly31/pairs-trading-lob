"""Run the strategy over historical minute bars and write out the trades.

    python screen.py                       # pick pairs (on the in-sample half)
    python backtest.py                     # score them (on the out-of-sample half)
    python backtest.py --all --plot        # whole history, with an equity curve
    python backtest.py --entry-z 2.5

Out-of-sample by default
------------------------
screen.py chooses pairs using only the FIRST half of the history. This file
scores them on the SECOND half, which the screener never saw. That is the
default and it is the only number worth believing: a pair evaluated on the same
data that selected it will always look good, and that is exactly how a pairs
project ends up trading noise. `--in-sample` and `--all` exist for diagnosis,
not for deciding anything.

Execution model
---------------
A signal is read off the close of bar t and filled at the close of bar t+1, so
the backtest never trades on a price it could not have seen. The exception is the
forced close at the end of a session, which fills on that session's last bar --
the equivalent of a market-on-close order.

Execution
---------
Charged as `entry_exec_bps` on the way in and `exit_exec_bps` on the way out, both
in bps of gross notional and both SIGNED: negative when we cross the spread and
pay it, positive when we rest an order and are paid it.

The defaults (-2.15 each, so -4.3 bps round trip) are what it costs to TAKE
liquidity on both legs, measured from the real NBBO in stock_data/ticks/. That is
what the strategy has always done, and it is why it has never made money: the
round trip costs ~4.3 bps and the signal is worth about 1.4 bps at a two-hour
hold. There is no window, threshold or holding period at which taking clears.

    python run.py backtest --post-entry

models resting the entry order instead of crossing, using the number `run.py
calibrate` measures against the recorded tape. That is a MODEL, not a backtest,
and the printout says so. It takes the strategy from -2.47 bps (t = -5.27,
reliably losing) to +0.65 bps (t = +1.40, not distinguishable from zero) -- which
is progress, and is not yet an edge.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from pairs.core import metrics
from pairs.research.screen import load_universe
from pairs.core.signal import Params, entry_signal, exit_reason, signals, trade_pnl

PAIRS_IN = "results/pairs.csv"
TRADES_OUT = "results/trades.csv"

# What a POSTED entry is worth, in bps of notional, measured by `run.py calibrate`
# against the recorded tape across 25 sessions and 100 real round trips: we rest a
# limit order at the touch on both legs, are paid the spread on whichever fills, and
# cross the spread on whichever has not filled 30 seconds after the first one did.
#
# It is +0.97 and not the +4.3 you would get by assuming both legs always rest
# passively, because THE LEGGING IS THE COST. Both legs have to be filled within
# seconds of each other or we are sitting on an unhedged single stock, and on the
# real tape that only happens 23% of the time. The other 74% we chase, giving back
# the half-spread on one leg. Posting still beats taking (-2.15) -- by ~3.1 bps, not
# by the ~4.3 the naive arithmetic promises.
#
# It is a MODEL, not a backtest. `run.py calibrate` replays real quotes and trades
# and is the honest measurement; this constant carries its average into the
# full-history run so we can get a bigger sample. Re-derive it, do not tune it --
# and re-derive it whenever the pair list changes.
POSTED_ENTRY_BPS = +0.97


def load_pairs(path: str) -> list[tuple[str, str]]:
    """Pairs come from screen.py, never from a hardcoded list.

    A pair you picked by hand is a pair you picked because it looked good, which
    is the same data-snooping problem the screener exists to control for.
    """
    if not os.path.exists(path):
        raise SystemExit(f"No {path}. Run:  python run.py screen")

    df = pd.read_csv(path)
    if "survived" in df.columns and not df["survived"].any():
        print(
            "!! WARNING: none of these pairs beat the screener's noise control.\n"
            "!! Whatever comes out below is being measured on pairs that are not\n"
            "!! distinguishable from randomly generated ones. It is a dry run of the\n"
            "!! machinery, not a result.\n"
        )
    return list(zip(df["sym1"], df["sym2"]))


def backtest_pair(prices: pd.DataFrame, sym1: str, sym2: str, p: Params) -> list[dict]:
    """Walk one pair bar by bar and return its completed trades."""
    s = signals(prices, sym1, sym2, p)

    px1 = s[sym1].to_numpy()
    px2 = s[sym2].to_numpy()
    beta = s["beta"].to_numpy()
    z = s["z"].to_numpy()
    session_end = s["session_end"].to_numpy()
    times = s.index
    n = len(s)

    trades: list[dict] = []
    position = 0
    entry_i = 0
    entry_beta = np.nan
    entry_z = np.nan

    for i in range(n):
        if position != 0:
            reason = exit_reason(position, z[i], i - entry_i, bool(session_end[i]), p)
            if reason is None:
                continue

            # Fill on the next bar, except a session-end close which fills right here.
            fill = i if (reason == "session_end" or i + 1 >= n) else i + 1
            pnl, notional, ret = trade_pnl(
                position, entry_beta, px1[entry_i], px2[entry_i], px1[fill], px2[fill], p
            )
            trades.append(
                {
                    "sym1": sym1,
                    "sym2": sym2,
                    "position": "LONG" if position == 1 else "SHORT",
                    "entry_time": times[entry_i],
                    "exit_time": times[fill],
                    "bars_held": fill - entry_i,
                    "beta": entry_beta,
                    "entry_z": entry_z,
                    "exit_z": z[i],
                    "entry_px1": px1[entry_i],
                    "entry_px2": px2[entry_i],
                    "exit_px1": px1[fill],
                    "exit_px2": px2[fill],
                    "notional": notional,
                    "pnl": pnl,
                    "ret": ret,
                    "exit_reason": reason,
                }
            )
            position = 0
            continue

        # Flat: look for an entry. Never open a position we would have to fill
        # on the other side of an overnight gap.
        if i + 1 >= n or (session_end[i] and p.flat_by_close):
            continue

        side = entry_signal(z[i], beta[i], p)
        if side != 0:
            position = side
            entry_i = i + 1        # decided on bar i, filled on bar i+1
            entry_beta = beta[i]   # frozen for the life of the trade
            entry_z = z[i]

    return trades


def run(prices: pd.DataFrame, pairs: list[tuple[str, str]], p: Params) -> pd.DataFrame:
    all_trades: list[dict] = []
    for sym1, sym2 in pairs:
        missing = [s for s in (sym1, sym2) if s not in prices.columns]
        if missing:
            print(f"  {sym1}-{sym2:<6} skipped, not in the price data: {', '.join(missing)}")
            continue

        trades = backtest_pair(prices, sym1, sym2, p)
        all_trades.extend(trades)
        avg = np.mean([t["ret"] for t in trades]) if trades else 0.0
        print(f"  {sym1}-{sym2:<10} {len(trades):>5} trades, avg {avg*1e4:+6.2f} bps")

    return pd.DataFrame(all_trades)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default=PAIRS_IN, help="pairs chosen by screen.py")
    ap.add_argument("--out", default=TRADES_OUT, help="where to write completed trades")
    ap.add_argument("--plot", action="store_true", help="show the equity curve")

    period = ap.add_mutually_exclusive_group()
    period.add_argument("--in-sample", action="store_true", help="the half screen.py selected on (for diagnosis only)")
    period.add_argument("--all", action="store_true", help="the whole history")

    d = Params()
    ap.add_argument("--window", type=int, default=d.window)
    ap.add_argument("--beta-window", type=int, default=d.beta_window)
    ap.add_argument("--entry-z", type=float, default=d.entry_z)
    ap.add_argument("--exit-z", type=float, default=d.exit_z)
    ap.add_argument("--stop-z", type=float, default=d.stop_z)
    ap.add_argument("--max-hold", type=int, default=d.max_hold)
    ap.add_argument("--entry-exec-bps", type=float, default=d.entry_exec_bps,
                    help="execution on entry, bps of notional. NEGATIVE = we pay (take), "
                         "POSITIVE = we are paid (post). Default is the measured cost of taking.")
    ap.add_argument("--exit-exec-bps", type=float, default=d.exit_exec_bps,
                    help="execution on exit, same sign convention")
    ap.add_argument("--post-entry", action="store_true",
                    help="model a POSTED entry using the numbers measured by `run.py calibrate`")
    ap.add_argument("--hold-overnight", action="store_true", help="do not flatten at the close")
    args = ap.parse_args()

    entry_exec = args.entry_exec_bps
    if args.post_entry:
        entry_exec = POSTED_ENTRY_BPS

    p = Params(
        window=args.window, beta_window=args.beta_window, entry_z=args.entry_z,
        exit_z=args.exit_z, stop_z=args.stop_z, max_hold=args.max_hold,
        entry_exec_bps=entry_exec, exit_exec_bps=args.exit_exec_bps,
        flat_by_close=not args.hold_overnight,
    )

    prices = load_universe()
    split = prices.index[len(prices) // 2]
    if args.all:
        period_name = "FULL HISTORY (in-sample contaminated)"
    elif args.in_sample:
        prices, period_name = prices.loc[:split], "IN-SAMPLE (the half screen.py selected on)"
    else:
        # The beta and z-score windows need history, so keep a warm-up run-in
        # before the split rather than starting cold on the holdout.
        warmup = max(p.beta_window, p.window)
        start = prices.index[max(0, prices.index.get_loc(split) - warmup)]
        prices, period_name = prices.loc[start:], "OUT-OF-SAMPLE (never seen by screen.py)"

    pairs = load_pairs(args.pairs)
    print(f"Period : {period_name}")
    print(f"Bars   : {len(prices):,}  ({prices.index[0].date()} -> {prices.index[-1].date()})")
    print(f"Pairs  : {', '.join(f'{a}-{b}' for a, b in pairs)}")
    total = p.entry_exec_bps + p.exit_exec_bps
    verb = "PAY" if total < 0 else "EARN"
    print(f"Exec   : entry {p.entry_exec_bps:+.2f} bps, exit {p.exit_exec_bps:+.2f} bps "
          f"-> {verb} {abs(total):.2f} bps round trip")
    print(f"         ({'POSTED entry — a model, see run.py calibrate' if p.entry_exec_bps > 0 else 'taking liquidity on both legs'})\n")

    trades = run(prices, pairs, p)
    if trades.empty:
        print("\nNo trades generated.")
        return

    trades.sort_values("entry_time").to_csv(args.out, index=False)
    print(f"\nWrote {len(trades):,} trades to {args.out}")

    metrics.report(trades, title=period_name)
    metrics.significance(trades)
    if args.plot:
        metrics.plot_equity(trades, title=f"Equity — {period_name}")


if __name__ == "__main__":
    main()
