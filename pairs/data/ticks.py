"""Quotes and trades at microsecond resolution, for the fill model.

    python run.py ticks                    # sample days across the out-of-sample period
    python run.py ticks --days 40          # more days
    python run.py ticks --symbols V MA     # just these

Why this exists
---------------
The backtest asks "the signal said enter -- what did that cost?" and answers it
with a single constant. That constant is doing enormous work, and it is wrong in
both directions: it assumes we always fill, and it assumes we always pay.

A limit order does neither. It fills only if someone comes to us, and when it
does fill we EARN the spread rather than paying it. Deciding whether that trade
is a good one requires knowing, for a real order resting in a real book: did it
fill, when, at what price, and what did the market do immediately afterwards.

That question can only be answered against the tape. Minute bars cannot see it --
a bar tells you the price at 10:31 but not whether 2,700 shares were queued ahead
of you at the bid, or whether the seller who filled you did so because the price
was about to drop.

QUOTES ALONE ARE NOT ENOUGH
---------------------------
The old stock_data/tick_data.csv held quotes only. Quotes tell you where you may
rest an order; they cannot tell you whether it FILLED. A resting bid is executed
when someone SELLS into it, and that is a trade print. Without trades there is no
queue to drain and no fill to simulate, so this module fetches both.

Sampling, not everything
------------------------
Six years of NBBO quotes for ten symbols is tens of gigabytes and we do not need
it. Microstructure -- how deep the queue is, how often a resting order gets hit,
how far the price moves against you afterwards -- is far more stable across time
than the price series is. So we sample trading days spread evenly across the
out-of-sample period and calibrate on those. The sample is stated in every number
the fill model produces; it is not hidden.
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, time, timedelta, timezone

import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockQuotesRequest, StockTradesRequest

from pairs.data.fetch import DATA_DIR, DEFAULT_PRICES, SIP_DELAY, credentials

TICK_DIR = os.path.join(DATA_DIR, "ticks")

RTH_OPEN = time(9, 30)
RTH_CLOSE = time(16, 0)

# Columns we keep. Everything else Alpaca sends is dropped on arrival -- tick data
# is large enough that carrying unused fields is a real cost.
QUOTE_COLS = ["timestamp", "bid_price", "bid_size", "bid_exchange", "ask_price", "ask_size", "ask_exchange"]
TRADE_COLS = ["timestamp", "price", "size", "exchange"]


def _paths(symbol: str, day: pd.Timestamp) -> tuple[str, str]:
    d = os.path.join(TICK_DIR, symbol)
    stamp = day.strftime("%Y-%m-%d")
    return (
        os.path.join(d, f"{stamp}.quotes.parquet"),
        os.path.join(d, f"{stamp}.trades.parquet"),
    )


def have_day(symbol: str, day: pd.Timestamp) -> bool:
    q, t = _paths(symbol, day)
    return os.path.exists(q) and os.path.exists(t)


class TickStore:
    """Per-symbol, per-day quotes and trades on disk as parquet."""

    def __init__(self, feed: str = "sip"):
        self.feed = feed
        self._client: StockHistoricalDataClient | None = None

    @property
    def client(self) -> StockHistoricalDataClient:
        if self._client is None:
            self._client = StockHistoricalDataClient(*credentials())
        return self._client

    def _session(self, day: pd.Timestamp) -> tuple[datetime, datetime]:
        """The regular-hours window for one New York session, in UTC."""
        ny = day.tz_localize(None).date()
        open_ny = pd.Timestamp(datetime.combine(ny, RTH_OPEN), tz="America/New_York")
        close_ny = pd.Timestamp(datetime.combine(ny, RTH_CLOSE), tz="America/New_York")
        return open_ny.tz_convert("UTC").to_pydatetime(), close_ny.tz_convert("UTC").to_pydatetime()

    def fetch_day(self, symbol: str, day: pd.Timestamp) -> tuple[int, int]:
        """Download one symbol-day of quotes and trades. Returns (n_quotes, n_trades)."""
        start, end = self._session(day)

        # SIP is served only once it is 15 minutes old; asking for anything fresher
        # 403s the entire request.
        cutoff = datetime.now(timezone.utc) - SIP_DELAY
        if self.feed == "sip":
            end = min(end, cutoff)
        if start >= end:
            return 0, 0

        quotes = self.client.get_stock_quotes(
            StockQuotesRequest(symbol_or_symbols=symbol, start=start, end=end, feed=self.feed)
        ).df
        trades = self.client.get_stock_trades(
            StockTradesRequest(symbol_or_symbols=symbol, start=start, end=end, feed=self.feed)
        ).df

        qpath, tpath = _paths(symbol, day)
        os.makedirs(os.path.dirname(qpath), exist_ok=True)

        for df, cols, path in ((quotes, QUOTE_COLS, qpath), (trades, TRADE_COLS, tpath)):
            if df is None or df.empty:
                pd.DataFrame(columns=cols).to_parquet(path, index=False)
                continue
            out = df.reset_index()
            out = out[[c for c in cols if c in out.columns]]
            out.to_parquet(path, index=False, compression="snappy")

        return (0 if quotes is None else len(quotes)), (0 if trades is None else len(trades))


def sample_days(prices: pd.DataFrame, n: int, out_of_sample: bool = True) -> list[pd.Timestamp]:
    """`n` session dates spread evenly across the period, taken from real sessions.

    Sampling from the price frame's own index rather than a calendar guarantees
    every day we pull ticks for is a day the signal also exists on -- which is what
    lets us ask the question that matters: of the trades the signal wanted, which
    ones would we actually have got?
    """
    idx = prices.index
    if out_of_sample:
        idx = idx[len(idx) // 2:]

    days = pd.DatetimeIndex(sorted(set(idx.tz_convert("America/New_York").normalize())))
    if n <= 0 or len(days) == 0:
        return []
    if len(days) <= n:
        return list(days)
    if n == 1:
        return [days[len(days) // 2]]

    picks = [days[round(i * (len(days) - 1) / (n - 1))] for i in range(n)]
    return list(pd.DatetimeIndex(sorted(set(picks))))


def load_day(symbol: str, day: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quotes and trades for one symbol-day, sorted by time. Empty frames if absent."""
    qpath, tpath = _paths(symbol, day)
    if not (os.path.exists(qpath) and os.path.exists(tpath)):
        return pd.DataFrame(columns=QUOTE_COLS), pd.DataFrame(columns=TRADE_COLS)

    q = pd.read_parquet(qpath)
    t = pd.read_parquet(tpath)
    for df in (q, t):
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df.sort_values("timestamp", inplace=True, kind="stable")
            df.reset_index(drop=True, inplace=True)
    return q, t


def available_days(symbol: str) -> list[pd.Timestamp]:
    """Which days we hold ticks for, for this symbol."""
    d = os.path.join(TICK_DIR, symbol)
    if not os.path.isdir(d):
        return []
    stamps = {f.split(".")[0] for f in os.listdir(d) if f.endswith(".parquet")}
    days = [s for s in sorted(stamps) if have_day(symbol, pd.Timestamp(s, tz="America/New_York"))]
    return [pd.Timestamp(s, tz="America/New_York") for s in days]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prices", default=DEFAULT_PRICES, help="price file whose sessions and symbols we follow")
    ap.add_argument("--symbols", nargs="*", default=[], help="default: every symbol in the price file")
    ap.add_argument("--days", type=int, default=30, help="how many sessions to sample")
    ap.add_argument("--in-sample", action="store_true", help="sample the first half instead")
    ap.add_argument("--feed", default="sip", choices=["iex", "sip"])
    args = ap.parse_args()

    prices = pd.read_csv(args.prices, nrows=0)
    all_syms = [c for c in prices.columns if c != "timestamp"]
    symbols = args.symbols or all_syms

    full = pd.read_csv(args.prices, usecols=["timestamp"])
    full["timestamp"] = pd.to_datetime(full["timestamp"], utc=True)
    frame = pd.DataFrame(index=pd.DatetimeIndex(full["timestamp"]))

    days = sample_days(frame, args.days, out_of_sample=not args.in_sample)
    store = TickStore(feed=args.feed)

    print(f"Symbols : {', '.join(symbols)}")
    print(f"Sessions: {len(days)} sampled from {'IN' if args.in_sample else 'OUT-OF'}-SAMPLE "
          f"({days[0].date()} -> {days[-1].date()})")
    print(f"Target  : {len(symbols) * len(days)} symbol-days into {TICK_DIR}/\n")

    done = skipped = failed = 0
    nq = nt = 0
    for day in days:
        for sym in symbols:
            if have_day(sym, day):
                skipped += 1
                continue
            try:
                q, t = store.fetch_day(sym, day)
                nq += q
                nt += t
                done += 1
                print(f"  {day.date()} {sym:<6} {q:>9,} quotes  {t:>8,} trades")
            except Exception as e:
                failed += 1
                print(f"  {day.date()} {sym:<6} FAILED: {e}")

    print(f"\nfetched {done}, already had {skipped}, failed {failed}")
    if done:
        print(f"{nq:,} quotes and {nt:,} trades written")


if __name__ == "__main__":
    main()
