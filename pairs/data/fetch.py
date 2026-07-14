"""Fetch and maintain a wide CSV of minute closes from Alpaca.

    python data.py --symbols V MA MS GS    # add symbols to the default file
    python data.py                         # just bring it up to date

Price files live in stock_data/. Each has a `timestamp` index (UTC) and one
column per symbol, holding the regular-trading-hours minute closes. That is the
shape backtest.py and live.py both expect.

Credentials come from ALPACA_API_KEY / ALPACA_API_SECRET. They are never stored
in this file.

A note on the data feed: IEX is a single exchange, roughly 2-3% of US volume, so
it simply does not print a bar most minutes for less-liquid names (GS: 61% of the
minute grid). Forward-filling those gaps turns them into stale fake prices. SIP is
the consolidated tape -- every venue, ~99-100% coverage. Default to it.
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, time, timedelta, timezone

import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

RTH_OPEN = time(9, 30)
RTH_CLOSE = time(16, 0)
HISTORY_START = datetime(2020, 1, 1, tzinfo=timezone.utc)

# The subscription serves the consolidated tape only once it is 15 minutes old
# ("subscription does not permit querying recent SIP data"). Ask for anything
# fresher and the whole request 403s, so stop short of the line.
SIP_DELAY = timedelta(minutes=16)

# Raw price data lives here. backtest.py and live.py import these so the path
# is defined once.
DATA_DIR = "stock_data"
DEFAULT_PRICES = os.path.join(DATA_DIR, "financials.csv")


def credentials() -> tuple[str, str]:
    """Alpaca key and secret, from the environment or from a local .env file.

    .env is gitignored. Keys must never go back into the source -- they were in
    plaintext in three files, and in an iCloud-synced folder.
    """
    env = dict(os.environ)

    if os.path.exists(".env"):
        with open(".env") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    env.setdefault(k.strip(), v.strip().strip("'\""))

    key, secret = env.get("ALPACA_API_KEY"), env.get("ALPACA_API_SECRET")
    if not key or not secret:
        raise SystemExit(
            "No Alpaca credentials found.\n"
            "Create a .env file in this directory (it is gitignored):\n\n"
            "    ALPACA_API_KEY=your_key_here\n"
            "    ALPACA_API_SECRET=your_secret_here\n"
        )
    return key, secret


class PriceStore:
    """A CSV of minute closes that knows how to extend itself."""

    def __init__(self, path: str, feed: str = "sip"):
        self.path = path
        self.feed = feed
        self._client: StockHistoricalDataClient | None = None

    @property
    def client(self) -> StockHistoricalDataClient:
        if self._client is None:
            self._client = StockHistoricalDataClient(*credentials())
        return self._client

    def load(self) -> pd.DataFrame:
        """Read the CSV EXACTLY as stored. A missing bar comes back as NaN, and stays NaN.

        THIS MUST NOT FORWARD-FILL, and the reason is the worst data bug this project has
        had. `load()` used to end in `.ffill()`. `update()` calls `load()` to get the
        existing frame, appends to it, and writes the result back with `to_csv()`. So every
        single `run.py fetch` silently baked the forward-fills into the file on disk,
        permanently, and there is no way to undo it: an ffilled bar is bit-for-bit
        indistinguishable from a bar where the price genuinely did not change. (That is the
        "missing != didn't tick" trap, running in reverse.)

        The damage: every symbol's NaN rate went to ~0 (BRK.A: 0.0002%, from ~27%), which
        made `MAX_MISSING` -- the ONLY data-quality gate this project has -- completely
        inert. The staleness was still there, just relabelled as real prices: HSBC 41.6% of
        bars unchanged, BRK.A 29.3%, RY 21.3%. The universe silently grew from 8 names to
        11, readmitting the exact ADRs that were deliberately excluded -- one of which
        (RY) topped the pair rankings on staleness alone the last time it slipped through.

        Forward-filling is a decision about how to USE prices, not about how to STORE them.
        So it happens at the point of use and nowhere else: `load_universe()` ffills after
        it has applied MAX_MISSING (screen.py), and `live.py` ffills at its call sites.
        `diagnose.staleness()` needs the NaNs intact and would be blinded by an early ffill
        -- diagnose.py:194 already says exactly this.
        """
        df = pd.read_csv(self.path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df = df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
        return df.apply(pd.to_numeric, errors="coerce")

    def _fetch_chunk(self, symbols: list[str], start: datetime, end: datetime | None) -> pd.DataFrame:
        """Minute closes for `symbols` over one window, regular trading hours only.

        Alpaca returns open/high/low/close/volume/trade_count/vwap for every bar.
        We want the close and nothing else, so throw the other six columns away
        immediately -- holding them costs ~7x the memory for no benefit, and over
        five years of minute bars that is the difference between 200MB and
        several GB.
        """
        bars = self.client.get_stock_bars(
            StockBarsRequest(
                symbol_or_symbols=symbols,
                timeframe=TimeFrame.Minute,
                start=start,
                end=end,
                adjustment="all",
                feed=self.feed,
            )
        ).df

        if bars is None or bars.empty:
            return pd.DataFrame()

        bars = bars.reset_index()[["timestamp", "symbol", "close"]]
        ny = bars["timestamp"].dt.tz_convert("America/New_York").dt.time
        bars = bars[(ny >= RTH_OPEN) & (ny <= RTH_CLOSE)]
        return bars.pivot(index="timestamp", columns="symbol", values="close")

    def _fetch(self, symbols: list[str], start: datetime) -> pd.DataFrame:
        """Minute closes for `symbols` from `start` to now.

        Fetched one symbol at a time in yearly slices. Requesting sixteen symbols
        over five years in a single call accumulates the whole response in memory
        before anything is written; slicing keeps the peak bounded and means a
        failure halfway through costs one year of one symbol rather than the lot.
        """
        now = datetime.now(timezone.utc)
        if self.feed == "sip":
            now -= SIP_DELAY
        pieces: list[pd.DataFrame] = []

        for i, sym in enumerate(symbols, 1):
            years: list[pd.DataFrame] = []
            lo = start
            while lo < now:
                hi = min(lo.replace(year=lo.year + 1), now)
                chunk = self._fetch_chunk([sym], lo, hi)
                if not chunk.empty:
                    years.append(chunk)
                lo = hi

            if years:
                series = pd.concat(years)
                series = series[~series.index.duplicated(keep="first")]
                pieces.append(series)
                print(f"  [{i:>2}/{len(symbols)}] {sym:<6} {len(series):>7,} bars")
            else:
                print(f"  [{i:>2}/{len(symbols)}] {sym:<6} no data")

        if not pieces:
            return pd.DataFrame()
        return pd.concat(pieces, axis=1).sort_index()

    def update(self, symbols: list[str] | None = None) -> pd.DataFrame:
        """Bring the file up to date, optionally adding new symbols first."""
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        existing = self.load() if os.path.exists(self.path) else pd.DataFrame()

        # New symbols need their full history; existing ones only need the recent gap.
        new = [s for s in (symbols or []) if s not in existing.columns]
        if new:
            print(f"Fetching full history for {len(new)} new symbol(s): {', '.join(new)}")
            for i, sym in enumerate(new, 1):
                print(f"[{i}/{len(new)}] {sym}")
                history = self._fetch([sym], HISTORY_START)
                if history.empty:
                    print(f"         no data for {sym} — skipped")
                    continue
                existing = history if existing.empty else existing.join(history, how="outer")

                # Write after EVERY symbol, not once at the end. _fetch() used to
                # accumulate all symbols in memory and update() wrote exactly once, so a
                # 40-symbol backfill that died on symbol 39 lost all 39 -- an hour of
                # fetching, and Alpaca's rate limit, for nothing. Re-running now resumes:
                # a symbol already in the file is not in `new`.
                existing.sort_index().to_csv(self.path)

        if existing.empty:
            print("Nothing to update — no symbols in the file and none requested.")
            return existing

        known = list(existing.columns)
        since = existing.index[-1] + pd.Timedelta(minutes=1)
        fresh = self._fetch(known, since.to_pydatetime())
        fresh = fresh[fresh.index > existing.index[-1]] if not fresh.empty else fresh

        if fresh.empty and not new:
            print("Already up to date.")
            return existing

        updated = pd.concat([existing, fresh]) if not fresh.empty else existing
        updated = updated[~updated.index.duplicated(keep="first")].sort_index()
        updated.to_csv(self.path)

        print(f"{self.path}: {len(updated):,} bars, {len(updated.columns)} symbols, through {updated.index[-1]}")
        return updated


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=DEFAULT_PRICES, help="CSV to create or extend")
    ap.add_argument("--symbols", nargs="*", default=[], help="symbols to add")
    ap.add_argument("--feed", default="sip", choices=["iex", "sip"])
    args = ap.parse_args()

    PriceStore(args.out, feed=args.feed).update(args.symbols)


if __name__ == "__main__":
    main()
