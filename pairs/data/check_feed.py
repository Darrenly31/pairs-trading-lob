"""Does this Alpaca key have SIP (consolidated tape), or only IEX?

    python check_feed.py

IEX is a single exchange, roughly 2-3% of US volume. If a stock does not trade
on IEX in a given minute there is simply no bar, which is why GS is missing from
49% of the minutes in stock_data/. SIP is the consolidated tape: every venue.

This asks for the same week of bars on both feeds and compares how much of the
regular-trading-hours minute grid each one actually fills.
"""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone

import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from pairs.data.fetch import credentials

SYMBOLS = ["V", "MA", "GS", "MS"]   # GS and MS are the worst-affected on IEX
BARS_PER_SESSION = 390


def fill_rate(client: StockHistoricalDataClient, feed: str, start, end) -> pd.DataFrame | None:
    try:
        bars = client.get_stock_bars(
            StockBarsRequest(
                symbol_or_symbols=SYMBOLS,
                timeframe=TimeFrame.Minute,
                start=start,
                end=end,
                adjustment="all",
                feed=feed,
            )
        ).df
    except Exception as e:
        print(f"  {feed.upper():4} -> DENIED: {type(e).__name__}: {str(e)[:110]}")
        return None

    if bars is None or bars.empty:
        print(f"  {feed.upper():4} -> returned no data")
        return None

    bars = bars.reset_index()
    ny = bars["timestamp"].dt.tz_convert("America/New_York")
    rth = bars[(ny.dt.time >= time(9, 30)) & (ny.dt.time < time(16, 0))]
    sessions = rth["timestamp"].dt.date.nunique()
    expected = sessions * BARS_PER_SESSION

    print(f"  {feed.upper():4} -> OK. {len(rth):,} RTH bars over {sessions} sessions")
    for sym in SYMBOLS:
        n = (rth["symbol"] == sym).sum()
        print(f"           {sym:<5} {n:>6,} / {expected:,}  ({n/expected:5.0%} of the minute grid)")
    return rth


def main() -> None:
    client = StockHistoricalDataClient(*credentials())

    # A recent, complete week. Alpaca's free tier also blocks the last 15 minutes,
    # so stay well clear of "now".
    end = datetime.now(timezone.utc) - timedelta(days=3)
    start = end - timedelta(days=7)
    print(f"Requesting {', '.join(SYMBOLS)} minute bars, {start.date()} -> {end.date()}\n")

    iex = fill_rate(client, "iex", start, end)
    print()
    sip = fill_rate(client, "sip", start, end)

    print("\n" + "=" * 62)
    if sip is not None:
        print("You HAVE SIP access.")
        print("  -> Use the 'sip' feed (the default), refetch, and re-run screen.py.")
        print("     Any correlation, beta or variance ratio measured on IEX bars is")
        print("     measured on stale prices and needs recomputing on real data.")
    else:
        print("This key is IEX-only.")
        print("  -> The gaps are structural: IEX is ~2-3% of volume, so it simply")
        print("     does not print a bar most minutes for less-liquid names, and")
        print("     forward-filling turns those into stale fake prices.")
        print("  -> Options: pay for Alpaca's SIP tier, or rebuild minute bars")
        print("     yourself from the quote/trade endpoints (which DO appear to")
        print("     return multi-venue data -- stock_data/tick_data.csv has 15).")


if __name__ == "__main__":
    main()
