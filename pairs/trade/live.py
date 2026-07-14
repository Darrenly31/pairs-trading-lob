"""Trade the strategy live against Alpaca paper.

    python live.py                # dry run: prints the orders it would send
    python live.py --live         # actually sends orders

Dry run is the default on purpose. As of the last backtest this strategy does
not have an edge, so sending real orders should be a deliberate
act, not what happens when you run the file.

The signal comes from pairs/core/signal.py -- the same module the backtester
uses -- so what runs here and what you measured in the backtest cannot drift
apart.

TWO THINGS THIS FILE STILL CANNOT DO
------------------------------------
1. It TAKES liquidity: every order below is a market order. Measured on this
   data, taking liquidity does not clear its costs at any holding period we can
   test -- at a 2-hour hold it is reliably losing (t = -3.44). The edge, such as
   it is, only appears when the entry is POSTED rather than taken. See
   pairs/exec/ for the fill model that measures what posting actually gets you.

2. It cannot see the present. SIP bars are served only once they are 15 minutes
   old, so the z-score it acts on is computed from prices that are already stale.
   Live trading needs a hybrid: SIP for the slow statistics (beta, the rolling
   mean and standard deviation) and real-time quotes for the price actually
   traded at. main() warns when the bars are stale; it does not fix it.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

from pairs.core import metrics
from pairs.data.fetch import DEFAULT_PRICES, PriceStore, credentials
from pairs.core.signal import NY, Params, entry_signal, exit_reason, signals, trade_pnl
from pairs.trade.backtest import PAIRS_IN, load_pairs

NOTIONAL_PER_LEG = 2_000.0  # target dollar size of the first leg

# SIP bars are served only once they are 15 minutes old. If the freshest bar we
# have is older than this, the "current" spread is not current and any signal read
# off it is stale. See the warning in main().
MAX_BAR_AGE = timedelta(minutes=20)


class LiveTrader:
    def __init__(self, prices_csv: str, pairs: list[tuple[str, str]], p: Params, live: bool):
        self.p = p
        self.pairs = pairs
        self.live = live
        self.store = PriceStore(prices_csv)
        self.client = TradingClient(*credentials(), paper=True)
        self.open_trades: dict[tuple[str, str], dict] = {}
        self.closed: list[dict] = []

    # ---------- broker ----------

    def send(self, symbol: str, qty: int, side: OrderSide) -> bool:
        if qty <= 0:
            return False
        if not self.live:
            print(f"    [dry run] {side.value.upper():<4} {qty:>4} {symbol}")
            return True
        try:
            self.client.submit_order(
                MarketOrderRequest(symbol=symbol, qty=qty, side=side, time_in_force=TimeInForce.DAY)
            )
            print(f"    {side.value.upper():<4} {qty:>4} {symbol}")
            return True
        except Exception as e:
            print(f"    ORDER FAILED {side.value.upper()} {qty} {symbol}: {e}")
            return False

    def session_is_open(self) -> bool:
        return bool(self.client.get_clock().is_open)

    # ---------- one pass over every pair ----------

    def step(self, bars: pd.DataFrame, force_close: bool) -> None:
        for pair in self.pairs:
            sym1, sym2 = pair
            if sym1 not in bars.columns or sym2 not in bars.columns:
                continue

            try:
                s = signals(bars, sym1, sym2, self.p)
            except ValueError:
                continue

            last = s.iloc[-1]
            z, beta = float(last["z"]), float(last["beta"])
            px1, px2 = float(last[sym1]), float(last[sym2])

            if pair in self.open_trades:
                # Count bars, not loop iterations. A stalled loop, a missed poll or
                # a gap in the feed would otherwise make a position look younger
                # than it is, and max_hold is denominated in bars.
                entry_time = self.open_trades[pair]["entry_time"]
                bars_held = max(0, len(s.loc[entry_time:]) - 1)
                self._maybe_exit(pair, z, px1, px2, bars_held, force_close)
            elif not force_close:
                self._maybe_enter(pair, z, beta, px1, px2, s.index[-1])

    def _maybe_enter(self, pair, z, beta, px1, px2, now) -> None:
        side = entry_signal(z, beta, self.p)
        if side == 0:
            return

        sym1, sym2 = pair
        qty1 = max(1, round(NOTIONAL_PER_LEG / px1))
        qty2 = max(1, round(beta * qty1))

        print(f"  ENTER {'LONG ' if side == 1 else 'SHORT'} {sym1}-{sym2}  z={z:+.2f}  beta={beta:.3f}")
        leg1 = OrderSide.BUY if side == 1 else OrderSide.SELL
        leg2 = OrderSide.SELL if side == 1 else OrderSide.BUY

        if not self.send(sym1, qty1, leg1):
            return
        if not self.send(sym2, qty2, leg2):
            # First leg went through and the second did not -- unwind rather than
            # sit on a naked directional position.
            print(f"    second leg failed; unwinding {sym1}")
            self.send(sym1, qty1, OrderSide.SELL if side == 1 else OrderSide.BUY)
            return

        self.open_trades[pair] = {
            "position": side,
            "beta": beta,
            "qty1": qty1,
            "qty2": qty2,
            "entry_time": now,
            "entry_px1": px1,
            "entry_px2": px2,
            "entry_z": z,
        }

    def _maybe_exit(self, pair, z, px1, px2, bars_held, force_close) -> None:
        t = self.open_trades[pair]

        reason = exit_reason(t["position"], z, bars_held, force_close, self.p)
        if reason is None:
            return

        sym1, sym2 = pair
        side = t["position"]
        print(f"  EXIT  {sym1}-{sym2}  z={z:+.2f}  ({reason})")

        self.send(sym1, t["qty1"], OrderSide.SELL if side == 1 else OrderSide.BUY)
        self.send(sym2, t["qty2"], OrderSide.BUY if side == 1 else OrderSide.SELL)

        pnl, notional, ret = trade_pnl(
            side, t["beta"], t["entry_px1"], t["entry_px2"], px1, px2, self.p
        )
        self.closed.append(
            {
                "sym1": sym1,
                "sym2": sym2,
                "position": "LONG" if side == 1 else "SHORT",
                "entry_time": t["entry_time"],
                "exit_time": pd.Timestamp.now(tz="UTC"),
                "bars_held": bars_held,
                "beta": t["beta"],
                "entry_z": t["entry_z"],
                "exit_z": z,
                "notional": notional,
                "pnl": pnl,
                "ret": ret,
                "exit_reason": reason,
            }
        )
        del self.open_trades[pair]

    # ---------- main loop ----------

    def run(self) -> pd.DataFrame:
        mode = "LIVE — orders will be sent" if self.live else "DRY RUN — no orders will be sent"
        print(f"{mode}\nPairs: {', '.join(f'{a}-{b}' for a, b in self.pairs)}\n")

        while True:
            now = datetime.now(timezone.utc)
            if not self.session_is_open():
                if self.open_trades:
                    print("Market closed — flattening open positions.")
                    # ffill HERE, not in load(). Storing forward-filled prices is what
                    # destroyed financials.csv -- see PriceStore.load().
                    self.step(self.store.load().ffill(), force_close=True)
                print("Market closed. Done.")
                break

            self.store.update()
            bars = self.store.load().ffill()   # ffill at USE, never on the way to disk

            # Flatten before the close rather than carrying an overnight gap.
            ny_now = pd.Timestamp(now).tz_convert(NY)
            near_close = (ny_now.hour, ny_now.minute) >= (15, 55)

            print(f"=== {now:%H:%M:%S} UTC | open: {len(self.open_trades)} | closed: {len(self.closed)} ===")
            self.step(bars, force_close=near_close)

            time.sleep(60 - datetime.now(timezone.utc).second % 60)

        trades = pd.DataFrame(self.closed)
        if not trades.empty:
            metrics.report(trades, title="Session")
        return trades


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prices", default=DEFAULT_PRICES)
    ap.add_argument("--pairs", default=PAIRS_IN, help="pairs chosen by screen.py")
    ap.add_argument("--live", action="store_true", help="actually send orders (default is a dry run)")
    args = ap.parse_args()

    # The pairs come from the screener, exactly as they do in the backtest. This
    # used to be a hardcoded list -- and it had drifted into naming KO/PEP,
    # AAPL/MSFT and META/GOOG, three pairs with no price data at all, while
    # trading none of the pairs the screener had actually selected. So the file
    # that sends real orders was trading something no backtest had ever scored.
    pairs = load_pairs(args.pairs)

    prices = PriceStore(args.prices).load().ffill()
    missing = sorted({s for pair in pairs for s in pair if s not in prices.columns})
    if missing:
        raise SystemExit(
            f"No price data for {', '.join(missing)}.\n"
            f"These pairs cannot be traded. Run:  python run.py fetch --symbols {' '.join(missing)}"
        )

    # SIP bars arrive 15 minutes late, so the freshest bar we can see is already
    # stale. Say so out loud rather than quietly trading on old prices.
    age = pd.Timestamp.now(tz="UTC") - prices.index[-1]
    if age > MAX_BAR_AGE:
        print(
            f"!! The freshest bar is {age.total_seconds()/60:.0f} minutes old.\n"
            f"!! SIP data is delayed ~15 minutes on this subscription, so the z-score below is\n"
            f"!! computed from prices you can no longer trade at. For a hold of a few hours this\n"
            f"!! is survivable; for a short hold the signal is a full holding period out of date.\n"
            f"!! Live trading needs real-time quotes for the traded price.\n"
        )

    LiveTrader(args.prices, pairs, Params(), live=args.live).run()


if __name__ == "__main__":
    main()
