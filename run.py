#!/usr/bin/env python3
"""One command for the whole project.

    python run.py check                  Which Alpaca data feed do I have?
    python run.py fetch --symbols V MA   Download minute prices into stock_data/
    python run.py diagnose               Is my data any good? Is this universe tradeable?
    python run.py screen                 Which pairs are actually worth trading?
    python run.py backtest               Test the strategy on history it has never seen
    python run.py live                   Trade it on the paper account (dry run by default)
    python run.py test                   Check the backtester itself isn't lying

Run them roughly in that order. Each step feeds the next:

    fetch  ->  stock_data/*.csv  ->  screen  ->  results/pairs.csv  ->  backtest

Pass extra arguments straight through, e.g.

    python run.py backtest --entry-z 2.5 --plot
    python run.py diagnose --pairs V:MA JPM:BAC
"""

from __future__ import annotations

import sys

COMMANDS = {
    "check": ("pairs.data.check_feed", "Which Alpaca feed do I have — IEX or the full tape?"),
    "fetch": ("pairs.data.fetch", "Download minute prices from Alpaca into stock_data/"),
    "ticks": ("pairs.data.ticks", "Download quotes + trades — what the fill model replays"),
    "diagnose": ("pairs.research.diagnose", "Is the data good? Does this universe have anything in it?"),
    "screen": ("pairs.research.screen", "Pick the pairs worth trading (writes results/pairs.csv)"),
    "validate": ("pairs.research.validate", "Does the screener actually pick pairs that make money?"),
    "confirm": ("pairs.research.confirm", "Confirmatory test: does transport revert at a 1-day hold, out-of-sample?"),
    "calibrate": ("pairs.exec.calibrate", "Post real orders into the real tape. What does posting actually get you?"),
    "backtest": ("pairs.trade.backtest", "Run the strategy over history (writes results/trades.csv)"),
    "live": ("pairs.trade.live", "Trade it against Alpaca paper. Dry run unless you pass --live"),
    "test": ("tests.test_backtest", "Sanity-check the backtester against known answers"),
    "test-fill": ("tests.test_fill", "Sanity-check the fill model against known answers"),
    "test-policy": ("tests.test_policy", "Sanity-check the pair-execution policy against known answers"),
    "test-metrics": ("tests.test_metrics", "Sanity-check the portfolio mark-to-market"),
    "test-fees": ("tests.test_fees", "Sanity-check the fee model against known answers"),
}


def usage() -> None:
    print(__doc__.strip().split("\n")[0])
    print("\nCommands:\n")
    for name, (_, blurb) in COMMANDS.items():
        print(f"  {name:<10} {blurb}")
    print("\n  python run.py <command> --help   for that command's own options")


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help"):
        usage()
        return

    cmd = sys.argv[1]
    if cmd not in COMMANDS:
        print(f"Unknown command: {cmd}\n")
        usage()
        raise SystemExit(1)

    module_name, _ = COMMANDS[cmd]

    # Hand the remaining arguments to the module as if it had been run directly.
    sys.argv = [f"run.py {cmd}", *sys.argv[2:]]

    module = __import__(module_name, fromlist=["main"])
    module.main()


if __name__ == "__main__":
    main()
