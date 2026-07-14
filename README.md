# Intraday Statistical Arbitrage with a Limit-Order-Book Fill Model

I built an intraday pairs-trading strategy and backtested it against six years of minute data
**and the real tick-by-tick order book**. My conclusion is a negative one, and I think an
honest one: the mean-reversion signal is real, but it is smaller than what it costs to trade.
What I care about in this project is that I measured that gap without fooling myself —
realistic transaction costs, a queue-level fill simulator, permutation controls, and strict
in-sample / out-of-sample separation.

> **TL;DR**
> - The signal is genuine — pairs do revert intraday — but I measure it at only **~1.4 bps**
>   per round trip, against a **~4.3 bps** cost to cross the spread. After costs it loses money,
>   reliably.
> - I measured execution against the **real order book** (queue position, per-venue fills,
>   dark-print exclusion), not an idealised model. Resting limit orders instead of crossing
>   roughly halves the cost — still not enough.
> - Across **153 pairs in 7 sectors, I find no pair that beats its own randomised control.**
>   That is a negative result, and I state it plainly because it is the correct one.
> - What I think is worth your time here is the **methodology** — this is what it looks like
>   when I try hard not to lie to myself with a backtest.

![Out-of-sample equity: gross vs. net of costs](figures/2_result_equity.png)

*Five financial-sector pairs, out-of-sample, marked to market bar by bar. The signal alone
(blue) compounds to +32%. Once I charge the real cost of crossing the spread (red), the
identical trades lose 36%. **The entire result lives in the cost of execution** — which is why
I spent most of this project there.*

---

## What this is

Pairs trading is the canonical statistical-arbitrage strategy: find two securities that
normally move together, and when they diverge, bet on convergence. It is also a strategy that
has been arbitraged to the bone by firms with professional infrastructure. I wanted to answer
one specific, falsifiable question — *can a carefully built version of it clear costs on liquid
US equities?* — and the answer I arrived at is no. Understanding **why** is the point: the edge
is real, but it has been competed down below the transaction-cost floor of anyone paying retail
spreads.

I built this as a research codebase, not a trading system. Every part of it is meant to be
falsifiable and to resist the ways a backtest flatters itself.

## Background: the idea

If Visa and Mastercard normally track each other and Visa gets cheap relative to Mastercard, I
**buy Visa and short Mastercard** in a ratio that cancels market exposure. When they reconverge
I close both and keep the difference. Because I am long one and short the other, index moves
wash out — the bet is only on the *gap* closing. The machinery I use:

- **Cointegration / the spread.** Two prices are cointegrated if some linear combination of
  them is stationary — mean-reverting — even though each price wanders. That combination,
  `spread = A − β·B`, is what I trade. I estimate `β` (the hedge ratio) from price *changes*
  and apply it to price *levels*; regressing levels on levels is a spurious regression between
  two random walks and silently destroys the hedge, so I avoid it deliberately.
- **The z-score.** I standardise the spread against its recent mean and standard deviation.
  `z = −2` means the gap is two standard deviations tight → **buy** the spread; `z = +2` →
  **sell**; `z → 0` → **close**.
- **Why the order book.** At a ~1.4 bps edge, *how you execute* is not a detail — it is the
  whole strategy. Whether I pay the spread or earn it decides the sign of the result. So I feed
  the backtest real quotes and trades and replay the tape order by order, asking of each limit
  order: would it actually have filled, and at what price?

![Spread and z-score with entry markers](figures/1_mechanism.png)

*The MA–V spread over seven sessions, and the z-score I use to time the trades. Entries fire
when the standardised gap first reaches ±2.*

## Method

```
 fetch ──► screen ──► backtest        ── minute-bar research (does the signal exist?)
  │          │           │
  │          └─► validate                (does in-sample selection predict out-of-sample?)
  │
  └─► ticks ──► calibrate               ── tick-level execution (what does it really cost?)
```

**Pair selection (`screen.py`).** I form pairs only *within* a sector (V–MA, HD–LOW, UNP–CSX,
…); cross-sector pairs have no economic reason to co-move and would only inflate the
multiple-testing bar. I select on the **first half** of the history only, and score each
candidate on its realised in-sample edge and — the part I lean on hardest — against a
**permutation null**: the same pair, same β, same volatility, same notional, but with the
spread's reversion shuffled away. A pair has to beat that null to count. I also tested the
Engle–Granger cointegration p-value as a selection criterion; it did **not** predict
out-of-sample profit, so I report it but don't rank on it.

**Signal (`signal.py`).** Pure functions, shared by the backtest and the live path so the two
can never disagree on the rules. One β per z-score (a per-bar rolling β injects a random-walk
term that swamps the reversion — a mistake I made early and had to fix); entry at `|z| ≥ 2`,
fixed-horizon exit, and no entry once the spread is already past its stop.

**Execution (`exec/`).** The part I care about most. My queue simulator replays the
consolidated tick tape: it rests a limit order at the touch, counts the displayed size ahead of
it, and fills only once real prints drain the queue — excluding the ~49% of volume that prints
off-exchange (dark pools / internalisers) and never touched the lit book. I model the choice to
**post** (rest and earn the spread) versus **take** (cross and pay it), the risk of one leg
filling without the other, and per-venue fills. My costs come from the real NBBO, not a guessed
constant.

**Scoring (`metrics.py`).** I mark the portfolio to market bar by bar with multiple positions
open at once, so the Sharpe and drawdown describe a book I could actually hold — not trade
returns compounded in exit order, which is a different and misleading number. I report every
mean with a standard error; per-trade volatility is ~26 bps, so I treat anything under ~2 bps
as indistinguishable from luck.

## Results

**The signal is real but sub-cost.** Gross of costs I measure ~1.4–1.7 bps per round trip.
Crossing the spread on all four legs costs ~4.3 bps. I could find no holding period, threshold,
or window that closes that gap by taking liquidity.

![The cost floor](figures/3_cost_floor.png)

**Posting instead of taking helps — and exposes the real obstacle.** Resting the entry order
earns the spread rather than paying it, which roughly halves the round-trip cost. But a pairs
trade is *two* orders that have to fill together, and on the real tape I find both legs rest
successfully only **23%** of the time; the other 74% one leg fills and I have to chase the
other, giving the spread back. Measured directly against the tape over 100 real round trips, my
posted-entry execution comes out at **+4.35 bps, t = 1.11** — positive, but *not* statistically
distinguishable from zero.

![Where posted orders actually end up](figures/5_execution_legging.png)

**No pair beats its control.** When I expand the universe to 50 names across 7 sectors — 153
within-sector pairs — the real pairs' edge distribution sits barely to the right of the
permutation null (mean +1.5 vs +0.9 bps; difference +0.6 bps, t = 1.4). The financial-sector
names I started with turned out to be among the *weakest*, which is why nothing ever cleared
the bar.

![Real pairs vs. permutation null](figures/4_null_control.png)

## What I learned, and what I'd flag before you ask

I started out looking for a profitable strategy and ended up with a study of why intraday
stat-arb doesn't survive retail costs. Here are the limitations I'd rather raise myself:

- **The edge is real; the cost floor is the wall.** A ~1.4 bps signal is genuinely profitable
  for a firm whose effective cost is 0.1–0.5 bps (rebates, colocation, sub-penny pricing,
  direct market access). At a retail spread it is a guaranteed loss. Same signal, opposite
  outcome — decided entirely by execution infrastructure. That was the core thing I took away.
- **My z-score uses a rolling mean/std**, so the de-meaning band drifts with the spread and
  part of any "reversion" I measure is really the ruler moving. A fixed reference point would be
  cleaner; I didn't fully re-architect around it.
- **Survivorship / point-in-time.** My universe is today's liquid large-caps; nothing that
  delisted is in it, and I judge liquidity over the full history. Mild for a market-neutral
  strategy, but real, and I'd want to fix it before trusting any positive result.
- **Dividend-adjusted prices are backward-restated** using later corporate actions — a
  second-order look-ahead for an intraday spread, but I know it's there.
- **My fill model is deliberately optimistic**: it queues against *consolidated* NBBO size,
  while a real order rests on one venue. I trust a result that survives *despite* this optimism;
  I don't trust one that works only *because* of it, and I flag it everywhere it matters.
- **Small effective sample.** Within-sector pairs share names, so my 153 pairs are far fewer
  independent bets than they look. A transport-sector lead I got excited about evaporated once I
  accounted for the shared-name correlation and a single strong year — a good example of the
  discipline catching me out.
- **The bias that kept recurring was the flattering one.** Several bugs each turned a
  "significant" result into a null one — a fill priced against a stale mid, execution PnL
  anchored to a bar stamped a minute late. When a number improved, I learned to distrust it
  first and go looking for the reason. That reflex is most of what this project taught me.

The full reasoning trail, including the dead ends, is in the commit history and the code
comments.

## How it's built

```
run.py                  one entry point:  python run.py {fetch,screen,backtest,calibrate,...}
pairs/
  core/signal.py        the strategy — pure functions, imported by backtest and live alike
  core/metrics.py       mark-to-market portfolio: real Sharpe, real drawdown
  data/fetch.py         Alpaca → minute bars
  data/ticks.py         Alpaca → quotes + trades (what the fill model replays)
  research/screen.py    pair selection + the permutation null
  research/validate.py  does in-sample selection predict out-of-sample profit?
  research/universe.py  the sector-structured universe
  exec/fill.py          queue simulator: replays the tape, one limit order at a time
  exec/policy.py        post to enter, take to exit; what to do when one leg fills
  exec/calibrate.py     runs the real signal against the real tape
  trade/backtest.py     historical scoring
  trade/live.py         Alpaca paper trading (dry-run by default)
tests/                  each component checked against a known answer
figures/                the charts above, regenerated by scripts/make_figures.py
```

## Running it

```sh
uv venv --python 3.12 .venv
VIRTUAL_ENV=.venv uv pip install -r requirements.txt
```

I pull data from Alpaca (SIP feed). Put credentials in a gitignored `.env`:

```
ALPACA_API_KEY=...
ALPACA_API_SECRET=...
```

Then:

```sh
python run.py fetch --symbols JPM BAC V MA GS ...   # minute bars → stock_data/
python run.py screen                                 # pick pairs (in-sample) → results/
python run.py backtest                               # score them (out-of-sample)
python run.py ticks                                  # quotes + trades for the fill model
python run.py calibrate                              # what execution really costs
python run.py test                                   # check the backtester isn't lying to me
```

I've committed the figures in this README, so the results are visible without running
anything; regenerate them with `python scripts/make_figures.py`.

**Stack:** Python · NumPy · pandas · SciPy · statsmodels · Matplotlib · Alpaca market data
(minute bars + SIP tick data) · PyArrow.
