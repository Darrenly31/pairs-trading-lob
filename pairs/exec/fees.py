"""What a fill actually costs after fees -- separate from what it costs to cross the spread.

    fee = fees_bps(price=34.02, shares=294, side="sell", liquidity="taker", schedule="retail")

`fill.py` and `calibrate.py` measure the SPREAD side of execution: what we pay or earn
crossing the bid/ask, from real fills replayed against the real tape. This module measures
the OTHER cost that rides on top of every fill regardless of how it was worked: the SEC and
FINRA regulatory pass-throughs, and the exchange access fee or rebate a venue bills for
taking or adding liquidity. Full research and sourcing: results/fee_schedule.md -- read it
before touching a rate constant here. It explains what is a primary source, what is
UNVERIFIED, and why.

THE ONE THING THAT MATTERS: Alpaca's own fee schedule (read directly, not summarized) bills
NO exchange access-fee line item to the client at all, in either direction -- no maker
credit, no taker debit (fee_schedule.md SS1). `schedule='retail'` here does NOT model that.
It deliberately models the more conservative case (fee_schedule.md SS3): the broker keeps
whatever rebate it collects, but we still pay the access fee when we take. That is the
pessimistic assumption on purpose -- the bug is usually in the direction
that makes you happy," and a fee model with a happy default is the last place to relax that.
If Alpaca is the venue actually traded, the true fee bill is cheaper than 'retail' reports.

SCHEDULES
---------
    none    0.0, always, for every input -- including nonsense side/liquidity values. This
            is the default, and it is what every number in this project has been measured
            against so far. calibrate.py's +4.35 bps baseline must not move when this module
            is merely imported; a fee has to be asked for by name.
    retail  broker keeps the maker rebate; we still pay the taker's access fee; SEC/FINRA
            pass-throughs apply both ways as the side dictates. See the note above -- this
            is a sensitivity case, not Alpaca's actual published schedule (which is
            strictly cheaper: no access fee billed in either direction).
    dma     the maker rebate is passed through to us; the taker fee is still paid. IBKR Pro
            is the reference point for the rate.

SIGN CONVENTION matches fill.py's `spread_captured_bps`: NEGATIVE
means we paid, POSITIVE means we were paid. A maker rebate under `dma` is genuinely
positive -- on a BUY. On a SELL at a high enough share price the ad valorem SEC fee alone
can exceed a $0.0012/share rebate (e.g. at $1,000/share, SEC fee is $0.0206/share of
notional sold -- more than 17x the rebate), so "maker is positive" is not an unconditional
law, it just holds for the common case here. Worth knowing before trusting the sign blindly
at an unusual price.

WHAT THIS DOES NOT MODEL: per-order brokerage commission (IBKR Pro's $0.0035/share, $0.35
minimum -- fee_schedule.md SS2). It is a real cost, and at cheap stocks it is larger than the
maker/taker asymmetry this module does model (SS4: commission alone is ~3x the net exchange
fee at $34/share). But it is billed per ORDER, not per fill-and-liquidity-type, which is
what `fees_bps`'s signature describes, and netting a per-order minimum against a per-fill
liquidity rebate breaks the sign convention above for every realistic share count (0.0035 >
0.0012 per share, always, before the $0.35 floor even binds). Phase 0 covers the maker/taker
and regulatory asymmetry; commission belongs wherever a `PairFill` becomes a dollar total
across a whole order, not here.
"""

from __future__ import annotations

# --- regulatory pass-throughs: billed regardless of broker or schedule -----------------

# SEC Section 31 fee: $20.60 per $1,000,000 of SELL trade value, ad valorem, sells only.
# Effective for charge dates 2026-04-04 or later (it was $0/million from 2025-10-01 through
# 2026-04-03 -- the SEC had already collected its FY2025 appropriation early and paused
# billing). Source: Alpaca Brokerage Fee Schedule, rev. 2026-07-01, cross-validated against
# FINRA Information Notice 20260317 and the SEC's own FY2026 fee-rate advisory -- both agree
# to the decimal. results/fee_schedule.md SS1, retrieved 2026-07-14.
SEC_FEE_RATE = 0.0000206  # $ per $1 of sell notional

# FINRA Trading Activity Fee: $0.000195/share, sells only, capped at $9.79/trade. Effective
# 2026-01-01 (stepped up from $0.000166/$8.30 in 2024-2025). Source: Alpaca's July-2026 fee
# schedule AND FINRA's own fee-adjustment schedule agree to the decimal; FINRA's separate
# "Section 1 -- Member Regulatory Fees" rulebook page still showed the stale 2024 figure at
# retrieval and was NOT used. results/fee_schedule.md SS1.
FINRA_TAF_RATE = 0.000195  # $ per share sold
FINRA_TAF_CAP = 9.79  # $ per trade; binds at 50,205+ shares -- never at the 10-294 we trade

# FINRA Consolidated Audit Trail fee: $0.000003 per executed-equivalent share, BOTH sides --
# the one regulatory fee here that is not sell-only. Source: Alpaca Brokerage Fee Schedule,
# rev. 2026-07-01. results/fee_schedule.md SS1.
FINRA_CAT_RATE = 0.000003  # $ per share, buys and sells

# --- exchange access fee / liquidity rebate ---------------------------------------------

# Displayed-limit-order adding credit, base/non-tiered rate, stocks >= $1.00. Source: NYSE
# Price List 2026, "Last Updated: July 1, 2026", read directly (page 2). Cross-validated
# against Nasdaq's PriceList add-liquidity rate (~$0.0013/share, Tape C, "all other firms")
# -- that figure's effective date is UNVERIFIED, so NYSE's dated number is used as the base
# case instead. results/fee_schedule.md SS2.
MAKER_REBATE_PER_SHARE = 0.0012  # $ per share added

# Standard (uncapped, no retail modifier) removing charge. Source: same NYSE Price List,
# page 5. Equals the CURRENT Reg NMS Rule 610(c) access-fee cap -- the SEC cut that cap to
# $0.0010/share in 2024, but the compliance date has been pushed to "the first business day
# of November 2026" (SEC exemptive order, cross-checked against two independent searches).
# Today (2026-07-14) is before that date. RE-DERIVE after November 2026: both this and the
# maker rebate above will compress toward the new $0.0010 cap. results/fee_schedule.md SS2.
TAKER_FEE_PER_SHARE = 0.0030  # $ per share removed

_SCHEDULES = ("retail", "dma")
_SIDES = ("buy", "sell")
_LIQUIDITY = ("maker", "taker")


def fees_bps(price: float, shares: float, side: str, liquidity: str, schedule: str) -> float:
    """Fees on one fill, in bps of that fill's own notional. NEGATIVE = we paid.

    Mirrors fill.py's Fill.spread_captured_bps: computed against the leg's own
    price*shares, not a pair's combined notional. A caller combining this with a pair's
    spread economics re-weights by each leg's share of gross notional, exactly as
    PairFill.cost_bps already does for the spread.
    """
    if schedule == "none":
        return 0.0
    if schedule not in _SCHEDULES:
        raise ValueError(f"schedule must be 'none', 'retail' or 'dma', got {schedule!r}")
    if side not in _SIDES:
        raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
    if liquidity not in _LIQUIDITY:
        raise ValueError(f"liquidity must be 'maker' or 'taker', got {liquidity!r}")

    notional = price * shares
    if notional <= 0:
        return 0.0

    # --- per-notional (ad valorem): SEC Section 31, sells only ---
    sec = SEC_FEE_RATE * notional if side == "sell" else 0.0

    # --- per-share: FINRA TAF (sells only, capped) and FINRA CAT (both sides) ---
    taf = min(FINRA_TAF_RATE * shares, FINRA_TAF_CAP) if side == "sell" else 0.0
    cat = FINRA_CAT_RATE * shares

    # --- exchange access fee, liquidity-conditional ---
    if schedule == "retail":
        # Broker keeps the rebate it earns adding liquidity (nothing reaches us); it
        # still passes through the fee it is billed for taking. See module docstring --
        # this is the pessimistic sensitivity case, not Alpaca's actual (cheaper) bill.
        access = 0.0 if liquidity == "maker" else -TAKER_FEE_PER_SHARE * shares
    else:  # dma
        access = MAKER_REBATE_PER_SHARE * shares if liquidity == "maker" else -TAKER_FEE_PER_SHARE * shares

    total_dollars = access - sec - taf - cat
    return total_dollars / notional * 1e4
