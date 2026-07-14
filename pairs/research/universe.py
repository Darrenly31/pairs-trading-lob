"""Which stocks we trade, and which of them are allowed to be paired with each other.

WHY SECTORS ARE IN THE CODE AND NOT IN SOMEONE'S HEAD
-----------------------------------------------------
The universe used to be "whatever columns happen to be in stock_data/*.csv" -- i.e.
whatever anyone last typed after `--symbols`. That is not a universe, it is an accident,
and it is how the screen silently grew from 8 names to 11 and readmitted the ADRs that had
been deliberately excluded.

PAIRS ARE ENUMERATED WITHIN A SECTOR, NEVER ACROSS
--------------------------------------------------
Two reasons, and the second one is the one that actually bites.

1. Economic. The strategy is a bet that two businesses which normally move together have
   temporarily stopped. JPM and XOM do not normally move together, so there is nothing to
   revert. `score_pair()` already drops any pair whose beta comes out <= 0, so most
   cross-sector pairs would be thrown away anyway -- but not all of them, and the ones that
   survive by chance are the dangerous ones.

2. STATISTICAL, AND THIS IS THE REAL REASON. A pair survives only if its edge beats the
   MAXIMUM null result across every pair scored (screen.py: `real["edge_bps"] > floor`,
   floor = max of the nulls). The max of N draws from the null grows like sigma*sqrt(2*ln N).
   So every junk pair you enumerate RAISES THE BAR THE REAL PAIRS MUST CLEAR:

       28 pairs    ->  bar ~ +5.3 bps
       238 pairs   ->  bar ~ +6.8 bps
       1,830 pairs ->  bar ~ +8.0 bps     <- all-pairs enumeration on this universe

   Enumerating all 1,830 combinations of 61 symbols would make it materially HARDER for a
   real pair to survive, in exchange for ~1,600 pairs with no economic reason to exist.
   Within-sector enumeration gives 238 pairs -- 8.5x the current sample, which is what buys
   the statistical power -- without paying that tax.

Cross-sector pairs are still worth scoring ONCE, as a NEGATIVE CONTROL (`--cross-sector`):
they should come out at ~0 edge. If they don't, the screen is finding noise and we would
want to know that before trusting anything it says.

WHAT MAKES A NAME ELIGIBLE
--------------------------
* US-listed common stock. NO ADRs. HSBC and RY are here as data, not as candidates: an ADR
  carries GBP/CAD exposure, a currency move shifts it against a US name for reasons that
  have nothing to do with either business, and a two-stock hedge structurally cannot span
  an FX leg.
* Liquid enough to print nearly every minute -- MAX_MISSING (2%) is the gate, applied in
  load_universe().
* A genuine same-business twin somewhere in its sector. A sector of one is useless: it
  contributes no pairs.

A NOTE ON WHAT WE ACTUALLY WANT, NOW THAT WE ARE STAYING INTRADAY
-----------------------------------------------------------------
The strategy dies on the spread: the signal is worth ~1.4 bps at a two-hour hold and
crossing costs ~4.3 bps. The spread we pay is a property OF THE NAMES WE PICK, measured in
bps of price -- not a universal constant. On the current book, measured off the real tape:

    JPM  0.64 bps      V   0.97 bps      MA  2.10 bps      GS  2.62 bps

GS costs 4x what JPM does to trade, every single round trip. Picking names with tight
relative spreads is therefore a DIRECT attack on the one number that has killed this
strategy from the beginning -- and it is the cheapest lever available, because it costs
nothing but a better universe. That is why the sectors below lean on mega-cap, high-volume
names: they are the ones whose spread is a small fraction of their price.

This is a HYPOTHESIS, not a measured result -- the spread in bps has only ever been
measured for the four names above. Measure it across the new universe before believing it.
"""
from __future__ import annotations

import itertools

# Sector -> the names in it. Pairs are formed only within a list.
#
# Every sector here is chosen because it contains genuine twins -- businesses that do the
# same thing and are exposed to the same shocks -- not merely because a GICS table groups
# them. The obvious twins are noted; the screen decides, not these comments.
SECTORS: dict[str, list[str]] = {
    # V/MA is the canonical pair. JPM/BAC/WFC/C are the money-centre banks; GS/MS/SCHW the
    # brokers. BRK.A/BRK.B is the POSITIVE CONTROL -- same company, fixed 1:1500 conversion,
    # so it must show strong reversion or the pipeline is broken (a standing control).
    "financials": ["JPM", "BAC", "WFC", "C", "GS", "MS", "SCHW", "AXP",
                   "V", "MA", "BRK.B", "BRK.A"],

    # AMAT/LRCX/KLAC are semiconductor-equipment makers with nearly identical end-markets --
    # about as close to the same business as two public companies get.
    "semis": ["NVDA", "AMD", "INTC", "AVGO", "QCOM", "TXN", "MU", "AMAT", "LRCX", "KLAC"],

    # HD/LOW is the textbook pairs trade. WMT/TGT/COST big-box; DG/DLTR discount.
    "retail": ["WMT", "TGT", "COST", "HD", "LOW", "DG", "DLTR"],

    # XOM/CVX majors; SLB/HAL oil services; VLO/MPC/PSX refiners (refiners are unusually
    # tightly coupled -- they trade the same crack spread).
    "energy": ["XOM", "CVX", "COP", "SLB", "HAL", "VLO", "MPC", "PSX"],

    # MRK/PFE/BMY big pharma; UNH/ELV/CI the managed-care insurers.
    "health": ["JNJ", "PFE", "MRK", "ABBV", "LLY", "BMY", "UNH", "CI", "ELV"],

    # UPS/FDX parcel; DAL/UAL/AAL/LUV airlines (high beta, tightly coupled to fuel and
    # traffic); UNP/CSX/NSC rails.
    "transport": ["UPS", "FDX", "DAL", "UAL", "AAL", "LUV", "UNP", "CSX", "NSC"],

    # T/VZ telecom; KO/PEP beverages. Small sector, but two of the cleanest twins available.
    "staples": ["T", "VZ", "KO", "PEP"],
}

# Held in the price file, never traded, never paired. Kept because dropping a column would
# mean refetching it if we ever change our minds -- and because MAX_MISSING should be seen
# to reject them rather than have them quietly absent.
EXCLUDED: dict[str, str] = {
    "HSBC": "ADR — unhedgeable GBP exposure; a two-leg hedge cannot span an FX leg",
    "RY":   "ADR — unhedgeable CAD exposure; topped the rankings on staleness alone once",
}


def symbols() -> list[str]:
    """Every tradeable symbol, deduplicated, in a stable order."""
    seen: dict[str, None] = {}
    for names in SECTORS.values():
        for s in names:
            seen.setdefault(s, None)
    return list(seen)


def sector_of(symbol: str) -> str | None:
    for sector, names in SECTORS.items():
        if symbol in names:
            return sector
    return None


def within_sector_pairs(available: set[str] | None = None) -> list[tuple[str, str]]:
    """Every pair that shares a sector. This is the set the screen scores.

    `available` restricts to symbols that actually survived load_universe() -- a name the
    liquidity gate dropped must not be paired, and must not inflate the null floor either.
    """
    out: list[tuple[str, str]] = []
    for names in SECTORS.values():
        ok = [s for s in names if available is None or s in available]
        out.extend(itertools.combinations(sorted(ok), 2))
    return out


def cross_sector_pairs(available: set[str] | None = None) -> list[tuple[str, str]]:
    """Pairs that span two sectors. THE NEGATIVE CONTROL -- these should score ~0.

    Not for trading. Scored only to check the screen is not manufacturing edge out of
    noise: if pairs with no economic reason to co-move produce the same edge distribution
    as pairs that do, then the screen is measuring nothing and its rankings are luck.
    """
    out: list[tuple[str, str]] = []
    secs = list(SECTORS)
    for a, b in itertools.combinations(secs, 2):
        for s1 in SECTORS[a]:
            for s2 in SECTORS[b]:
                if available is None or (s1 in available and s2 in available):
                    out.append(tuple(sorted((s1, s2))))  # type: ignore[arg-type]
    return out
