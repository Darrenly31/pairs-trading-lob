"""Sanity checks for the fee model.

    python run.py test-fees

Like the fill model, a fee schedule is easy to get backwards -- the signed-cost convention
exists because the old execution code could only SUBTRACT a cost, which silently ruled out
the one strategy that works. These pin the cases where the right answer is known by
construction: the default must be inert, the sign must run the right way, and a per-share
fee must be worse, in bps, on a cheap stock than an expensive one -- by exactly the ratio
of their prices, because the shares cancel out of the arithmetic.
"""

from __future__ import annotations

from pairs.exec.fees import (
    FINRA_CAT_RATE,
    FINRA_TAF_CAP,
    FINRA_TAF_RATE,
    MAKER_REBATE_PER_SHARE,
    SEC_FEE_RATE,
    TAKER_FEE_PER_SHARE,
    fees_bps,
)


def check(name: str, got, want, tol: float = 1e-9) -> bool:
    ok = (abs(got - want) <= tol) if isinstance(want, float) else (got == want)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        print(f"        got {got!r}, expected {want!r}")
    return ok


def raises(name: str, fn) -> bool:
    try:
        fn()
    except ValueError:
        ok = True
    else:
        ok = False
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        print("        expected a ValueError, none raised")
    return ok


def main() -> None:
    print("Fee-model sanity checks\n")
    results = []

    # ---- schedule='none' is the default and must be a true no-op ----
    # This is what protects calibrate.py's +4.35 bps baseline: importing this module and
    # calling it at its default must never change a number anyone has already measured.
    results.append(check("none: a normal fill", fees_bps(34.02, 294, "sell", "taker", "none"), 0.0))
    results.append(check("none: the other side/liquidity", fees_bps(1000.0, 10, "buy", "maker", "none"), 0.0))
    # Garbage side/liquidity must not even be validated when schedule='none' -- "returns
    # 0.0 exactly" means for EVERY input, not "every input we bothered to make valid".
    results.append(check("none: ignores nonsense side/liquidity", fees_bps(50.0, 100, "sideways", "???", "none"), 0.0))
    results.append(check("none: zero shares", fees_bps(50.0, 0, "buy", "maker", "none"), 0.0))

    # ---- THE REGRESSIVITY CASE ----
    # Isolate a pure per-share fee with nothing ad valorem mixed in: buy + maker + retail
    # charges nothing but the FINRA CAT fee (buys don't pay SEC or TAF, and retail keeps the
    # maker rebate away from us). bps = -CAT_RATE * shares / (price * shares) * 1e4 =
    # -CAT_RATE / price * 1e4 -- shares cancel algebraically, so the ratio between two
    # prices at the SAME notional is exactly price_hi / price_lo, not approximately.
    px_lo, sh_lo = 34.0, 294     # ~$10,000 notional, BAC-like
    px_hi, sh_hi = 1000.0, 10    # ~$10,000 notional, GS-like
    bps_lo = fees_bps(px_lo, sh_lo, "buy", "maker", "retail")
    bps_hi = fees_bps(px_hi, sh_hi, "buy", "maker", "retail")
    results.append(check("regressivity: both sides pay something", bps_lo < 0 and bps_hi < 0, True))
    ratio = bps_lo / bps_hi
    want_ratio = px_hi / px_lo  # ~29.4
    results.append(check("regressivity: ratio is price_hi / price_lo, ~30x", ratio, want_ratio, tol=1e-6))
    results.append(check("regressivity: cheap stock costs at least 25x more in bps", ratio > 25.0, True))

    # ---- SIGN CONVENTION ----
    # Buy side keeps SEC/TAF (sell-only) out of it, so these isolate the exchange access
    # fee/rebate cleanly against the small, constant CAT drag.
    dma_maker = fees_bps(100.0, 500, "buy", "maker", "dma")
    dma_taker = fees_bps(100.0, 500, "buy", "taker", "dma")
    results.append(check("dma: maker earns a rebate (POSITIVE)", dma_maker > 0, True))
    results.append(check("dma: taker pays a fee (NEGATIVE)", dma_taker < 0, True))
    results.append(check("dma: the rebate is smaller than the fee it mirrors", dma_maker < abs(dma_taker), True))

    retail_maker_buy = fees_bps(100.0, 500, "buy", "maker", "retail")
    retail_maker_sell = fees_bps(100.0, 500, "sell", "maker", "retail")
    results.append(check("retail: maker rebate never reaches us (buy)", retail_maker_buy <= 0.0, True))
    results.append(check("retail: maker rebate never reaches us (sell)", retail_maker_sell <= 0.0, True))
    results.append(
        check("retail: maker earns strictly less than dma's passed-through rebate", retail_maker_buy < dma_maker, True)
    )

    # ---- regulatory fees hit SELLS, not BUYS ----
    # Under retail+maker the exchange access fee is zero either way (see above), so the
    # entire buy/sell gap here IS the SEC fee + FINRA TAF -- CAT is the only thing a buy
    # pays, and it is on both sides, so a buy is not exactly zero either.
    reg_buy = fees_bps(50.0, 200, "buy", "maker", "retail")
    reg_sell = fees_bps(50.0, 200, "sell", "maker", "retail")
    results.append(check("reg fees: a buy pays only CAT (nonzero, tiny)", reg_buy < 0.0, True))
    results.append(check("reg fees: a sell pays strictly more than a buy", reg_sell < reg_buy, True))
    # Hand-computed: buy = -CAT*shares / notional * 1e4; sell adds SEC (ad valorem) + TAF.
    notional = 50.0 * 200
    want_buy = -(FINRA_CAT_RATE * 200) / notional * 1e4
    want_sell = -(SEC_FEE_RATE * notional + min(FINRA_TAF_RATE * 200, FINRA_TAF_CAP) + FINRA_CAT_RATE * 200) / notional * 1e4
    results.append(check("reg fees: buy matches hand arithmetic", reg_buy, want_buy, tol=1e-9))
    results.append(check("reg fees: sell matches hand arithmetic", reg_sell, want_sell, tol=1e-9))

    # ---- a fully worked, known-answer case (arithmetic, not judgement) ----
    # $100/share, 1,000 shares, dma, taker, sell: pay the taker fee, pay SEC + TAF (capped
    # check not binding here) + CAT, no commission (out of scope -- see module docstring).
    price, shares = 100.0, 1000
    notional = price * shares
    expect = (
        -TAKER_FEE_PER_SHARE * shares
        - SEC_FEE_RATE * notional
        - min(FINRA_TAF_RATE * shares, FINRA_TAF_CAP)
        - FINRA_CAT_RATE * shares
    ) / notional * 1e4
    results.append(check("known case: dma taker sell", fees_bps(price, shares, "sell", "taker", "dma"), expect, tol=1e-9))

    # ---- the FINRA TAF cap actually binds somewhere ----
    # At $0.000195/share the cap ($9.79) binds at 50,205+ shares. Below it, TAF scales
    # linearly with shares; above it, it must stop.
    big_shares = 200_000  # well past the 50,205-share knee
    below = fees_bps(10.0, 40_000, "sell", "maker", "retail")   # cap not yet binding
    above = fees_bps(10.0, big_shares, "sell", "maker", "retail")
    # If the cap did NOT bind, more shares sold would cost strictly MORE bps (TAF grows
    # linearly with shares while SEC's ad-valorem share stays fixed as a fraction of
    # notional). With the cap binding, TAF stops growing -- so scaling shares up ~5x here
    # cannot make the per-trade TAF component grow by more than the cap allows.
    taf_uncapped_big = FINRA_TAF_RATE * big_shares
    results.append(check("TAF cap: uncapped math would exceed the cap here", taf_uncapped_big > FINRA_TAF_CAP, True))
    notional_big = 10.0 * big_shares
    expect_capped = (0.0 - SEC_FEE_RATE * notional_big - FINRA_TAF_CAP - FINRA_CAT_RATE * big_shares) / notional_big * 1e4
    results.append(check("TAF cap: binds at 200,000 shares", above, expect_capped, tol=1e-9))
    results.append(check("TAF cap: below the knee is a different (worse per-share) number", below != above, True))

    # ---- error handling: nonsense enum values are rejected once a fee is actually asked for ----
    results.append(raises("bad schedule raises", lambda: fees_bps(50.0, 100, "buy", "maker", "bogus")))
    results.append(raises("bad side raises (retail)", lambda: fees_bps(50.0, 100, "sideways", "maker", "retail")))
    results.append(raises("bad liquidity raises (dma)", lambda: fees_bps(50.0, 100, "buy", "???", "dma")))

    passed = sum(results)
    print(f"\n{passed}/{len(results)} passed")
    if passed != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
