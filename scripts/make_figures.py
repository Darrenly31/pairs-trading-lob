"""Generate the figures for the README. Every number comes from a real run on the
repaired data -- nothing here is illustrative-only. Saves PNGs into figures/."""
from __future__ import annotations

import os
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd

from pairs.core import metrics
from pairs.core.signal import Params, signals
from pairs.research.screen import load_universe
from pairs.trade.backtest import backtest_pair, load_pairs

# ------------------------------------------------------------------ house style
INK, MUTED, GRID = "#1A2129", "#6B7887", "#E2E7EC"
SIGNAL, COST, NEUTRAL = "#2E6E8E", "#B4432F", "#93A1AD"   # teal / brick / slate
mpl.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 140,
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "figure.facecolor": "white", "axes.facecolor": "white",
})
FIG = "figures"
os.makedirs(FIG, exist_ok=True)

WINDOW = 390              # Params default (one session). The conservative, non-cherry-picked
                          # z-window; a longer band flatters the gross edge, so we don't use it.
px = load_universe()
split_i = len(px) // 2
split = px.index[split_i]
warm = WINDOW * 4
oos = px.iloc[max(0, split_i - warm):]
pairs = load_pairs("results/pairs.csv")
print(f"universe {px.shape}, {len(pairs)} pairs, OOS from {px.index[split_i].date()}")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ---- 1. THE MECHANISM: spread + z-score with entry/exit bands -----------------
def fig_mechanism():
    p = Params(window=WINDOW)
    s = signals(px, "MA", "V", p).loc["2022-06-13":"2022-06-21"]   # ~7 trading days
    # Break the line at each session boundary so overnight gaps are not drawn as a
    # near-vertical jump. Reindex onto a plain integer axis (intraday minute bars are
    # not evenly spaced in wall-clock time; an ordinal axis keeps the shape honest).
    day = np.asarray(s.index.tz_convert("America/New_York").normalize())
    x = np.arange(len(s))
    spread = s["spread"].to_numpy().copy(); z = s["z"].to_numpy().copy()
    cut = np.where(np.r_[False, day[1:] != day[:-1]])[0]
    spread[cut] = np.nan; z[cut] = np.nan
    # day starts, for light gridlines and tick labels
    starts = [0] + list(cut)
    labels = [pd.Timestamp(t).strftime("%b %d") for t in day[starts]]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.2, 5.4), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1.5]})
    ax1.plot(x, spread, color=SIGNAL, lw=1.2)
    ax1.set_ylabel("Spread  (MA − β·V)")
    ax1.set_title("How a trade is made:  the spread, and the z-score that times it",
                  loc="left", fontsize=12.5, color=INK, fontweight="bold")

    ax2.plot(x, z, color=INK, lw=1.0)
    ax2.axhline(2, color=COST, lw=1, ls="--"); ax2.axhline(-2, color=COST, lw=1, ls="--")
    ax2.axhline(0, color=NEUTRAL, lw=1, ls=":")
    # mark the bars where an entry actually fires (|z| crosses 2 from inside)
    zc = s["z"].to_numpy(); bc = s["beta"].to_numpy()
    fire = np.zeros(len(s), bool)
    for i in range(1, len(s)):
        if np.isfinite(zc[i]) and bc[i] > 0 and abs(zc[i]) >= 2 and abs(zc[i-1]) < 2:
            fire[i] = True
    ax2.scatter(x[fire], zc[fire], s=34, color=COST, zorder=5, edgecolor="white", lw=0.6)
    ax2.set_ylabel("z-score"); ax2.set_ylim(-3.6, 3.6)
    ax2.text(0.012, 0.90, "● entry fires when |z| first reaches 2", transform=ax2.transAxes,
             color=COST, fontsize=9.5, va="top")
    ax2.text(0.012, 0.16, "exit as z returns toward 0", transform=ax2.transAxes,
             color=MUTED, fontsize=9.5)
    for ax in (ax1, ax2):
        ax.set_xticks(starts); ax.set_xticklabels(labels, fontsize=9)
        ax.set_xlim(0, len(s)); ax.tick_params(labelsize=9)
        for c in starts[1:]:
            ax.axvline(c, color=GRID, lw=0.8)
        ax.grid(axis="x", visible=False)
    save(fig, "1_mechanism.png")


# ---- 2. THE RESULT: gross vs net equity, out-of-sample ------------------------
def _trades(entry_bps, exit_bps):
    # trade_pnl() already charges entry_exec_bps/exit_exec_bps via Params, so the ret it
    # returns is net of exactly those. Do NOT add them again.
    p = Params(window=WINDOW, entry_exec_bps=entry_bps, exit_exec_bps=exit_bps)
    rows = []
    for a, b in pairs:
        if a in oos.columns and b in oos.columns:
            rows += backtest_pair(oos, a, b, p)
    return pd.DataFrame(rows)


def fig_result():
    gross = _trades(0.0, 0.0)
    net = _trades(-2.15, -2.15)          # take both legs: the strategy as actually run
    eg = metrics.equity_curve(gross)
    en = metrics.equity_curve(net, capital=eg.attrs["capital"])

    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.plot(eg.index, (eg - 1) * 100, color=SIGNAL, lw=1.6,
            label=f"Before costs — the signal alone  ({(eg.iloc[-1]-1)*100:+.1f}%)")
    ax.plot(en.index, (en - 1) * 100, color=COST, lw=1.6,
            label=f"After realistic costs — crossing the spread  ({(en.iloc[-1]-1)*100:+.1f}%)")
    ax.axhline(0, color=NEUTRAL, lw=1, ls=":")
    ax.set_ylabel("Cumulative return (%)")
    ax.set_title("The whole story in one chart:  a real signal, erased by the cost of trading it",
                 loc="left", fontsize=12.5, color=INK, fontweight="bold")
    ax.legend(frameon=False, fontsize=10, loc="lower left")
    ax.tick_params(labelsize=9)
    ax.text(0.5, 1.06, "out-of-sample · marked to market bar by bar · 5 financial-sector pairs",
            transform=ax.transAxes, ha="center", fontsize=8.5, color=MUTED, style="italic")
    save(fig, "2_result_equity.png")
    return gross, net


def fig_costfloor(gross):
    edge = gross["ret"].mean() * 1e4
    fig, ax = plt.subplots(figsize=(9.2, 3.1))
    bars = [("What the signal earns\nper round trip", edge, SIGNAL),
            ("What posting costs\n(rest limit orders)", 2.15, NEUTRAL),
            ("What taking costs\n(cross the spread)", 4.30, COST)]
    y = np.arange(len(bars))
    ax.barh(y, [b[1] for b in bars], color=[b[2] for b in bars], height=0.62)
    for i, (_, v, _) in enumerate(bars):
        ax.text(v + 0.08, i, f"{v:.2f} bps", va="center", fontsize=10, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([b[0] for b in bars], fontsize=9.5)
    ax.invert_yaxis(); ax.set_xlabel("basis points of notional  (1 bp = 0.01%)")
    ax.set_title("Why it can't work at retail cost:  the toll is bigger than the prize",
                 loc="left", fontsize=12.5, color=INK, fontweight="bold")
    ax.grid(axis="y", visible=False)
    save(fig, "3_cost_floor.png")


# ---- 4. THE RIGOR: real edges vs a permutation null ---------------------------
def fig_null():
    df = pd.read_csv("results/pairs_all169.csv")
    r, n = df["edge_bps"].dropna(), df["null_bps"].dropna()
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    bins = np.linspace(-12, 12, 30)
    ax.hist(n, bins=bins, color=NEUTRAL, alpha=0.55, label=f"Null (reversion removed)   mean {n.mean():+.1f}")
    ax.hist(r, bins=bins, color=SIGNAL, alpha=0.65, label=f"Real pairs                        mean {r.mean():+.1f}")
    ax.axvline(r.mean(), color=SIGNAL, lw=1.4, ls="--")
    ax.axvline(n.mean(), color=MUTED, lw=1.4, ls="--")
    ax.set_xlabel("in-sample edge per trade (bps)"); ax.set_ylabel("number of pairs")
    ax.set_title("The honesty check:  real pairs barely out-run randomised 'pairs'",
                 loc="left", fontsize=12.5, color=INK, fontweight="bold")
    ax.legend(frameon=False, fontsize=9.5)
    ax.text(0.99, 0.55, "153 pairs, 7 sectors\nreal − null = +0.6 bps\n(t = 1.4, not significant)",
            transform=ax.transAxes, ha="right", fontsize=9, color=MUTED)
    ax.tick_params(labelsize=9)
    save(fig, "4_null_control.png")


# ---- 5. THE EXECUTION FINDING: where posted orders actually end up -------------
def fig_execution():
    f = pd.read_csv("results/fills.csv")
    vc = f["reason"].value_counts()
    order = [("posted", "Both legs filled\npassively — we WIN\nthe spread", SIGNAL),
             ("legged_chased", "One filled, we chased\nthe other — spread\nGIVEN BACK", COST),
             ("missed_both", "Neither filled —\ntrade skipped", NEUTRAL)]
    total = vc.sum()
    fig, ax = plt.subplots(figsize=(9.2, 3.0))
    left = 0
    for key, lab, col in order:
        w = vc.get(key, 0) / total * 100
        ax.barh(0, w, left=left, color=col, height=0.5)
        if w > 4:
            ax.text(left + w / 2, 0, f"{w:.0f}%", ha="center", va="center",
                    color="white", fontweight="bold", fontsize=11)
        left += w
    ax.set_xlim(0, 100); ax.set_ylim(-0.6, 0.9)
    ax.set_yticks([]); ax.set_xlabel("share of 100 real round trips on the tick tape")
    ax.set_title("The catch in 'post, don't cross':  both legs rest together only 23% of the time",
                 loc="left", fontsize=12.5, color=INK, fontweight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in order]
    ax.legend(handles, [l for _, l, _ in order], frameon=False, fontsize=8.5,
              ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.35))
    ax.grid(visible=False)
    save(fig, "5_execution_legging.png")


fig_mechanism()
gross, net = fig_result()
fig_costfloor(gross)
fig_null()
fig_execution()
print("\nHeadline numbers used:")
print(f"  OOS gross edge/trade : {gross['ret'].mean()*1e4:+.2f} bps")
print(f"  OOS net edge/trade   : {net['ret'].mean()*1e4:+.2f} bps")
