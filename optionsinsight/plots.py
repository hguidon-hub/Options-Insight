"""One-page 2x2 dashboard for an option analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .analysis import OptionAnalysis
from .pricing import black_scholes

BLUE, RED, GREY, GREEN, ORANGE = "#1f4e79", "#c0392b", "#7f8c8d", "#1e8449", "#d68910"


def plot_dashboard(a: OptionAnalysis, history: pd.DataFrame, save_path: str | None = None, show: bool = True):
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    name = "Call" if a.option_type == "C" else "Put"
    vol = a.implied_vol or a.hist_vol
    premium = a.market_price if a.market_price is not None else a.model.price

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"{a.symbol} {a.strike:g} {name} — expiry {a.expiry} — as of {a.as_of}", fontsize=14, fontweight="bold")

    # 1. Spot vs theoretical option value
    ax = axes[0, 0]
    if not history.empty:
        ax.plot(history.index, history["spot"], color=BLUE, lw=1.8, label="Spot")
        ax.set_ylabel("Spot", color=BLUE)
        ax2 = ax.twinx()
        ax2.plot(history.index, history["option_value"], color=RED, lw=1.8, label="Option (BS, rolling vol)")
        ax2.set_ylabel("Theoretical option value", color=RED)
    ax.axhline(a.strike, color=GREY, ls=":", lw=1)
    ax.set_title("Spot vs theoretical option value (no look-ahead)")
    ax.grid(alpha=0.3)

    # 2. Realised vs implied volatility
    ax = axes[0, 1]
    if not history.empty:
        ax.plot(history.index, history["rolling_vol"] * 100, color=ORANGE, lw=1.8, label="30d realised vol")
    ax.axhline(a.hist_vol * 100, color=GREY, ls="--", lw=1.2, label=f"1y realised {a.hist_vol:.1%}")
    if a.implied_vol is not None:
        ax.axhline(a.implied_vol * 100, color=RED, ls="-", lw=1.5, label=f"Implied {a.implied_vol:.1%}")
    ax.set_ylabel("Volatility (%)")
    ax.set_title("Realised vs implied volatility")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)

    # 3. P&L at expiry vs P&L today
    ax = axes[1, 0]
    spots = np.linspace(min(a.spot, a.strike) * 0.6, max(a.spot, a.strike) * 1.4, 300)
    if a.option_type == "C":
        payoff = np.maximum(spots - a.strike, 0.0)
    else:
        payoff = np.maximum(a.strike - spots, 0.0)
    today = np.array([black_scholes(s, a.strike, a.T, a.rate, vol, a.dividend_yield, a.option_type).price for s in spots])
    ax.plot(spots, payoff - premium, color=BLUE, lw=2, label="P&L at expiry")
    ax.plot(spots, today - premium, color=GREEN, lw=1.5, ls="--", label="P&L today (mark-to-model)")
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(a.spot, color=GREY, ls=":", lw=1, label=f"Spot {a.spot:,.2f}")
    ax.axvline(a.breakeven, color=RED, ls=":", lw=1, label=f"Breakeven {a.breakeven:,.2f}")
    ax.set_xlabel("Underlying price")
    ax.set_ylabel("P&L per unit (long 1 option)")
    ax.set_title(f"Long {name.lower()} P&L — premium {premium:,.2f}")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)

    # 4. Delta and gamma across spot
    ax = axes[1, 1]
    res = [black_scholes(s, a.strike, a.T, a.rate, vol, a.dividend_yield, a.option_type) for s in spots]
    ax.plot(spots, [r.delta for r in res], color=BLUE, lw=2, label="Delta")
    ax.set_ylabel("Delta", color=BLUE)
    ax2 = ax.twinx()
    ax2.plot(spots, [r.gamma for r in res], color=ORANGE, lw=1.5, label="Gamma")
    ax2.set_ylabel("Gamma", color=ORANGE)
    ax.axvline(a.spot, color=GREY, ls=":", lw=1)
    ax.axvline(a.strike, color=RED, ls=":", lw=1)
    ax.set_xlabel("Underlying price")
    ax.set_title("Delta / gamma profile today")
    ax.grid(alpha=0.3)

    for ax in (axes[0, 0], axes[0, 1]):
        locator = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
    if show:
        plt.show()
    return fig
