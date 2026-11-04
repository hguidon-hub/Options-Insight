"""Plain-text report for an OptionAnalysis."""

from __future__ import annotations

from .analysis import OptionAnalysis

WIDTH = 64


def _money(x: float | None, decimals: int = 2) -> str:
    return "n/a" if x is None else f"{x:,.{decimals}f}"


def _pct(x: float | None, decimals: int = 2) -> str:
    return "n/a" if x is None else f"{x * 100:.{decimals}f}%"


def _row(label: str, value: str) -> str:
    return f"  {label:<30}{value:>{WIDTH - 32}}"


def format_report(a: OptionAnalysis) -> str:
    name = "CALL" if a.option_type == "C" else "PUT"
    q = a.quote
    lines = [
        "=" * WIDTH,
        f" {a.symbol} {a.expiry:%d %b %Y} {a.strike:g} {name}".center(WIDTH),
        "=" * WIDTH,
        " CONTRACT",
        _row("Spot", _money(a.spot)),
        _row("Strike (listed)", _money(a.strike)),
        _row("Expiry (listed)", f"{a.expiry} ({a.days_to_expiry}d)"),
        _row("Moneyness S/K", f"{a.spot / a.strike:.3f}"),
        "-" * WIDTH,
        " INPUTS",
        _row("Risk-free rate (cont.)", f"{_pct(a.rate)}  [{a.rate_source}]"),
        _row("Dividend yield", _pct(a.dividend_yield)),
        _row("Historical vol (1y)", _pct(a.hist_vol)),
        _row("Implied vol (from mid)", _pct(a.implied_vol)),
        _row("Yahoo implied vol", _pct(q.yahoo_iv)),
        _row("Vol premium (IV - HV)", "n/a" if a.vol_premium is None else f"{a.vol_premium * 100:+.2f} pts"),
        "-" * WIDTH,
        " VALUATION",
        _row("Model value (BS @ hist vol)", _money(a.model.price, 4)),
        _row(f"Market premium ({q.price_source})", _money(a.market_price, 4)),
    ]
    if a.mispricing is not None and a.model.price > 0:
        lines.append(_row("Market - model", f"{a.mispricing:+,.4f} ({a.mispricing / a.model.price * 100:+.1f}%)"))
    time_value = (a.market_price if a.market_price is not None else a.model.price) - a.intrinsic
    lines += [
        _row("Intrinsic value", _money(a.intrinsic, 4)),
        _row("Time value", _money(time_value, 4)),
        _row("Breakeven at expiry", _money(a.breakeven)),
        _row("Risk-neutral P(ITM)", _pct((a.market_greeks or a.model).prob_itm)),
        "-" * WIDTH,
        " LIQUIDITY",
        _row("Bid / Ask", f"{_money(q.bid)} / {_money(q.ask)}"),
        _row("Spread (% of mid)", _pct(q.spread_pct, 1)),
        _row("Volume / Open interest", f"{q.volume:,} / {q.open_interest:,}"),
        "-" * WIDTH,
    ]

    greeks = a.market_greeks or a.model
    basis = "implied vol" if a.market_greeks else "historical vol (no IV)"
    lines += [
        f" GREEKS (per contract unit, at {basis})",
        _row("Delta", f"{greeks.delta:.4f}"),
        _row("Gamma", f"{greeks.gamma:.5f}"),
        _row("Vega (per vol pt)", f"{greeks.vega:.4f}"),
        _row("Theta (per day)", f"{greeks.theta:.4f}"),
        _row("Rho (per 1% rate)", f"{greeks.rho:.4f}"),
        _row("d1 / d2", f"{greeks.d1:.4f} / {greeks.d2:.4f}"),
        "=" * WIDTH,
    ]
    if a.warnings:
        lines.append(" WARNINGS")
        lines += [f"  ! {w}" for w in a.warnings]
        lines.append("=" * WIDTH)
    return "\n".join(lines)
