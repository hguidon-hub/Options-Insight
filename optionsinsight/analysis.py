"""Assemble market data and pricing into one option analysis."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from . import market_data as md
from .pricing import (
    DAYS_IN_YEAR,
    BSResult,
    black_scholes,
    implied_volatility,
    intrinsic_value,
    normalize_option_type,
)


@dataclass
class OptionAnalysis:
    symbol: str
    option_type: str
    spot: float
    requested_strike: float
    strike: float  # listed strike actually analysed
    requested_expiry: date
    expiry: date  # listed expiry actually analysed
    as_of: date
    T: float
    rate: float
    rate_source: str
    dividend_yield: float
    hist_vol: float
    quote: md.OptionQuote
    model: BSResult  # priced with historical volatility
    implied_vol: float | None
    market_greeks: BSResult | None  # priced with implied volatility (market-consistent Greeks)
    close: pd.Series = field(repr=False)
    warnings: list[str] = field(default_factory=list)

    @property
    def days_to_expiry(self) -> int:
        return (self.expiry - self.as_of).days

    @property
    def intrinsic(self) -> float:
        return intrinsic_value(self.spot, self.strike, self.option_type)

    @property
    def market_price(self) -> float | None:
        return self.quote.market_price

    @property
    def mispricing(self) -> float | None:
        """Market premium minus model value (positive = market richer than historical vol implies)."""
        if self.market_price is None:
            return None
        return self.market_price - self.model.price

    @property
    def vol_premium(self) -> float | None:
        """Implied minus realised volatility, in vol points (decimal)."""
        if self.implied_vol is None:
            return None
        return self.implied_vol - self.hist_vol

    @property
    def breakeven(self) -> float:
        premium = self.market_price if self.market_price is not None else self.model.price
        return self.strike + premium if self.option_type == "C" else self.strike - premium


def analyze(
    ticker,
    symbol: str,
    strike: float,
    expiry: date,
    option_type: str,
    rate: float | None = None,
    as_of: date | None = None,
    vol_period: str = "1y",
) -> OptionAnalysis:
    """Full analysis of one listed option. ``ticker`` is a yfinance.Ticker (or a test fake)."""
    option_type = normalize_option_type(option_type)
    as_of = as_of or date.today()
    warnings: list[str] = []

    if strike <= 0:
        raise ValueError("Strike must be positive.")

    # 1. Snap to a contract that actually trades: listed expiry, then listed strike.
    listed_expiry = md.nearest_expiry(ticker.options, expiry)
    if listed_expiry != expiry:
        warnings.append(f"{expiry} is not a listed expiry; using nearest listed date {listed_expiry}.")
    if listed_expiry <= as_of:
        raise ValueError("The selected option expires today or has already expired.")

    quote = md.get_option_quote(ticker, listed_expiry, strike, option_type)
    if abs(quote.strike - strike) > 1e-9:
        warnings.append(
            f"Strike {strike:g} is not listed; using nearest listed strike {quote.strike:g} "
            "so that model and market refer to the same contract."
        )
    K = quote.strike

    # 2. Market inputs.
    spot = md.get_spot(ticker)
    close = md.get_close_history(ticker, vol_period)
    hist_vol = md.historical_volatility(close)
    q = md.get_dividend_yield(ticker, spot, as_of)
    if rate is None:
        rate, rate_source = md.get_risk_free_rate()
    else:
        rate_source = "user input"
    T = (listed_expiry - as_of).days / DAYS_IN_YEAR

    # 3. Model value with realised vol, and implied vol from the market premium.
    model = black_scholes(spot, K, T, rate, hist_vol, q, option_type)
    implied = None
    market_greeks = None
    if quote.market_price is not None:
        implied = implied_volatility(quote.market_price, spot, K, T, rate, q, option_type)
        if implied is None:
            warnings.append(
                "Market premium violates European no-arbitrage bounds; no implied vol "
                "(stale or wide quote, or American early-exercise premium)."
            )
        else:
            market_greeks = black_scholes(spot, K, T, rate, implied, q, option_type)
    else:
        warnings.append("No usable market premium (no bid/ask and no last trade).")

    if implied is not None and not 0.05 <= abs(model.delta) <= 0.95:
        warnings.append(
            "Deep in/out-of-the-money: the premium barely depends on volatility, "
            "so the implied vol is numerically unreliable."
        )
    if quote.market_price is not None and not quote.is_liquid:
        warnings.append("Illiquid contract: bid-ask spread above 20% of mid or one-sided book.")

    return OptionAnalysis(
        symbol=symbol.upper(),
        option_type=option_type,
        spot=spot,
        requested_strike=strike,
        strike=K,
        requested_expiry=expiry,
        expiry=listed_expiry,
        as_of=as_of,
        T=T,
        rate=rate,
        rate_source=rate_source,
        dividend_yield=q,
        hist_vol=hist_vol,
        quote=quote,
        model=model,
        implied_vol=implied,
        market_greeks=market_greeks,
        close=close,
        warnings=warnings,
    )


def build_option_history(
    close: pd.Series,
    strike: float,
    expiry: date,
    rate: float,
    dividend_yield: float,
    option_type: str,
    window: int = 30,
    lookback_days: int = 90,
) -> pd.DataFrame:
    """Theoretical option value through time, repriced each day with info available that day.

    Volatility on date t is the rolling ``window``-day realised vol of returns up to and
    including t, so there is no look-ahead. This is a model reconstruction, not the
    historical traded premium (Yahoo does not provide historical option prices).
    """
    option_type = normalize_option_type(option_type)
    close = close.dropna()
    rets = np.log(close / close.shift(1))
    roll_vol = rets.rolling(window).std(ddof=1) * math.sqrt(md.TRADING_DAYS)

    start = close.index[-1] - pd.Timedelta(days=lookback_days)
    rows = []
    for ts, spot in close.items():
        if ts < start:
            continue
        vol = roll_vol.loc[ts]
        day = ts.date()
        days_left = (expiry - day).days
        if pd.isna(vol) or vol <= 0 or days_left <= 0:
            continue
        res = black_scholes(float(spot), strike, days_left / DAYS_IN_YEAR, rate, float(vol), dividend_yield, option_type)
        rows.append({"date": ts, "spot": float(spot), "rolling_vol": float(vol), "option_value": res.price, "delta": res.delta})

    return pd.DataFrame(rows, columns=["date", "spot", "rolling_vol", "option_value", "delta"]).set_index("date")
