"""Market data access (Yahoo Finance via yfinance) plus the pure helpers that process it.

Network calls live in thin wrappers taking a ``ticker`` object; everything that can be
computed from plain pandas data is a separate pure function, so it is unit-testable offline
with a fake ticker.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import pandas as pd

TRADING_DAYS = 252
RISK_FREE_TICKER = "^IRX"  # 13-week US T-bill yield, quoted in percent
FALLBACK_RISK_FREE_RATE = 0.04
ILLIQUID_SPREAD = 0.20  # bid-ask spread above 20% of mid => quote not reliable


def load_ticker(symbol: str):
    import yfinance as yf  # imported lazily so tests run without the package

    return yf.Ticker(symbol)


# ---------------------------------------------------------------------------
# Spot, history, volatility
# ---------------------------------------------------------------------------

def get_spot(ticker) -> float:
    """Last traded price: fast_info first, then the last 1-minute bar, then last daily close."""
    try:
        price = float(ticker.fast_info["last_price"])
        if math.isfinite(price) and price > 0:
            return price
    except Exception:
        pass
    for period, interval in (("1d", "1m"), ("5d", "1d")):
        data = ticker.history(period=period, interval=interval)
        if data is not None and not data.empty:
            return float(data["Close"].dropna().iloc[-1])
    raise RuntimeError("No price available for this ticker.")


def get_close_history(ticker, period: str = "1y") -> pd.Series:
    data = ticker.history(period=period, interval="1d", auto_adjust=True)
    if data is None or data.empty:
        raise RuntimeError("No price history available for this ticker.")
    close = data["Close"].dropna()
    close.index = pd.to_datetime(close.index)
    return close


def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1)).dropna()


def historical_volatility(close: pd.Series, window: int | None = None) -> float:
    """Annualised close-to-close volatility of daily log returns.

    ``window`` = number of most recent returns to use (None = whole series).
    """
    rets = log_returns(close)
    if window is not None:
        rets = rets.iloc[-window:]
    if len(rets) < 2:
        raise ValueError("Not enough price history to estimate volatility.")
    return float(rets.std(ddof=1) * math.sqrt(TRADING_DAYS))


# ---------------------------------------------------------------------------
# Dividends and rates
# ---------------------------------------------------------------------------

def trailing_dividend_yield(dividends: pd.Series, spot: float, as_of: date) -> float:
    """Sum of cash dividends paid over the last 365 days divided by spot."""
    if dividends is None or len(dividends) == 0 or spot <= 0:
        return 0.0
    idx = pd.to_datetime(dividends.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    start = pd.Timestamp(as_of) - pd.Timedelta(days=365)
    paid = dividends.to_numpy()[(idx > start) & (idx <= pd.Timestamp(as_of))]
    return float(paid.sum() / spot)


def get_dividend_yield(ticker, spot: float, as_of: date | None = None) -> float:
    """Forward dividend rate / spot when Yahoo has it, else trailing 12-month dividends / spot.

    Yahoo's ``dividendYield`` field changed units across yfinance versions (decimal vs
    percent), so we rebuild the yield from cash amounts instead of trusting it.
    """
    as_of = as_of or date.today()
    try:
        rate = (ticker.info or {}).get("dividendRate")
        if rate and spot > 0:
            return float(rate) / spot
    except Exception:
        pass
    try:
        return trailing_dividend_yield(ticker.dividends, spot, as_of)
    except Exception:
        return 0.0


def tbill_yield_to_continuous(yield_pct: float) -> float:
    """Convert a T-bill yield quoted in percent (e.g. 4.25) to a continuous rate."""
    return math.log1p(yield_pct / 100.0)


def get_risk_free_rate() -> tuple[float, str]:
    """Return (continuous rate, source label). Falls back to a constant if Yahoo fails."""
    try:
        data = load_ticker(RISK_FREE_TICKER).history(period="5d", interval="1d")
        last = float(data["Close"].dropna().iloc[-1])
        if math.isfinite(last) and last > 0:
            return tbill_yield_to_continuous(last), f"{RISK_FREE_TICKER} 13w T-bill"
    except Exception:
        pass
    return FALLBACK_RISK_FREE_RATE, "fallback constant (use --rate to override)"


# ---------------------------------------------------------------------------
# Option chain
# ---------------------------------------------------------------------------

def nearest_expiry(listed: list[str] | tuple[str, ...], target: date) -> date:
    """Listed expiry closest to the requested date (ties go to the later one)."""
    if not listed:
        raise RuntimeError("No listed options for this ticker.")
    dates = [datetime.strptime(d, "%Y-%m-%d").date() for d in listed]
    return min(dates, key=lambda d: (abs((d - target).days), -d.toordinal()))


@dataclass(frozen=True)
class OptionQuote:
    strike: float
    bid: float | None
    ask: float | None
    last: float | None
    volume: int
    open_interest: int
    yahoo_iv: float | None

    @property
    def mid(self) -> float | None:
        if self.bid and self.ask and self.bid > 0 and self.ask >= self.bid:
            return 0.5 * (self.bid + self.ask)
        return None

    @property
    def market_price(self) -> float | None:
        """Bid-ask mid when the book is two-sided, else last trade."""
        if self.mid is not None:
            return self.mid
        return self.last if self.last and self.last > 0 else None

    @property
    def price_source(self) -> str:
        if self.mid is not None:
            return "bid-ask mid"
        return "last trade (no two-sided quote)" if self.market_price else "none"

    @property
    def spread_pct(self) -> float | None:
        if self.mid is None:
            return None
        return (self.ask - self.bid) / self.mid

    @property
    def is_liquid(self) -> bool:
        return self.spread_pct is not None and self.spread_pct <= ILLIQUID_SPREAD


def _clean(value) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def select_contract(chain: pd.DataFrame, strike: float) -> OptionQuote:
    """Pick the listed contract whose strike is closest to the requested one."""
    if chain is None or chain.empty:
        raise RuntimeError("Empty option chain for this expiry.")
    row = chain.loc[(chain["strike"] - strike).abs().idxmin()]
    return OptionQuote(
        strike=float(row["strike"]),
        bid=_clean(row.get("bid")),
        ask=_clean(row.get("ask")),
        last=_clean(row.get("lastPrice")),
        volume=int(_clean(row.get("volume")) or 0),
        open_interest=int(_clean(row.get("openInterest")) or 0),
        yahoo_iv=_clean(row.get("impliedVolatility")),
    )


def get_option_quote(ticker, expiry: date, strike: float, option_type: str) -> OptionQuote:
    chain = ticker.option_chain(expiry.strftime("%Y-%m-%d"))
    return select_contract(chain.calls if option_type == "C" else chain.puts, strike)
