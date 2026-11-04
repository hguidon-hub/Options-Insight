"""Black-Scholes-Merton pricing, Greeks and implied volatility.

Pure functions only (no network, no I/O) so that every formula can be unit-tested.

Conventions
-----------
* Rates and dividend yields are continuously compounded, annualised decimals (0.04 = 4%).
* Time to expiry ``T`` is in years (calendar days / 365).
* Vega is per 1 volatility point (sigma +0.01), Rho per 1% rate move (r +0.01),
  Theta per calendar day. These are the units traders quote, not raw derivatives.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

DAYS_IN_YEAR = 365.0

CALL = "C"
PUT = "P"


def norm_pdf(x: float) -> float:
    """Standard normal density."""
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def norm_cdf(x: float) -> float:
    """Standard normal cumulative distribution (via erfc, accurate in the tails)."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def normalize_option_type(option_type: str) -> str:
    """Map 'c', 'call', 'P', 'put'... to 'C' or 'P'. Anything else is an error.

    The original version silently treated any unknown input as a put.
    """
    value = str(option_type).strip().upper()
    if value in ("C", "CALL"):
        return CALL
    if value in ("P", "PUT"):
        return PUT
    raise ValueError(f"Option type must be C/Call or P/Put, got {option_type!r}.")


@dataclass(frozen=True)
class BSResult:
    price: float
    delta: float
    gamma: float
    vega: float  # per 1 vol point
    theta: float  # per calendar day
    rho: float  # per 1% rate move
    d1: float
    d2: float
    prob_itm: float  # risk-neutral probability of finishing in the money, N(d2) / N(-d2)


def _validate(S: float, K: float, T: float, sigma: float) -> None:
    if S <= 0:
        raise ValueError("Spot price must be positive.")
    if K <= 0:
        raise ValueError("Strike must be positive.")
    if T <= 0:
        raise ValueError("Time to expiry must be positive (option expired or expires today).")
    if sigma <= 0:
        raise ValueError("Volatility must be positive.")


def black_scholes(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    option_type: str = CALL,
) -> BSResult:
    """Price a European option with Black-Scholes-Merton (continuous dividend yield q)."""
    _validate(S, K, T, sigma)
    option_type = normalize_option_type(option_type)

    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t

    df_q = math.exp(-q * T)  # dividend discount factor
    df_r = math.exp(-r * T)  # rate discount factor
    pdf_d1 = norm_pdf(d1)

    # Gamma and vega are identical for calls and puts.
    gamma = df_q * pdf_d1 / (S * sigma * sqrt_t)
    vega_raw = S * df_q * pdf_d1 * sqrt_t
    decay = -S * df_q * pdf_d1 * sigma / (2.0 * sqrt_t)

    if option_type == CALL:
        price = S * df_q * norm_cdf(d1) - K * df_r * norm_cdf(d2)
        delta = df_q * norm_cdf(d1)
        theta_annual = decay - r * K * df_r * norm_cdf(d2) + q * S * df_q * norm_cdf(d1)
        rho_raw = K * T * df_r * norm_cdf(d2)
        prob_itm = norm_cdf(d2)
    else:
        price = K * df_r * norm_cdf(-d2) - S * df_q * norm_cdf(-d1)
        delta = -df_q * norm_cdf(-d1)
        theta_annual = decay + r * K * df_r * norm_cdf(-d2) - q * S * df_q * norm_cdf(-d1)
        rho_raw = -K * T * df_r * norm_cdf(-d2)
        prob_itm = norm_cdf(-d2)

    return BSResult(
        price=price,
        delta=delta,
        gamma=gamma,
        vega=vega_raw / 100.0,
        theta=theta_annual / DAYS_IN_YEAR,
        rho=rho_raw / 100.0,
        d1=d1,
        d2=d2,
        prob_itm=prob_itm,
    )


def intrinsic_value(S: float, K: float, option_type: str) -> float:
    option_type = normalize_option_type(option_type)
    return max(S - K, 0.0) if option_type == CALL else max(K - S, 0.0)


def no_arbitrage_bounds(
    S: float, K: float, T: float, r: float, q: float, option_type: str
) -> tuple[float, float]:
    """Model-free (lower, upper) bounds for a European option price."""
    option_type = normalize_option_type(option_type)
    fwd_s = S * math.exp(-q * T)
    pv_k = K * math.exp(-r * T)
    if option_type == CALL:
        return max(fwd_s - pv_k, 0.0), fwd_s
    return max(pv_k - fwd_s, 0.0), pv_k


def implied_volatility(
    price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    q: float = 0.0,
    option_type: str = CALL,
    tol: float = 1e-8,
    max_iter: int = 200,
    sigma_low: float = 1e-4,
    sigma_high: float = 5.0,
) -> float | None:
    """Invert Black-Scholes for sigma. Returns None when no volatility can match the price.

    Safeguarded Newton-Raphson: a Newton step is taken when it stays inside the current
    bracket, otherwise we bisect. Price is monotonic in sigma, so the bracket always
    converges, even deep ITM/OTM where vega is tiny and pure Newton blows up.
    """
    if price is None or not math.isfinite(price) or T <= 0:
        return None
    option_type = normalize_option_type(option_type)

    lower, upper = no_arbitrage_bounds(S, K, T, r, q, option_type)
    if price <= lower + 1e-12 or price >= upper:
        return None  # violates no-arbitrage (stale quote, wide spread, American early-exercise premium)

    def f(sig: float) -> float:
        return black_scholes(S, K, T, r, sig, q, option_type).price - price

    lo, hi = sigma_low, sigma_high
    f_lo, f_hi = f(lo), f(hi)
    if f_lo > 0 or f_hi < 0:
        return None  # target outside the searchable volatility range

    sigma = 0.3
    for _ in range(max_iter):
        res = black_scholes(S, K, T, r, sigma, q, option_type)
        diff = res.price - price
        if abs(diff) < tol:
            return sigma
        if diff > 0:
            hi = sigma
        else:
            lo = sigma
        vega_raw = res.vega * 100.0
        newton = sigma - diff / vega_raw if vega_raw > 1e-12 else None
        sigma = newton if newton is not None and lo < newton < hi else 0.5 * (lo + hi)
        if hi - lo < 1e-12:
            return sigma
    return sigma


def put_call_parity_gap(
    call: float, put: float, S: float, K: float, T: float, r: float, q: float = 0.0
) -> float:
    """C - P - (S e^{-qT} - K e^{-rT}). Zero for European options under no-arbitrage."""
    return call - put - (S * math.exp(-q * T) - K * math.exp(-r * T))
