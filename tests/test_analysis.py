"""Offline tests of the data pipeline using a fake yfinance ticker."""

import math
import unittest
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd

from optionsinsight import market_data as md
from optionsinsight.analysis import analyze, build_option_history
from optionsinsight.pricing import black_scholes
from optionsinsight.report import format_report

AS_OF = date(2026, 11, 4)


def make_close(n=260, start=100.0, daily_vol=0.015, seed=7, end=AS_OF):
    rng = np.random.default_rng(seed)
    rets = rng.normal(0, daily_vol, n)
    idx = pd.bdate_range(end=pd.Timestamp(end), periods=n)
    path = np.exp(np.cumsum(rets))
    return pd.Series(start * path / path[-1], index=idx, name="Close")  # last close == start


class FakeTicker:
    """Mimics the parts of yfinance.Ticker used by the app."""

    def __init__(self, close, strikes=(90, 95, 100, 105, 110), expiries=("2026-12-18", "2027-01-15"), vol=0.30):
        self._close = close
        self.options = expiries
        self.fast_info = {"last_price": float(close.iloc[-1])}
        self.info = {"dividendRate": 1.0}
        self.dividends = pd.Series(dtype=float)
        self._strikes = strikes
        self._vol = vol

    def history(self, period="1y", interval="1d", auto_adjust=True):
        return pd.DataFrame({"Close": self._close})

    def option_chain(self, expiry):
        S = float(self._close.iloc[-1])
        T = (pd.Timestamp(expiry).date() - AS_OF).days / 365.0
        def side(kind):
            rows = []
            for K in self._strikes:
                fair = black_scholes(S, K, T, 0.04, self._vol, 1.0 / S, kind).price
                rows.append({"strike": float(K), "bid": fair * 0.98, "ask": fair * 1.02, "lastPrice": fair,
                             "volume": 10.0, "openInterest": float("nan"), "impliedVolatility": self._vol})
            return pd.DataFrame(rows)
        return SimpleNamespace(calls=side("C"), puts=side("P"))


class TestMarketHelpers(unittest.TestCase):
    def test_historical_volatility_known_value(self):
        # alternating +a / -a log returns: sample std = a * sqrt(n/(n-1))
        a, n = 0.01, 100
        logp = np.cumsum([a if i % 2 == 0 else -a for i in range(n)])
        close = pd.Series(np.exp(np.concatenate([[0.0], logp])))
        expected = a * math.sqrt(n / (n - 1)) * math.sqrt(252)
        self.assertAlmostEqual(md.historical_volatility(close), expected, places=10)

    def test_nearest_expiry(self):
        listed = ("2026-11-20", "2026-12-18", "2027-01-15")
        self.assertEqual(md.nearest_expiry(listed, date(2026, 12, 1)), date(2026, 11, 20))
        self.assertEqual(md.nearest_expiry(listed, date(2026, 12, 10)), date(2026, 12, 18))
        self.assertEqual(md.nearest_expiry(listed, date(2026, 11, 20)), date(2026, 11, 20))

    def test_quote_mid_and_fallbacks(self):
        chain = pd.DataFrame([
            {"strike": 100.0, "bid": 2.0, "ask": 2.2, "lastPrice": 5.0, "volume": float("nan"), "openInterest": 3.0},
            {"strike": 105.0, "bid": 0.0, "ask": 0.0, "lastPrice": 1.1, "volume": 1.0, "openInterest": 0.0},
        ])
        q = md.select_contract(chain, 99)
        self.assertEqual(q.strike, 100.0)
        self.assertAlmostEqual(q.market_price, 2.1)
        self.assertEqual(q.volume, 0)
        self.assertTrue(q.is_liquid)
        q2 = md.select_contract(chain, 104)
        self.assertAlmostEqual(q2.market_price, 1.1)  # falls back to last trade
        self.assertFalse(q2.is_liquid)

    def test_trailing_dividend_yield(self):
        divs = pd.Series([0.5, 0.5, 0.5], index=pd.to_datetime(["2025-06-01", "2026-03-01", "2026-09-01"]))
        self.assertAlmostEqual(md.trailing_dividend_yield(divs, 100.0, AS_OF), 0.01)

    def test_tbill_conversion(self):
        self.assertAlmostEqual(md.tbill_yield_to_continuous(4.0), math.log(1.04))


class TestAnalysis(unittest.TestCase):
    def setUp(self):
        self.close = make_close()
        self.ticker = FakeTicker(self.close)

    def test_snaps_strike_and_expiry_and_recovers_iv(self):
        a = analyze(self.ticker, "test", strike=101, expiry=date(2026, 12, 15), option_type="call", rate=0.04, as_of=AS_OF)
        self.assertEqual(a.expiry, date(2026, 12, 18))
        self.assertIn(a.strike, (100.0, 105.0))
        self.assertEqual(len(a.warnings), 2)  # expiry + strike snapped
        # chain was generated at 30% vol and quoted symmetrically around fair value
        self.assertAlmostEqual(a.implied_vol, 0.30, places=3)
        self.assertIsNotNone(a.market_greeks)
        report = format_report(a)
        self.assertIn("TEST", report)
        self.assertIn("Implied vol", report)

    def test_rejects_expired_option(self):
        ticker = FakeTicker(self.close, expiries=("2026-10-16",))
        with self.assertRaises(ValueError):
            analyze(ticker, "X", 100, date(2026, 10, 16), "P", rate=0.04, as_of=AS_OF)

    def test_history_has_no_lookahead(self):
        expiry = date(2027, 1, 15)
        h1 = build_option_history(self.close, 100, expiry, 0.04, 0.0, "C")
        shocked = self.close.copy()
        shocked.iloc[-5:] *= 1.5  # change the last week only
        h2 = build_option_history(shocked, 100, expiry, 0.04, 0.0, "C")
        common = h1.index[h1.index < shocked.index[-5]]
        pd.testing.assert_series_equal(h1.loc[common, "option_value"], h2.loc[common, "option_value"])
        self.assertTrue((h1["option_value"] > 0).all())
        self.assertLessEqual(h1.index[-1], pd.Timestamp(AS_OF))


if __name__ == "__main__":
    unittest.main()
