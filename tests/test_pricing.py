import math
import unittest

from optionsinsight.pricing import (
    black_scholes,
    implied_volatility,
    intrinsic_value,
    no_arbitrage_bounds,
    normalize_option_type,
    put_call_parity_gap,
)


class TestBlackScholes(unittest.TestCase):
    def test_hull_textbook_values(self):
        # Hull, Options Futures and Other Derivatives, Example 15.6
        call = black_scholes(42, 40, 0.5, 0.10, 0.20, 0.0, "C")
        put = black_scholes(42, 40, 0.5, 0.10, 0.20, 0.0, "P")
        self.assertAlmostEqual(call.price, 4.76, places=2)
        self.assertAlmostEqual(put.price, 0.81, places=2)
        self.assertAlmostEqual(call.d1, 0.7693, places=4)
        self.assertAlmostEqual(call.d2, 0.6278, places=4)

    def test_put_call_parity_with_dividends(self):
        for K in (80, 100, 125):
            args = dict(S=100, K=K, T=0.75, r=0.04, sigma=0.3, q=0.02)
            c = black_scholes(option_type="C", **args).price
            p = black_scholes(option_type="P", **args).price
            self.assertAlmostEqual(put_call_parity_gap(c, p, 100, K, 0.75, 0.04, 0.02), 0.0, places=10)

    def test_greeks_match_finite_differences(self):
        S, K, T, r, sig, q = 100.0, 105.0, 0.4, 0.03, 0.25, 0.015
        for kind in ("C", "P"):
            base = black_scholes(S, K, T, r, sig, q, kind)

            def px(**kw):
                p = dict(S=S, K=K, T=T, r=r, sigma=sig, q=q, option_type=kind)
                p.update(kw)
                return black_scholes(**p).price

            h = 1e-3
            self.assertAlmostEqual(base.delta, (px(S=S + h) - px(S=S - h)) / (2 * h), places=5)
            self.assertAlmostEqual(base.gamma, (px(S=S + h) - 2 * base.price + px(S=S - h)) / h**2, places=4)
            self.assertAlmostEqual(base.vega, (px(sigma=sig + 1e-5) - px(sigma=sig - 1e-5)) / 2e-5 / 100, places=5)
            self.assertAlmostEqual(base.rho, (px(r=r + 1e-5) - px(r=r - 1e-5)) / 2e-5 / 100, places=5)
            dt = 1e-5
            theta_fd = -(px(T=T + dt) - px(T=T - dt)) / (2 * dt) / 365.0
            self.assertAlmostEqual(base.theta, theta_fd, places=6)

    def test_signs(self):
        c = black_scholes(100, 100, 0.5, 0.03, 0.2, 0, "C")
        p = black_scholes(100, 100, 0.5, 0.03, 0.2, 0, "P")
        self.assertTrue(0 < c.delta < 1 and -1 < p.delta < 0)
        self.assertLess(c.theta, 0)
        self.assertGreater(c.rho, 0)
        self.assertLess(p.rho, 0)
        self.assertAlmostEqual(c.prob_itm + p.prob_itm, 1.0, places=12)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            black_scholes(100, 100, 0.0, 0.03, 0.2)
        with self.assertRaises(ValueError):
            black_scholes(100, 100, 0.5, 0.03, -0.1)
        with self.assertRaises(ValueError):
            black_scholes(100, 100, 0.5, 0.03, 0.2, option_type="X")

    def test_option_type_aliases(self):
        self.assertEqual(normalize_option_type(" call "), "C")
        self.assertEqual(normalize_option_type("p"), "P")


class TestImpliedVol(unittest.TestCase):
    def test_round_trip(self):
        for kind in ("C", "P"):
            for K in (50, 90, 100, 110, 180):
                for sig in (0.05, 0.2, 0.6, 1.5):
                    price = black_scholes(100, K, 0.3, 0.04, sig, 0.01, kind).price
                    lower, _ = no_arbitrage_bounds(100, K, 0.3, 0.04, 0.01, kind)
                    if price - lower < 1e-4:
                        continue  # (almost) no time value left: vol is not identifiable
                    iv = implied_volatility(price, 100, K, 0.3, 0.04, 0.01, kind)
                    self.assertIsNotNone(iv, (kind, K, sig))
                    self.assertAlmostEqual(iv, sig, places=5, msg=(kind, K, sig))

    def test_arbitrage_violations_return_none(self):
        # below intrinsic (discounted)
        self.assertIsNone(implied_volatility(1.0, 120, 100, 0.5, 0.03, 0.0, "C"))
        # above the spot
        self.assertIsNone(implied_volatility(130.0, 120, 100, 0.5, 0.03, 0.0, "C"))
        self.assertIsNone(implied_volatility(None, 120, 100, 0.5, 0.03, 0.0, "C"))

    def test_intrinsic(self):
        self.assertEqual(intrinsic_value(110, 100, "C"), 10)
        self.assertEqual(intrinsic_value(110, 100, "P"), 0)


if __name__ == "__main__":
    unittest.main()
