# Options Insight

![tests](https://github.com/hguidon-hub/Options-Insight/actions/workflows/tests.yml/badge.svg)

Command-line tool that prices a **listed equity option** with Black-Scholes-Merton, backs out its
**implied volatility** from the live bid-ask mid, and tells you whether the market is paying more or
less than realised volatility justifies, with the Greeks, liquidity and a one-page chart dashboard.

```
$ python main.py AAPL --strike 230 --expiry 2027-06-18 --type C --save aapl.png
```

## What it does

| Step | Detail |
|---|---|
| Contract selection | Snaps the request to a contract that actually trades: nearest **listed expiry**, then nearest **listed strike**. Model and market are always priced on the same contract. |
| Inputs | Spot (Yahoo), 1-year realised vol (daily log returns), dividend yield rebuilt from cash dividends, risk-free rate from the 13-week T-bill (`^IRX`, converted to continuous compounding) or `--rate`. |
| Pricing | Black-Scholes-Merton with continuous dividend yield: price, Delta, Gamma, Vega, Theta, Rho, d1/d2, risk-neutral P(ITM). |
| Implied volatility | Safeguarded Newton-Raphson (falls back to bisection), checked against no-arbitrage bounds. No SciPy dependency. |
| Market vs model | Mid premium vs BS value at realised vol, and the **volatility risk premium** (IV − HV). |
| Liquidity | Bid/ask, spread as % of mid, volume, open interest; warns on illiquid or one-sided quotes. |
| Dashboard | Spot vs theoretical value (repriced daily with no look-ahead), realised vs implied vol, P&L at expiry vs P&L today, Delta/Gamma profile. |

## Install and run

```bash
git clone https://github.com/hguidon-hub/Options-Insight.git
cd Options-Insight
pip install -r requirements.txt

python main.py AAPL -k 230 -e 2027-06-18 -t C            # report + chart window
python main.py MSFT -k 450 -e 2028-01-21 -t P --rate 0.04 --save msft.png --no-plot
python main.py                                            # interactive prompts
```

## Project structure

```
optionsinsight/
  pricing.py       Black-Scholes-Merton, Greeks, implied vol, no-arbitrage bounds (pure math)
  market_data.py   Yahoo Finance access + pure helpers (vol, dividends, rates, chain selection)
  analysis.py      Assembles one OptionAnalysis; daily historical reconstruction
  report.py        Text report
  plots.py         2x2 matplotlib dashboard
main.py            CLI
tests/             17 offline unit tests (fake Yahoo ticker, no network)
```

## Validation

The test suite runs on every push (GitHub Actions) and checks:

- Hull's textbook example (S=42, K=40, r=10%, σ=20%, T=0.5: call 4.76, put 0.81)
- Put-call parity with dividends to 1e-10
- Every Greek against a finite-difference bump of the price
- Implied-vol round trip across strikes, vols and option types; `None` on arbitrage violations
- No look-ahead in the historical reconstruction (shocking future prices leaves past values unchanged)
- Full pipeline on a fake option chain generated at 30% vol: the solver recovers 30%

```bash
python -m unittest discover -s tests -t . -v
```

## Methodology notes and limitations

- **European model on American contracts.** US single-stock options are American. For calls on
  non-dividend payers this changes nothing; for puts and dividend payers the market carries an
  early-exercise premium, so the implied vol here is slightly biased upward. A binomial tree
  would fix it.
- **Flat volatility.** One sigma per contract, no smile or term structure. The point of comparing IV
  with realised vol is precisely to show where that assumption breaks.
- **Realised-vol estimator.** Close-to-close on one year of data. Yang-Zhang or a GARCH forecast
  would be more efficient and more forward-looking.
- **Historical option chart** is a model reconstruction (rolling 30-day realised vol), not historical
  traded premiums, which Yahoo does not provide.
- **Data.** Yahoo Finance is free, delayed and occasionally wrong; quotes outside market hours can
  have zero bid/ask, in which case the last trade is used and the report warns about it.

## Author

Hugo Guidon, MSc in Finance (Financial Markets), emlyon business school.
