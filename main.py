"""OptionInsight command-line entry point.

Examples
--------
    python main.py AAPL --strike 230 --expiry 2027-06-18 --type C
    python main.py MSFT -k 450 -e 2027-01-15 -t P --rate 0.04 --save msft_put.png --no-plot
    python main.py            # interactive prompts
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime

from optionsinsight import __version__
from optionsinsight.analysis import analyze, build_option_history
from optionsinsight.market_data import load_ticker
from optionsinsight.report import format_report


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Black-Scholes-Merton analysis of a listed equity option.")
    p.add_argument("ticker", nargs="?", help="Underlying ticker, e.g. AAPL")
    p.add_argument("-k", "--strike", type=float, help="Strike price")
    p.add_argument("-e", "--expiry", help="Expiry date YYYY-MM-DD (snapped to nearest listed expiry)")
    p.add_argument("-t", "--type", dest="option_type", help="C (call) or P (put)")
    p.add_argument("-r", "--rate", type=float, help="Risk-free rate as decimal (default: 13w T-bill from Yahoo)")
    p.add_argument("--save", help="Save the chart dashboard to this PNG path")
    p.add_argument("--no-plot", action="store_true", help="Do not open the chart window")
    p.add_argument("--version", action="version", version=f"OptionInsight {__version__}")
    return p.parse_args(argv)


def prompt_missing(args: argparse.Namespace) -> argparse.Namespace:
    if not args.ticker:
        args.ticker = input("Ticker: ").strip()
    if args.strike is None:
        args.strike = float(input("Strike: "))
    if not args.expiry:
        args.expiry = input("Expiry (YYYY-MM-DD): ").strip()
    if not args.option_type:
        args.option_type = input("C = Call, P = Put: ").strip()
    return args


def main(argv=None) -> int:
    args = prompt_missing(parse_args(argv))
    expiry = datetime.strptime(args.expiry, "%Y-%m-%d").date()
    symbol = args.ticker.strip().upper()

    print(f"\nFetching market data for {symbol}...")
    analysis = analyze(
        ticker=load_ticker(symbol),
        symbol=symbol,
        strike=args.strike,
        expiry=expiry,
        option_type=args.option_type,
        rate=args.rate,
    )
    print(format_report(analysis))

    if args.save or not args.no_plot:
        from optionsinsight.plots import plot_dashboard

        history = build_option_history(
            analysis.close,
            analysis.strike,
            analysis.expiry,
            analysis.rate,
            analysis.dividend_yield,
            analysis.option_type,
        )
        plot_dashboard(analysis, history, save_path=args.save, show=not args.no_plot)
        if args.save:
            print(f"Chart saved to {args.save}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
        sys.exit(130)
    except (ValueError, RuntimeError) as err:
        print(f"\nError: {err}", file=sys.stderr)
        sys.exit(1)
