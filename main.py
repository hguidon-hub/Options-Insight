PROGRAM_NAME = "OptionInsight"
VERSION = "1.0"

print(
    f"{PROGRAM_NAME} v{VERSION}"
)
# Import libraries
import math
from datetime import date, datetime
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import yfinance as yf

# Settings
TRADING_DAYS = 252
DAYS_IN_YEAR = 365.25
RISK_FREE_RATE = 0.02


# Normal distribution
# Standard Normal Probability Density Function (PDF).
# Measures the relative likelihood of observing a value x in a standard normal distribution.
# Used in Black-Scholes to compute Gamma, Vega and part of the Theta calculation.
def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


# Standard Normal Cumulative Distribution Function (CDF).
# Returns the probability that a normally distributed random variable is less than or equal to x.
# In Black-Scholes, it is used to estimate the probability of finishing in-the-money and to calculate option prices and Delta.
def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2))


# BLACK-SCHOLES
def black_scholes(
    stock_price: float,
    strike_price: float,
    time_to_expiration: float,
    dividend_yield: float,
    volatility: float,
    option_type: str,
):
# Calculate the theoretical value of a European option using the Black-Scholes-Merton model.
# Returns the option price, Greeks, d1, d2 and the probability of expiring in-the-money.

    # Basic input validation to avoid invalid calculations.
    if volatility <= 0:
        raise ValueError("Volatility must be positive.")

    if time_to_expiration <= 0:
        raise ValueError("Time to expiration must be positive.")

    # Conventional notation used in option pricing literature.
    S = stock_price
    K = strike_price
    T = time_to_expiration
    q = dividend_yield
    sigma = volatility
    r = RISK_FREE_RATE
    sqrt_T = math.sqrt(T)

    # d1 measures the option's distance from the strike, adjusted for time, volatility, interest rates and dividends.
    d1 = (
        math.log(S / K)
        + (r - q + 0.5 * sigma ** 2) * T
    ) / (sigma * sqrt_T)

    # d2 is derived from d1 and is commonly interpreted as the risk-neutral probability component of expiring ITM.
    d2 = d1 - sigma * sqrt_T

    # Discount factors used to convert future cash flows into present values.
    stock_discount = math.exp(-q * T)
    strike_discount = math.exp(-r * T)

    # CALL OPTION
    if option_type == "C":

        # Black-Scholes call option valuation formula.
        price = (
            S * stock_discount * norm_cdf(d1)
            - K * strike_discount * norm_cdf(d2)
        )

        # Delta measures sensitivity to stock price changes.
        delta = stock_discount * norm_cdf(d1)

        # Theta measures the daily loss in value due to time decay.
        theta = (
            -(S * stock_discount * norm_pdf(d1) * sigma)
            / (2 * sqrt_T)
            - r * K * strike_discount * norm_cdf(d2)
            + q * S * stock_discount * norm_cdf(d1)
        )

        # Rho measures sensitivity to interest rate changes.
        rho = (
            K * T * strike_discount * norm_cdf(d2)
        ) / 100

        # Approximate probability that the option expires ITM.
        probability_itm = norm_cdf(d2)

    # PUT OPTION
    else:

        # Black-Scholes put option valuation formula.
        price = (
            K * strike_discount * norm_cdf(-d2)
            - S * stock_discount * norm_cdf(-d1)
        )

        # Put delta is negative because puts gain value when the underlying price falls.
        delta = stock_discount * (norm_cdf(d1) - 1)

        # Theta measures the daily loss in value due to time decay.
        theta = (
            -(S * stock_discount * norm_pdf(d1) * sigma)
            / (2 * sqrt_T)
            + r * K * strike_discount * norm_cdf(-d2)
            - q * S * stock_discount * norm_cdf(-d1)
        )

        # Approximate probability that the option expires ITM.
        rho = (
            -K * T * strike_discount * norm_cdf(-d2)
        ) / 100

        probability_itm = norm_cdf(-d2)

    # Gamma measures the rate of change of Delta.
    gamma = (
        stock_discount
        * norm_pdf(d1)
        / (S * sigma * sqrt_T)
    )

    # Vega measures sensitivity to volatility changes.
    vega = (
        S
        * stock_discount
        * norm_pdf(d1)
        * sqrt_T
        / 100
    )

    # Convert annual theta into daily theta.
    theta_per_day = theta / DAYS_IN_YEAR

    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta_per_day,
        "rho": rho,
        "d1": d1,
        "d2": d2,
        "probability_itm": probability_itm,
    }

# HISTORICAL VOLATILITY

def get_historical_volatility(ticker):
#Estimate annualized historical volatility using one year of daily adjusted closing prices.
#Volatility is calculated from daily log return sand scaled to an annual basis.

    # Download one year of daily price history.
    # Auto-adjust ensures dividends and stock splits are reflected in the price series.
    data = ticker.history(
        period="1y",
        interval="1d",
        auto_adjust=True
    )

    if data.empty:
        raise RuntimeError("No historical data.")

    # Calculate daily log returns.
    # Log returns are preferred in quantitative finance because they are additive over time and work well with many pricing models.
    returns = np.log(
        data["Close"] / data["Close"].shift(1)
    ).dropna()

    # Convert daily volatility into annualized volatility using the square-root-of-time rule.
    return float(
        returns.std() * math.sqrt(TRADING_DAYS)
    )


# CURRENT PRICE

def get_current_price(ticker):
# Retrieve the latest available stock price.
# The function first tries to use Yahoo Finance's fast_info endpoint, then falls back to the most recent 1-minute closing price if needed.

    try:

        # Fastest way to retrieve the latest market price.
        # This is preferred because it avoids downloading a larger historical dataset.
        price = float(
            ticker.fast_info["last_price"]
        )

        if price > 0:
            return price

    except Exception:
        # If fast_info is unavailable or returns invalid data, fall back to historical intraday prices.
        pass

    # Download the latest intraday price data.
    # The most recent closing price is used as an alternative estimate of the current stock price.
    data = ticker.history(
        period="1d",
        interval="1m"
    )

    if data.empty:
        raise RuntimeError("No current price.")

    # Return the latest valid recorded price.
    return float(
        data["Close"].dropna().iloc[-1]
    )

# DIVIDEND

def get_dividend_yield(ticker):
#Retrieve the stock's annual dividend yield from Yahoo Finance.
# Dividend yield is used in the Black-Scholes-Merton model to adjust the expected growth of dividend-paying stocks.

    try:

        # Retrieve the annual dividend yield reported by Yahoo Finance.
        value = ticker.info.get(
            "dividendYield"
        )

        if value is not None:

            value = float(value)

            if value > 1:
                value /= 100

            return value

    except Exception:
        # If dividend information is unavailable, assume the stock does not pay dividends.
        pass

    return 0.0

#Market option price

def get_market_option_price(
        ticker,
        expiration,
        strike_price,
        option_type
):
    # Retrieve option market data from Yahoo Finance.
    # The function searches the option chain for the contract closest to the requested strike price and estimates the market premium using the bid-ask midpoint when available.
    #Convert the expiration date to the format required by Yahoo Finance's option chain API.
    expiration_str = expiration.strftime(
        "%Y-%m-%d"
    )

    # Download the entire option chain for the selected expiration date.
    chain = ticker.option_chain(
        expiration_str
    )

    # Select either the call chain or put chain depending on the user's choice.
    if option_type == "C":
        options = chain.calls
    else:
        options = chain.puts

    # Find the listed strike closest to the strike price entered by the user.
    # Useful when the exact strike is not available.
    closest_idx = (
        options["strike"]
        .sub(strike_price)
        .abs()
        .idxmin()
    )

    row = options.loc[closest_idx]

    # Retrieve the main market data fields for the selected option contract.
    bid = row.get("bid", np.nan)
    ask = row.get("ask", np.nan)
    last = row.get("lastPrice", np.nan)

    # Prefer the bid-ask midpoint because it usually provides a better estimate of fair trading value than the last trade.
    if (
            pd.notna(bid)
            and pd.notna(ask)
            and bid > 0
            and ask > 0
    ):
        market_price = (bid + ask) / 2

    # If bid/ask data is unavailable, fall back to the last traded price.
    elif pd.notna(last):

        market_price = float(last)

    # Return None if no reliable market premium can be obtained.
    else:

        market_price = None

    # Return both pricing and liquidity metrics.
    # These values are later used to compare the theoretical Black-Scholes valuation with actual option market conditions.
    return {

        # Estimated market premium using either the bid-ask midpoint or the last trade.
        "market_price": market_price,

        # Actual strike retrieved from the option chain.
        # This may differ slightly from the strike requested by the user.
        "chain_strike": float(
            row["strike"]
        ),

        # Best current buying price in the market.
        "bid": float(bid)
        if pd.notna(bid)
        else None,

        # Best current selling price in the market.
        "ask": float(ask)
        if pd.notna(ask)
        else None,

        # Number of contracts traded during the session.
        # A useful indicator of trading activity.
        "volume": (
            0
            if pd.isna(row.get("volume"))
            else int(row.get("volume"))
        ),

        # Total number of outstanding contracts.
        # Often used to assess market participation and overall option liquidity.
        "open_interest": (
            0
            if pd.isna(row.get("openInterest"))
            else int(row.get("openInterest"))
        ),
    }

    # DISPLAY RESULTS

def display_result(
    symbol,
    stock_price,
    strike_price,
    expiration,
    option_type,
    volatility,
    dividend_yield,
    result,
    market_data
):

    # Convert the option code into a readable name.
    option_name = (
        "CALL"
        if option_type == "C"
        else "PUT"
    )

    # Calculate the remaining life of the option.
    days_to_expiry = (
        expiration - date.today()
    ).days

    # Market data retrieved from the option chain.
    market_price = market_data["market_price"]

    difference = None
    difference_pct = None

    # Compare market premium with the theoretical Black-Scholes value.
    if market_price is not None:

        # Absolute difference in dollars.
        difference = (
            market_price
            - result["price"]
        )

        # Relative difference as a percentage of the theoretical value.
        difference_pct = (
            difference
            / result["price"]
            * 100
        )
    # Compare the market option premium with the theoretical Black-Scholes valuation.
    if market_price is not None:
        # Absolute pricing difference in dollars.
        # Positive values indicate the option is trading above the model value.
        difference = (
                market_price
                - result["price"]
        )

        # Relative pricing difference expressed as a percentage of theoretical value.
        difference_pct = (
                difference
                / result["price"]
                * 100
        )

    # Calculate the option's intrinsic value, i.e. the value obtained from immediate exercise.
    if option_type == "C":

        intrinsic = max(
            stock_price - strike_price,
            0
        )

    else:

        intrinsic = max(
            strike_price - stock_price,
            0
        )

    # Display a summary of the option contract and the main market inputs used for pricing.
    print()
    print("=" * 30)
    print("BLACK-SCHOLES OPTION PRICER")
    print("=" * 30)

    print(f"Ticker: {symbol}")
    print(f"Option: {option_name}")
    print(f"Stock Price: ${stock_price:,.2f}")
    print(f"Strike Price: ${strike_price:,.2f}")
    print(f"Expiration: {expiration}")
    print(f"Days To Expiry: {days_to_expiry}")

    print("-" * 30)

    # Display the key assumptions used by the model.
    print(
        f"Historical Volatility: {volatility * 100:.2f}%"
    )

    print(
        f"Dividend Yield: {dividend_yield:.2f}%"
    )

    print(
        f"Risk Free Rate: {RISK_FREE_RATE * 100:.2f}%"
    )

    print("-" * 30)

    # Display the theoretical option value produced by the Black-Scholes model.
    print(
        f"Black-Scholes Value: "
        f"${result['price']:.4f}"
    )

    # Compare the model value to the actual option premium observed in the market.
    if market_price is not None:

        print(
            f"Market Option Price: "
            f"${market_price:.4f}"
        )

        print(
            f"Difference: "
            f"${difference:.4f}"
        )

        print(
            f"Difference (%): "
            f"{difference_pct:.2f}%"
        )

    else:

        print(
            "Market Option Price: N/A"
        )

    # Time value is the portion of the option premium that comes from uncertainty and remaining time until expiration.
    time_value = (
            result["price"]
            - intrinsic
    )

    print()

    # Decompose the option premium into intrinsic value and time value components.
    print(
        f"Intrinsic Value: "
        f"${intrinsic:.4f}"
    )

    print(
        f"Time Value: "
        f"${time_value:.4f}"
    )

    # Estimate the probability that the option expires in-the-money under the assumptions of the Black-Scholes model.
    print(
        f"Probability ITM: "
        f"{result['probability_itm'] * 100:.2f}%"
    )

    print()

    # Display the option-chain contract used for the market comparison and its liquidity data.
    print(
        f"Chain Strike: "
        f"{market_data['chain_strike']:.2f}"
    )

    print(
        f"Bid: "
        f"{market_data['bid']}"
    )

    print(
        f"Ask: "
        f"{market_data['ask']}"
    )

    print(
        f"Volume: "
        f"{market_data['volume']}"
    )

    print(
        f"Open Interest: "
        f"{market_data['open_interest']}"
    )

    print("-" * 30)

    # Greeks measure the sensitivity of the option value to changes in the underlying variables.
    print(f"Delta : {result['delta']:.6f}")
    print(f"Gamma : {result['gamma']:.6f}")
    print(f"Vega  : {result['vega']:.6f}")
    print(f"Theta : {result['theta']:.6f}")
    print(f"Rho   : {result['rho']:.6f}")

    print("-" * 30)

    # d1 and d2 are intermediate Black-Scholes variables used to calculate prices, Greeks and risk-neutral probabilities.
    print(f"d1 : {result['d1']:.6f}")
    print(f"d2 : {result['d2']:.6f}")

    print("=" * 30)


def build_option_history(
    history,
    strike_price,
    expiration,
    option_type,
    dividend_yield
):
    # Rebuild a historical series of theoretical option values using Black-Scholes.
    # Each historical option value is calculated using the stock price, time to expiration and rolling volatility available at that date.

    # Create a copy to avoid modifying
    # the original dataset.
    history = history.copy()

    # Calculate daily logarithmic returns.
    # Log returns are commonly used in quantitative finance and volatility estimation.
    history["log_return"] = np.log(
        history["Close"] /
        history["Close"].shift(1)
    )

    # Calculate a rolling 30-day annualized volatility estimate.
    # This allows volatility to evolve through time instead of remaining constant.
    history["rolling_vol"] = (
        history["log_return"]
        .rolling(30)
        .std()
        * np.sqrt(TRADING_DAYS)
    )

    # Store historical values for plotting.
    dates = []
    stock_prices = []
    option_values = []
    volatilities = []

    # Iterate through each historical trading day.
    # For every date, the option will be repriced using the market conditions available at that time.
    for idx, row in history.iterrows():

        current_date = idx.date()

        rolling_vol = row["rolling_vol"]

        # Skip observations where the rolling volatility estimate is not yet available.
        if pd.isna(rolling_vol):
            continue

        # Ignore dates occurring after the option expiration date.
        if current_date >= expiration:
            continue

        # Calculate the remaining life of the option from the historical date being evaluated.
        days_remaining = (
                expiration - current_date
        ).days

        # Black-Scholes requires a strictly positive time to maturity.
        if days_remaining <= 0:
            continue

        # Convert remaining time from days to years, the standard convention used by the model.
        T = days_remaining / DAYS_IN_YEAR

        try:

            # Compute the theoretical option value
            # using the historical stock price, rolling volatility and remaining maturity.
            result = black_scholes(
                stock_price=float(row["Close"]),
                strike_price=strike_price,
                time_to_expiration=T,
                dividend_yield=dividend_yield,
                volatility=float(rolling_vol),
                option_type=option_type
            )

            # Store values for subsequent charting and historical analysis.
            dates.append(current_date)

            stock_prices.append(
                float(row["Close"])
            )

            option_values.append(
                result["price"]
            )

            volatilities.append(
                float(rolling_vol)
            )

        except Exception:

            # Skip observations that cannot be priced successfully.
            pass

    # Return the complete historical series used to generate charts and visual analysis.
    return (
        dates,
        stock_prices,
        option_values,
        volatilities
    )

# CHART 1
# Visualize how the option's theoretical value changes over time as stock prices, volatility and time-to-expiration evolve.

def plot_option_history(
    dates,
    option_values,
    symbol
):

    plt.figure(figsize=(12, 6))

    plt.plot(
        dates,
        option_values,
        color="green",
        linewidth=2
    )

    plt.title(
        f"{symbol} Historical Theoretical Option Value"
    )

    plt.xlabel("Date")
    plt.ylabel("Option Value ($)")
    plt.grid(True)

    plt.tight_layout()
    plt.show()


# CHART 2
# Create a chart with two y-axes because stock prices and option values can have very different scales.

def plot_stock_vs_option(
    dates,
    stock_prices,
    option_values,
    symbol
):

    fig, ax1 = plt.subplots(
        figsize=(12, 6)
    )

    ax1.plot(
        dates,
        stock_prices,
        color="blue",
        linewidth=2
    )

    ax1.set_ylabel(
        "Stock Price ($)",
        color="blue"
    )

    ax2 = ax1.twinx()

    ax2.plot(
        dates,
        option_values,
        color="red",
        linewidth=2
    )

    ax2.set_ylabel(
        "Option Value ($)",
        color="red"
    )

    plt.title(
        f"{symbol} Stock Price vs Option Value"
    )

    plt.grid(True)

    plt.tight_layout()
    plt.show()


# CHART 3
# Calculate the option payoff at expiration.
# Premium paid is subtracted to obtain the actual profit or loss.

def plot_payoff_diagram(
    stock_price,
    strike_price,
    premium,
    option_type,
    symbol
):

    prices = np.linspace(
        stock_price * 0.5,
        stock_price * 1.5,
        300
    )

    if option_type == "C":

        pnl = (
            np.maximum(
                prices - strike_price,
                0
            )
            - premium
        )

    else:

        pnl = (
            np.maximum(
                strike_price - prices,
                0
            )
            - premium
        )

    plt.figure(figsize=(12, 6))

    plt.plot(
        prices,
        pnl,
        color="purple",
        linewidth=2
    )

    plt.axhline(
        0,
        linestyle="--",
        color="black"
    )

    plt.axvline(
        strike_price,
        linestyle=":",
        color="red"
    )

    plt.title(
        f"{symbol} Option Expiration P&L"
    )

    plt.xlabel(
        "Stock Price At Expiration ($)"
    )

    plt.ylabel(
        "Profit / Loss ($)"
    )

    plt.grid(True)

    plt.tight_layout()
    plt.show()

#CHART 4
# Volatility is one of the most important drivers of option prices.
# Higher volatility generally increases option value because it expands the range of possible future outcomes.

def plot_volatility_history(
    dates,
    volatilities,
    symbol
):

    plt.figure(figsize=(12,6))

    plt.plot(
        dates,
        np.array(volatilities) * 100,
        color="orange",
        linewidth=2
    )

    plt.title(
        f"{symbol} Rolling 30-Day Volatility"
    )

    plt.xlabel("Date")
    plt.ylabel("Volatility (%)")

    plt.grid(True)

    plt.tight_layout()

    plt.show()

# MAIN
# Collect user inputs, retrieve market data, calculate theoretical option value and generate charts for analysis.

def main():

    print()
    print("=== BLACK-SCHOLES OPTION PRICER ===")
    print()

    # Collect option contract information
    # from the user.
    symbol = input(
        "Ticker: "
    ).strip().upper()

    strike_price = float(
        input("Strike Price: ")
    )

    expiration = datetime.strptime(
        input(
            "Expiration (YYYY-MM-DD): "
        ),
        "%Y-%m-%d"
    ).date()

    option_type = (
        input(
            "C = Call, P = Put: "
        )
        .strip()
        .upper()
    )

    # Create the Yahoo Finance object used to retrieve stock and option data.
    ticker = yf.Ticker(symbol)

    print("\nCalculating...")

    # Estimate annualized historical volatility from one year of stock returns.
    volatility = get_historical_volatility(
        ticker
    )

    # Retrieve the latest market price of the underlying stock.
    stock_price = get_current_price(
        ticker
    )

    # Retrieve the annual dividend yield, if the company pays dividends.
    dividend_yield = get_dividend_yield(
        ticker
    )

    # Convert remaining time to expiration from days into years for Black-Scholes.
    T = (
        expiration - date.today()
    ).days / DAYS_IN_YEAR

    # Calculate the option's theoretical value and Greeks.
    result = black_scholes(
        stock_price,
        strike_price,
        T,
        dividend_yield,
        volatility,
        option_type
    )

    # Retrieve real market option data for comparison with the model value.
    market_data = get_market_option_price(
        ticker=ticker,
        expiration=expiration,
        strike_price=strike_price,
        option_type=option_type
    )

    # Display the complete option analysis.
    display_result(
        symbol,
        stock_price,
        strike_price,
        expiration,
        option_type,
        volatility,
        dividend_yield,
        result,
        market_data
    )

    print("\nGenerating charts...")

    # Download recent price history for historical option-value reconstruction.
    history = ticker.history(
        period="3mo",
        interval="1d",
        auto_adjust=True
    )

    # Recalculate historical option values using rolling volatility estimates.
    (
        dates,
        stock_prices,
        option_values,
        volatilities
    ) = build_option_history(
        history,
        strike_price,
        expiration,
        option_type,
        dividend_yield
    )

    # Chart 1: Historical theoretical option value.
    plot_option_history(
        dates,
        option_values,
        symbol
    )

    # Chart 2: Stock price versus option value.
    plot_stock_vs_option(
        dates,
        stock_prices,
        option_values,
        symbol
    )

    # Chart 3: Expiration profit and loss profile.
    plot_payoff_diagram(
        stock_price=stock_price,
        strike_price=strike_price,
        premium=result["price"],
        option_type=option_type,
        symbol=symbol
    )

    # Chart 4: Historical rolling volatility.
    plot_volatility_history(
        dates,
        volatilities,
        symbol
    )


# Program entry point.
# Execute the application and handle common runtime interruptions gracefully.
if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print("\nProgram stopped.")

    except Exception as error:

        print(f"\nError: {error}")