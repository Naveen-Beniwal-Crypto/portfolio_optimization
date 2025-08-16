import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import streamlit as st

st.set_page_config(page_title="Portfolio Optimization", layout="wide")

st.title("📈 Portfolio Optimization & Stress Testing")
st.write("Enter stock tickers and parameters to find the optimal allocation that maximizes the Sharpe ratio, then see how it performs under stress.")

# ---------------------------
# USER INPUTS
# ---------------------------
ticker_input = st.text_input(
    "Enter stock tickers separated by commas (e.g., AAPL,MSFT,GOOGL or RELIANCE.NS,TCS.NS):",
    "AAPL,MSFT,GOOGL,AMZN"
)
TICKERS = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]

START_DATE = st.date_input("Start Date", pd.to_datetime("2018-01-01"))
END_DATE = st.date_input("End Date", pd.to_datetime("2025-01-01"))
RISK_FREE_RATE = st.number_input("Risk-Free Rate (Annual %)", value=1.0, step=0.1) / 100

# ---------------------------
# RUN OPTIMIZATION
# ---------------------------
if st.button("Run Optimization"):
    try:
        st.info(f"Fetching data for: {TICKERS}")
        data = yf.download(TICKERS, start=START_DATE, end=END_DATE, progress=False)

        # Handle MultiIndex columns or single index
        if isinstance(data.columns, pd.MultiIndex):
            if "Adj Close" in data.columns.levels[0]:
                prices = data["Adj Close"].dropna()
            else:
                prices = data["Close"].dropna()
        else:
            if "Adj Close" in data.columns:
                prices = data["Adj Close"].dropna()
            else:
                prices = data["Close"].dropna()

        if prices.empty:
            st.error("No data fetched. Check ticker symbols and try again.")
        else:
            returns = prices.pct_change().dropna()
            mean_returns = returns.mean() * 252
            cov_matrix = returns.cov() * 252

            # Portfolio performance and objective
            def portfolio_performance(weights):
                port_return = np.dot(weights, mean_returns)
                port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
                sharpe_ratio = (port_return - RISK_FREE_RATE) / port_vol
                return port_return, port_vol, sharpe_ratio

            def neg_sharpe_ratio(weights):
                return -portfolio_performance(weights)[2]

            # Constraints and bounds
            constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
            bounds = tuple((0, 1) for _ in range(len(TICKERS)))
            init_guess = [1.0 / len(TICKERS)] * len(TICKERS)

            opt_result = minimize(neg_sharpe_ratio, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)
            opt_weights = opt_result.x
            opt_return, opt_vol, opt_sharpe = portfolio_performance(opt_weights)

            # ---------------- Display Results ----------------
            st.subheader("Optimal Portfolio Allocation")
            alloc_df = pd.DataFrame({
                "Ticker": TICKERS,
                "Weight": [f"{w:.2%}" for w in opt_weights]
            })
            st.dataframe(alloc_df)

            st.write(f"**Expected Annual Return:** {opt_return:.2%}")
            st.write(f"**Annual Volatility:** {opt_vol:.2%}")
            st.write(f"**Sharpe Ratio:** {opt_sharpe:.2f}")

            # ---------------- Stress Test ----------------
            shocked_returns = returns.copy()
            mask = (shocked_returns.index >= "2020-03-01") & (shocked_returns.index <= "2020-03-31")
            shocked_returns.loc[mask] -= 0.20  # simulate 20% crash

            opt_portfolio_returns = returns @ opt_weights
            opt_portfolio_shocked = shocked_returns @ opt_weights

            cum_orig = (1 + opt_portfolio_returns).cumprod()
            cum_shock = (1 + opt_portfolio_shocked).cumprod()

            fig, ax = plt.subplots()
            ax.plot(cum_orig, label='Optimized Portfolio')
            ax.plot(cum_shock, label='Stress Test (Mar 2020 Crash)', linestyle='--')
            ax.set_title("Portfolio Performance & Stress Test")
            ax.set_xlabel("Date")
            ax.set_ylabel("Cumulative Growth")
            ax.legend()
            ax.grid(True)
            st.pyplot(fig)

    except Exception as e:
        st.error(f"Error: {e}")
