import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# 1. CORE FUNCTIONS (The Engine)
# ==========================================

@st.cache_data(show_spinner=False)
def load_data(tickers, start_date, end_date):
    """Downloads historical stock data from Yahoo Finance."""
    data = yf.download(tickers, start=start_date, end=end_date)['Close']
    # Forward fill missing data, then drop remaining NaNs
    data = data.ffill().dropna()
    return data

def engineer_features(prices):
    """Calculates technical indicators for the ML model to learn from."""
    features = pd.DataFrame(index=prices.index)
    
    for ticker in prices.columns:
        # Calculate daily returns
        returns = prices[ticker].pct_change()
        
        # 1. Moving Averages (Trend)
        features[f'{ticker}_MA10'] = prices[ticker].rolling(10).mean() / prices[ticker] - 1
        features[f'{ticker}_MA50'] = prices[ticker].rolling(50).mean() / prices[ticker] - 1
        
        # 2. Volatility (Risk)
        features[f'{ticker}_Vol10'] = returns.rolling(10).std()
        
        # 3. Momentum
        features[f'{ticker}_Mom14'] = prices[ticker].pct_change(14)
        
        # Target: 1 if next week's return is positive, 0 otherwise
        # (Using 5 trading days to represent a week)
        future_return = prices[ticker].pct_change(5).shift(-5)
        features[f'{ticker}_Target'] = np.where(future_return > 0, 1, 0)
        
    return features.dropna()

def train_and_predict(features, tickers, split_date):
    """Trains the model on past data and predicts the future."""
    train_data = features[features.index < pd.to_datetime(split_date)]
    test_data = features[features.index >= pd.to_datetime(split_date)]
    
    predictions = pd.DataFrame(index=test_data.index)
    
    for ticker in tickers:
        # Isolate features for this specific stock
        cols = [c for c in features.columns if c.startswith(ticker) and 'Target' not in c]
        
        X_train = train_data[cols]
        y_train = train_data[f'{ticker}_Target']
        X_test = test_data[cols]
        
        # Train Random Forest
        model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        model.fit(X_train, y_train)
        
        # Predict probability of going UP
        predictions[ticker] = model.predict_proba(X_test)[:, 1]
        
    return predictions

def run_backtest(predictions, original_prices, top_n=2, trading_cost=0.002):
    """Simulates trading based on model predictions."""
    # Align prices with our prediction dates
    test_prices = original_prices.loc[predictions.index]
    weekly_returns = test_prices.pct_change(5).shift(-5) # Next week's return
    
    strategy_returns = []
    
    # Step through week by week (every 5 trading days)
    for i in range(0, len(predictions) - 5, 5):
        current_date = predictions.index[i]
        
        # Rank stocks by probability of going up
        todays_preds = predictions.loc[current_date]
        selected_stocks = todays_preds.nlargest(top_n).index
        
        # Calculate return for this week (equal weight)
        week_ret = weekly_returns.loc[current_date, selected_stocks].mean()
        
        # Deduct transaction costs (entry + exit = ~0.2%)
        week_ret -= trading_cost
        
        strategy_returns.append(week_ret)
        
    # Convert list of returns to a Pandas Series
    strat_series = pd.Series(strategy_returns).fillna(0)
    cumulative_return = (1 + strat_series).cumprod()
    
    return strat_series, cumulative_return

# ==========================================
# 2. WEB FRONTEND (The Streamlit UI)
# ==========================================

st.set_page_config(page_title="AI Quant Trader", layout="wide")

st.title("🤖 AI Quantitative Trading Dashboard")
st.markdown("""
This dashboard uses a **Random Forest Machine Learning Algorithm** to predict weekly stock movements. 
It analyzes momentum, volatility, and trend indicators to build an optimized, equal-weight portfolio of the top-performing assets.
""")

st.sidebar.header("⚙️ Strategy Parameters")

# User Inputs
universe_choice = st.sidebar.selectbox(
    "Select Asset Universe",
    ["Tech Giants (AAPL, MSFT, GOOGL, META)", "Finance (JPM, V, BAC, GS)", "Custom Mix (TSLA, AMZN, JNJ, BRK-B)"]
)

if "Tech Giants" in universe_choice:
    tickers = ["AAPL", "MSFT", "GOOGL", "META"]
elif "Finance" in universe_choice:
    tickers = ["JPM", "V", "BAC", "GS"]
else:
    tickers = ["TSLA", "AMZN", "JNJ", "BRK-B"]

start_date = st.sidebar.date_input("Historical Data Start", pd.to_datetime("2018-01-01"))
split_date = st.sidebar.date_input("Train/Test Split Date", pd.to_datetime("2023-01-01"))
top_n = st.sidebar.slider("Number of Stocks to Hold", min_value=1, max_value=len(tickers), value=2)

if st.sidebar.button("🚀 Run AI Backtest"):
    with st.spinner("Downloading data and training ML models..."):
        
        # 1. Fetch Data
        raw_data = load_data(tickers, start_date, pd.Timestamp.today())
        
        # 2. Engineer Features
        st.toast("Calculating technical indicators...")
        features = engineer_features(raw_data)
        
        # 3. Train ML Model
        st.toast("Training Random Forest Classifier...")
        predictions = train_and_predict(features, tickers, split_date)
        
        # 4. Run Backtest
        st.toast("Simulating portfolio performance...")
        strat_returns, cum_returns = run_backtest(predictions, raw_data, top_n)
        
        # Calculate Benchmark (Buy and Hold all stocks in universe)
        benchmark_returns = raw_data.loc[predictions.index].pct_change(5).shift(-5).mean(axis=1)
        bench_cum_returns = (1 + benchmark_returns.iloc[::5].dropna()).cumprod()
        bench_cum_returns = bench_cum_returns.reset_index(drop=True)

        # --- DISPLAY RESULTS ---
        st.success("Backtest Complete!")
        
        # Metrics
        col1, col2, col3 = st.columns(3)
        
        total_ret = (cum_returns.iloc[-1] - 1) * 100
        bench_ret = (bench_cum_returns.iloc[-1] - 1) * 100
        
        # Annualized Sharpe Ratio (approx 52 weeks in a year)
        sharpe = (strat_returns.mean() / strat_returns.std()) * np.sqrt(52)
        
        # Max Drawdown
        rolling_max = cum_returns.cummax()
        drawdown = (cum_returns - rolling_max) / rolling_max
        max_dd = drawdown.min() * 100
        
        col1.metric("Strategy Total Return", f"{total_ret:.2f}%", f"{total_ret - bench_ret:.2f}% vs Benchmark")
        col2.metric("Sharpe Ratio", f"{sharpe:.2f}")
        col3.metric("Max Drawdown", f"{max_dd:.2f}%")
        
        # Charts
        st.subheader("📈 Cumulative Equity Curve")
        
        # Combine into one dataframe for Streamlit charting
        chart_data = pd.DataFrame({
            "AI Strategy": cum_returns.values,
            "Equal Weight Benchmark": bench_cum_returns.values[:len(cum_returns)]
        })
        st.line_chart(chart_data)
        
        st.info("💡 **Note on transaction costs:** The strategy automatically deducts 0.2% per week to account for slippage and trading fees.")