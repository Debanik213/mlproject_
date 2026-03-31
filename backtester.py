import yfinance as yf
import pandas as pd
import numpy as np

# --- STEP 1: Get Data ---
def fetch_data(ticker="AAPL", start_date="2019-01-01", end_date="2024-01-01"):
    print(f"📥 Downloading data for {ticker}...")
    # Download daily data
    df = yf.download(ticker, start=start_date, end=end_date)
    
    # Keep only the 'Close' column for simplicity, ensure it's a standard DataFrame
    if isinstance(df.columns, pd.MultiIndex):
        df = df['Close'].to_frame()
        df.columns = ['Close']
    else:
        df = df[['Close']]
        
    return df

# --- STEP 2 & 3: Feature Engineering & Target Variable ---
def engineer_features(df):
    print("🧠 Engineering features and target variable...")
    
    # 1. Daily Return
    df['Return'] = df['Close'].pct_change()
    
    # 2. Moving Averages
    df['MA10'] = df['Close'].rolling(window=10).mean()
    df['MA50'] = df['Close'].rolling(window=50).mean()
    df['MA_diff'] = df['MA10'] - df['MA50']
    
    # 3. Volatility (10-day rolling standard deviation of returns)
    df['Volatility'] = df['Return'].rolling(window=10).std()
    
    # 4. Lagged Returns
    df['Return_1'] = df['Return'].shift(1)
    df['Return_2'] = df['Return'].shift(2)
    df['Return_3'] = df['Return'].shift(3)
    
    # --- STEP 3: TARGET VARIABLE ---
    # Target is the next day's return
    df['Target'] = df['Return'].shift(-1)
    
    # Drop all NaN values created by rolling windows and shifts
    df.dropna(inplace=True)
    
    return df

# ==========================================
# 🧪 TEST PHASE 1
# ==========================================
if __name__ == "__main__":
    # Let's test if the first 3 steps work
    raw_data = fetch_data("AAPL", "2019-01-01", "2024-01-01")
    processed_data = engineer_features(raw_data)
    
    print("\n✅ Data processing successful! Here is a preview:")
    print(processed_data.head())
    print(f"\nTotal rows ready for ML: {len(processed_data)}")
