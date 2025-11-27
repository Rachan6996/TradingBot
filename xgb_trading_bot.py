# 1) import libs
import yfinance as yf
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split

# 2) ask user for ticker
ticker = input("Enter ticker (e.g., SPY, AAPL, BTC-USD): ").strip().upper()

# 3) fetch data
df = yf.download(ticker, start="2018-01-01", end="2025-11-01", progress=False)

# 4) create indicators
df["return"] = df["Close"].pct_change().fillna(0)
df["sma10"] = df["Close"].rolling(10).mean()
df["sma50"] = df["Close"].rolling(50).mean()
df["vol"] = df["return"].rolling(10).std().fillna(0)

# 5) drop NaN
df = df.dropna()

# 6) prepare X and y
X = df[["return", "sma10", "sma50", "vol"]]
y = (df["Close"].shift(-1) > df["Close"]).astype(int)[:-1]
X = X[:-1]

# 7) split data
X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)

# 8) train model
model = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8)
model.fit(X_train, y_train)

# 9) generate signals
df.loc[X_test.index, "signal"] = model.predict(X_test)

# 10) returns & equity curve
df["ret"] = df["Close"].pct_change().fillna(0)
df["strat_ret"] = df["signal"].shift(1).fillna(0) * df["ret"]
df["equity"] = (1 + df["strat_ret"]).cumprod()

# 11) metrics
total_return = df["equity"].iloc[-1] - 1
max_dd = (df["equity"].cummax() - df["equity"]).max()

# 12) output
print(f"\nTicker Used: {ticker}")
print("XGB Accuracy:", model.score(X_test, y_test))
print("Total Return:", round(total_return * 100, 2), "%")
print("Max Drawdown:", round(max_dd * 100, 2), "%")
print(df.tail())
