# Temporary analysis file - safe to delete
import pandas as pd
df = pd.read_parquet("data/sp500.parquet")
print(f"Total rows: {len(df):,}")
print(f'Tickers: {df["ticker"].nunique()}')
print(f'Date range: {df["date"].min()} to {df["date"].max()}')
tickers = sorted(df["ticker"].unique())
print(f"Tickers ({len(tickers)}):")
for t in tickers:
    count = (df["ticker"] == t).sum()
    print(f"  {t}: {count:,} rows")
