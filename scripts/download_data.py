"""Download S&P 500 OHLCV data via yfinance for FASCL training."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yfinance as yf
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm


def get_sp500_tickers() -> list[str]:
    """Fetch current S&P 500 constituents from Wikipedia."""
    try:
        import requests
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        resp = requests.get(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            headers=headers, timeout=15,
        )
        resp.raise_for_status()
        tables = pd.read_html(resp.text)
        df = tables[0]
        tickers = sorted(df["Symbol"].str.replace(".", "-", regex=False).tolist())
        print(f"  Got {len(tickers)} tickers from Wikipedia")
        return tickers
    except Exception as e:
        print(f"  Wikipedia fetch failed ({e}), using cached list")
        # Fallback: curated list from prior download
        return [
            "AAPL","MSFT","GOOGL","AMZN","NVDA","META","BRK-B","JPM","V","PG",
            "UNH","HD","MA","DIS","KO","MRK","PEP","BAC","CSCO","ABT",
            "ORCL","COST","WMT","ADBE","CRM","TMO","ACN","NFLX","AVGO","CMCSA",
            "PFE","TXN","QCOM","ABBV","HON","T","AMD","INTU","VZ","AMGN",
            "C","BA","MMM","IBM","GE","CAT","JNJ","XOM","CVX","WFC",
            "MS","GS","BLK","SPGI","SCHW","BK","AXP","USB","PNC","COF",
            "F","GM","LMT","RTX","GD","NOC","DD","DOW","LIN",
            "SHW","ECL","APD","NEM","FCX","DE","PWR","EMR",
            "ETN","PH","ROK","ITW","DHR","TEL","APH","GLW","HPQ",
            "DELL","HPE","STX","WDC","MU","KLAC","LRCX","AMAT","APA","OXY",
            "EOG","SLB","HAL","BKR","COP","MPC","PSX","VLO","KMI",
            "WMB","OKE","TRGP","NEE","DUK","SO","AEP","D","EXC",
            "SRE","PEG","ED","WEC","DTE","AEE","CMS","LNT","AES",
            "CCI","AMT","PLD","EQIX","DLR","SPG","PSA","O","WELL","AVB",
            "EQR","MAA","ESS","UDR","CPT","ELS","HST","VICI","WY",
            "ADP","PAYX","CTAS","TDG","TT","ROST","LULU","TJX","LOW",
            "SBUX","MCD","CMG","DRI","YUM","NKE","DKS","BBY","DG","DLTR",
            "WBA","KR","TGT","CI","CVS","HUM",
            "ELV","CNC","ALGN","ISRG","MDT","SYK","BSX",
            "EW","GEHC","DXCM","PODD","LH","DGX","DVA","ABC","CAH",
            "MCK","HCA","UHS","EHC","THC","HSIC","BDX","TFX","COO","BAX",
        ]


def download_ticker(ticker: str, start: str, end: str) -> pd.DataFrame | None:
    """Download OHLCV for a single ticker, return DataFrame with required columns."""
    try:
        raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        if raw is None or raw.empty or len(raw) < 256:
            return None
        raw = raw.reset_index()
        cols = []
        for c in raw.columns:
            if isinstance(c, tuple):
                cols.append(str(c[0]).lower())
            else:
                cols.append(str(c).lower())
        raw.columns = cols
        raw["value"] = raw["close"] * raw["volume"]
        raw["date"] = pd.to_datetime(raw["date"])
        return raw[["date", "open", "high", "low", "close", "volume", "value"]].dropna()
    except Exception as e:
        print(f"  FAIL {ticker}: {e}")
        return None


def download_universe(
    tickers: list[str],
    start: str = "2010-01-01",
    end: str = "2024-12-31",
    max_workers: int = 8,
) -> dict[str, pd.DataFrame]:
    """Download data for all tickers in parallel."""
    data = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        fut = {ex.submit(download_ticker, t, start, end): t for t in tickers}
        for f in tqdm(as_completed(fut), total=len(fut), desc="Downloading"):
            ticker = fut[f]
            try:
                df = f.result()
                if df is not None:
                    data[ticker] = df
            except Exception:
                pass
    return data


def save_as_parquet(data: dict[str, pd.DataFrame], out_dir: str):
    """Save each ticker as a separate parquet file."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ticker, df in data.items():
        df.to_parquet(out_dir / f"{ticker}.parquet", index=False)
    print(f"Saved {len(data)} tickers to {out_dir}")


def save_single_parquet(data: dict[str, pd.DataFrame], out_path: str):
    """Save all tickers concatenated into a single parquet file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for ticker, df in data.items():
        d = df.copy()
        d["ticker"] = ticker
        rows.append(d)
    combined = pd.concat(rows, ignore_index=True)
    combined.to_parquet(out_path, index=False)
    print(f"Saved {len(data)} tickers ({len(combined):,} rows) to {out_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=str(ROOT / "data" / "sp500.parquet"))
    parser.add_argument("--start", type=str, default="2010-01-01")
    parser.add_argument("--end", type=str, default="2024-12-31")
    parser.add_argument("--max-tickers", type=int, default=0, help="0 = all S&P 500")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--format", type=str, default="single", choices=["single", "multi"])
    args = parser.parse_args()

    print("Fetching S&P 500 tickers...")
    all_tickers = get_sp500_tickers()
    if args.max_tickers > 0:
        all_tickers = all_tickers[:args.max_tickers]
    print(f"  {len(all_tickers)} tickers")

    data = download_universe(all_tickers, args.start, args.end, max_workers=args.workers)
    print(f"Downloaded {len(data)} tickers with sufficient data")

    if args.format == "single":
        save_single_parquet(data, args.output)
    else:
        out_dir = args.output.replace(".parquet", "")
        save_as_parquet(data, out_dir)
