"""Reproducible downloader for public real-world datasets (OPSD European Electricity & 11 US Sector ETFs)."""
import os, json, urllib.request
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
OPSD_URL = "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv"
ETF_TICKERS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLU", "XLB", "TLT", "GLD"]


def download_etfs(out_csv: str) -> None:
    frames = []
    for sym in ETF_TICKERS:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1=1451606400&period2=1767225600&interval=1d"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        res = payload["chart"]["result"][0]
        ts = pd.to_datetime(res["timestamp"], unit="s").normalize()
        adj = res["indicators"]["adjclose"][0]["adjclose"]
        s = pd.Series(adj, index=ts, name=sym)
        s = s[~s.index.duplicated(keep="last")]
        frames.append(s)
    df = pd.concat(frames, axis=1).sort_index().ffill().dropna()
    df.index.name = "date"
    df.to_csv(out_csv)
    print(f"Saved {out_csv}: {len(df)} trading days x {len(ETF_TICKERS)} ETFs ({df.index.min().date()} to {df.index.max().date()})")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    etf_csv = os.path.join(DATA_DIR, "etf_prices_2016_2025.csv")
    if not os.path.exists(etf_csv):
        download_etfs(etf_csv)
    else:
        print(f"Already present: {etf_csv}")

    opsd_csv = os.path.join(DATA_DIR, "opsd_eu_60min.csv")
    if not os.path.exists(opsd_csv):
        print(f"Downloading OPSD European Electricity Time Series (~130 MB) to {opsd_csv}...")
        urllib.request.urlretrieve(OPSD_URL, opsd_csv)
        print(f"Saved {opsd_csv}")
    else:
        print(f"Already present: {opsd_csv}")


if __name__ == "__main__":
    main()
