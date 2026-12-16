"""
Real-world public benchmark loaders for AffineDFL:
  1. load_opsd_energy_scheduling(zone='GB_GBN'):
     100% real OPSD/ENTSO-E hourly day-ahead electricity prices (2016-2019, ~1,450 real days x 24 hours)
     + real day-ahead load/solar/wind forecasts & lagged calendar covariates for 24-hour K=8 Energy-Aware Scheduling!
  2. load_etf_portfolio():
     100% real 10-year US Sector & Asset ETF daily prices (2016-2025, ~2,450 trading days x 11 ETFs)
     for signed-cost 5-day forward return Top-K portfolio selection (K=3 out of 11)!
"""
from __future__ import annotations
import os, math
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def load_opsd_energy_scheduling(zone: str = "DK_1") -> dict:
    """
    Build real daily 24-hour electricity price vectors C in R^{N x 24} (EUR/MWh, scaled by 1/10)
    and real day-ahead operational context features X in R^{N x p} from OPSD 2016-2019.
    Split chronologically: 2016-2018 train (~1,080 days), 2019 test (~365 days).
    """
    csv_path = os.path.join(DATA_DIR, "opsd_eu_60min.csv")
    price_col = f"{zone}_price_day_ahead"
    # Pick matching national load / wind / solar forecast columns available in OPSD
    prefix = zone.split("_")[0]
    hdr = pd.read_csv(csv_path, nrows=1).columns.tolist()
    feat_cols = [c for c in [
        f"{zone}_load_forecast_entsoe_transparency",
        f"{prefix}_load_forecast_entsoe_transparency",
        f"{zone}_wind_generation_actual",
        f"{prefix}_wind_generation_actual",
        f"{zone}_solar_generation_actual",
        f"{prefix}_solar_generation_actual",
    ] if c in hdr]
    usecols = ["utc_timestamp", price_col] + list(dict.fromkeys(feat_cols))
    df = pd.read_csv(csv_path, usecols=usecols)
    df["ts"] = pd.to_datetime(df["utc_timestamp"])
    df = df[(df["ts"] >= "2016-01-01") & (df["ts"] < "2020-01-01")].sort_values("ts").reset_index(drop=True)
    df[price_col] = df[price_col].ffill().bfill()
    for fc in feat_cols:
        df[fc] = df[fc].ffill().bfill()
    df["date"] = df["ts"].dt.date
    df["hour"] = df["ts"].dt.hour

    piv = df.pivot_table(index="date", columns="hour", values=price_col, aggfunc="mean").dropna()
    piv = piv[[h for h in range(24)]]
    daily_aux = df.groupby("date")[list(dict.fromkeys(feat_cols))].mean().reindex(piv.index).ffill().bfill()

    P_raw = piv.values / 10.0  # unit scale ~ 3.5 (10 EUR/MWh units)
    dates = pd.to_datetime(piv.index)
    aux_vals = daily_aux.values
    # Standardize auxiliary forecasts strictly on 2016-2018!
    tr_raw_mask = dates.year <= 2018
    aux_mu = np.mean(aux_vals[tr_raw_mask], axis=0, keepdims=True)
    aux_sd = np.std(aux_vals[tr_raw_mask], axis=0, keepdims=True) + 1e-6
    aux_norm = (aux_vals - aux_mu) / aux_sd

    X_list, C_list, yr_list = [], [], []
    for t in range(14, len(P_raw)):
        p_lag1 = P_raw[t - 1]
        p_lag7 = P_raw[t - 7]
        doy = dates[t].dayofyear
        dow = dates[t].dayofweek
        feats = [
            float(np.mean(p_lag1)),
            float(np.std(p_lag1)),
            float(np.mean(p_lag1[8:20]) - np.mean(p_lag1[0:6])),   # peak vs off-peak spread yesterday
            float(np.mean(p_lag7)),
            float(np.mean(p_lag7[8:20]) - np.mean(p_lag7[0:6])),   # peak vs off-peak spread last week
            math.sin(2.0 * math.pi * doy / 365.25),
            math.cos(2.0 * math.pi * doy / 365.25),
            1.0 if dow >= 5 else 0.0,
        ] + aux_norm[t - 1].tolist()
        X_list.append(feats)
        C_list.append(P_raw[t])
        yr_list.append(int(dates[t].year))

    X_all = np.asarray(X_list, dtype=np.float64)
    C_all = np.asarray(C_list, dtype=np.float64)
    yr_all = np.asarray(yr_list, dtype=np.int32)
    tr = yr_all <= 2018
    te = yr_all == 2019
    # Standardize X strictly on train
    x_mu = X_all[tr].mean(axis=0, keepdims=True)
    x_sd = X_all[tr].std(axis=0, keepdims=True) + 1e-6
    return {
        "zone": zone,
        "X_tr": (X_all[tr] - x_mu) / x_sd,
        "C_tr": C_all[tr],
        "X_te": (X_all[te] - x_mu) / x_sd,
        "C_te": C_all[te],
        "d": 24,
        "scale_eur_per_mwh": 10.0,
    }


def load_etf_portfolio(horizon_days: int = 5) -> dict:
    """
    Real 10-year 11-ETF US Market Portfolio dataset (2016-2025, Yahoo Finance).
    Cost vector c_t = -100 * r_{t -> t+horizon} (negative percentage forward return, SIGNED in R^11!).
    Context X_t: lagged 5d/20d/60d market momentum, volatility, TLT/GLD spreads, calendar.
    Chronological split: 2016-2022 train (~1,700 days), 2023-2025 test (~740 days).
    """
    csv_path = os.path.join(DATA_DIR, "etf_prices_2016_2025.csv")
    df = pd.read_csv(csv_path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    tickers = [c for c in df.columns if c != "date"]
    P = df[tickers].values.astype(np.float64)
    dates = df["date"]
    d = len(tickers)

    # Daily log returns
    ret1 = np.diff(np.log(P), axis=0)
    # 5-day forward percentage return -> cost = -100 * (P[t+h]/P[t] - 1) (SIGNED!)
    X_list, C_list, yr_list = [], [], []
    for t in range(60, len(P) - horizon_days):
        r5 = (P[t] / P[t - 5] - 1.0) * 100.0
        r20 = (P[t] / P[t - 20] - 1.0) * 100.0
        r60 = (P[t] / P[t - 60] - 1.0) * 100.0
        vol20 = np.std(ret1[t - 20:t], axis=0) * 100.0
        # Compact shared macro + sector features (p = 14) -> genuinely misspecified linear model for 11 assets!
        feats = [
            float(np.mean(r5[:9])),          # equity 5d mom
            float(np.mean(r20[:9])),         # equity 20d mom
            float(np.mean(r60[:9])),         # equity 60d mom
            float(np.std(r20[:9])),          # cross-sector dispersion
            float(np.mean(vol20[:9])),       # equity realized vol
            float(r5[9]), float(r20[9]),     # TLT bond mom
            float(r5[10]), float(r20[10]),   # GLD gold mom
            float(r20[0] - r20[2]),          # Tech vs Energy spread
            float(r20[1] - r20[7]),          # Financials vs Utilities spread
            float(r20[6] - r20[5]),          # Cyclical vs Staples spread
            math.sin(2.0 * math.pi * dates.iloc[t].dayofyear / 365.25),
            math.cos(2.0 * math.pi * dates.iloc[t].dayofyear / 365.25),
        ]
        fwd_cost = -(P[t + horizon_days] / P[t] - 1.0) * 100.0  # minimize negative return!
        X_list.append(feats)
        C_list.append(fwd_cost)
        yr_list.append(int(dates.iloc[t].year))

    X_all = np.asarray(X_list, dtype=np.float64)
    C_all = np.asarray(C_list, dtype=np.float64)
    yr_all = np.asarray(yr_list, dtype=np.int32)
    tr = yr_all <= 2022
    te = yr_all >= 2023
    x_mu = X_all[tr].mean(axis=0, keepdims=True)
    x_sd = X_all[tr].std(axis=0, keepdims=True) + 1e-6
    return {
        "tickers": tickers,
        "X_tr": (X_all[tr] - x_mu) / x_sd,
        "C_tr": C_all[tr],
        "X_te": (X_all[te] - x_mu) / x_sd,
        "C_te": C_all[te],
        "d": d,
    }
