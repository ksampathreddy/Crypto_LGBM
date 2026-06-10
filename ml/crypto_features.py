"""
Shared feature-building primitives for the crypto pdh_range_sl_trig_flip
ML pipeline. Used by both the offline exporter
(``scripts/ml_export_crypto_trades.py``) and the live ML filter wired
into the strategy script. Keeping a single source of truth here means
the features the model was trained on are byte-identical to the features
it sees at inference time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ── Causal indicators ──────────────────────────────────────────────────────

def wilder_smooth(s: pd.Series, period: int) -> pd.Series:
    return s.ewm(alpha=1.0 / period, adjust=False).mean()


def dmi_adx(h: pd.Series, l: pd.Series, c: pd.Series, period: int):
    prev_c = c.shift(1)
    prev_h = h.shift(1)
    prev_l = l.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    up_move = h - prev_h
    down_move = prev_l - l
    plus_dm = ((up_move > down_move) & (up_move > 0)).astype(float) * up_move
    minus_dm = ((down_move > up_move) & (down_move > 0)).astype(float) * down_move
    atr = wilder_smooth(tr, period)
    plus_dm_s = wilder_smooth(plus_dm, period)
    minus_dm_s = wilder_smooth(minus_dm, period)
    plus_di = 100.0 * plus_dm_s / atr.replace(0, pd.NA)
    minus_di = 100.0 * minus_dm_s / atr.replace(0, pd.NA)
    di_sum = (plus_di + minus_di).replace(0, pd.NA)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    adx = wilder_smooth(dx.fillna(0), period)
    return plus_di, minus_di, adx


def percentrank(window: pd.Series) -> float:
    current = window.iloc[-1]
    past = window.iloc[:-1]
    if len(past) == 0:
        return float("nan")
    return (past <= current).sum() / len(past) * 100.0


# ── Per-frame feature builders ─────────────────────────────────────────────

def build_daily_features(df_d: pd.DataFrame) -> pd.DataFrame:
    """Per-date causal daily features. Indexed by Python ``date`` object."""
    df = df_d.sort_values("time").reset_index(drop=True).copy()
    h, l, c = df["high"], df["low"], df["close"]
    prev_c = c.shift(1)

    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr14 = wilder_smooth(tr, 14)
    plus_di, minus_di, adx = dmi_adx(h, l, c, 14)

    bb_period = 20
    bb_mult = 2.0
    bbw_lookback = 100
    basis = c.rolling(bb_period).mean()
    std = c.rolling(bb_period).std(ddof=0)
    bbw = (basis + bb_mult * std - (basis - bb_mult * std)) / basis
    bbw_rank = bbw.rolling(bbw_lookback).apply(percentrank, raw=False)

    log_ret = np.log(c / prev_c)
    daily_ret_1 = c / prev_c - 1.0
    daily_ret_5 = c / c.shift(5) - 1.0
    daily_ret_20 = c / c.shift(20) - 1.0

    rv_5 = log_ret.rolling(5).std(ddof=0)
    rv_20 = log_ret.rolling(20).std(ddof=0)
    rv_100 = log_ret.rolling(100).std(ddof=0)
    vol_ratio_5_100 = rv_5 / rv_100
    vol_ratio_20_100 = rv_20 / rv_100

    up_days_5 = (log_ret > 0).rolling(5).sum()
    up_days_20 = (log_ret > 0).rolling(20).sum()

    atr_pct = atr14 / c
    atr_pct_rank_252 = atr_pct.rolling(252).apply(percentrank, raw=False)
    daily_range_atr = (h - l) / atr14

    out = pd.DataFrame({
        "atr14": atr14,
        "atr_pct": atr_pct,
        "atr_pct_rank_252": atr_pct_rank_252,
        "adx14": adx,
        "plus_di14": plus_di,
        "minus_di14": minus_di,
        "di_diff": plus_di - minus_di,
        "bbw": bbw,
        "bbw_pct_100": bbw_rank,
        "daily_ret_1": daily_ret_1,
        "daily_ret_5": daily_ret_5,
        "daily_ret_20": daily_ret_20,
        "realized_vol_5": rv_5,
        "realized_vol_20": rv_20,
        "vol_ratio_5_100": vol_ratio_5_100,
        "vol_ratio_20_100": vol_ratio_20_100,
        "up_days_5": up_days_5,
        "up_days_20": up_days_20,
        "daily_range_atr": daily_range_atr,
        "daily_close": c,
    })
    out["date"] = df["time"].dt.date
    return out.set_index("date")


def build_15m_features(df_1m: pd.DataFrame) -> pd.DataFrame:
    """Resample 1m → 15m and compute causal momentum/vol features."""
    g = (
        df_1m.set_index("time").resample("15min", label="left", closed="left")
        .agg(open=("open", "first"), high=("high", "max"),
             low=("low", "min"), close=("close", "last"),
             volume=("volume", "sum"))
        .dropna(subset=["open"])
    )
    o, h, l, c, v = g["open"], g["high"], g["low"], g["close"], g["volume"]
    log_ret = np.log(c / c.shift(1))
    out = pd.DataFrame({
        "rv_20bar": log_ret.rolling(20).std(ddof=0),
        "rv_50bar": log_ret.rolling(50).std(ddof=0),
        "rv_200bar": log_ret.rolling(200).std(ddof=0),
        "mom_5bar": c / c.shift(5) - 1.0,
        "mom_20bar": c / c.shift(20) - 1.0,
        "mom_50bar": c / c.shift(50) - 1.0,
        "range_5bar": h.rolling(5).max() - l.rolling(5).min(),
        "range_20bar": h.rolling(20).max() - l.rolling(20).min(),
        "vol_ratio_20bar": v / v.rolling(20).mean(),
    })
    return out


# ── At-signal feature snapshot (causal lookups) ────────────────────────────

def intraday_lookup(intraday: pd.DataFrame, signal_time: pd.Timestamp) -> pd.Series | None:
    """Most-recent 15m feature row whose start is <= ``signal_time``."""
    idx = intraday.index
    pos = idx.searchsorted(signal_time, side="right") - 1
    if pos < 0:
        return None
    return intraday.iloc[pos]


def prior_daily_lookup(daily: pd.DataFrame, signal_date) -> pd.Series | None:
    idx = daily.index
    valid = idx[idx < signal_date]
    if len(valid) == 0:
        return None
    return daily.loc[valid[-1]]


def make_signal_features(
    symbol: str,
    idx: int,
    ts,
    direction: str,
    entry: float,
    sl: float,
    risk: float,
    bar_o: float,
    bar_h: float,
    bar_l: float,
    period_open: float,
    intraday_high: float,
    intraday_low: float,
    pdh: float,
    pdl: float,
    daily_feats: pd.DataFrame,
    intraday_feats: pd.DataFrame,
) -> dict:
    """Build the at-signal feature dict matching the trained model's schema.

    ``direction`` is the string ``"LONG"`` or ``"SHORT"``; the dict stores
    +1/-1 to match the training categorical encoding.
    """
    bar_date = pd.Timestamp(ts).date()
    bar_time = pd.Timestamp(ts)

    daily_row = prior_daily_lookup(daily_feats, bar_date)
    intraday_row = intraday_lookup(intraday_feats, bar_time)

    atr = float(daily_row["atr14"]) if daily_row is not None and pd.notna(daily_row["atr14"]) else float("nan")

    pdh_pdl_range = pdh - pdl
    pdh_pdl_range_atr = pdh_pdl_range / atr if atr and atr > 0 else float("nan")
    pdh_pdl_range_pct = pdh_pdl_range / pdh if pdh > 0 else float("nan")
    risk_pct = risk / entry if entry > 0 else float("nan")

    intraday_range_atr = (intraday_high - intraday_low) / atr if atr and atr > 0 else float("nan")
    intraday_range_pct = (intraday_high - intraday_low) / pdh if pdh > 0 else float("nan")

    if direction == "LONG":
        gap_size_pct = (bar_o - entry) / entry if bar_o > entry and entry > 0 else 0.0
    else:
        gap_size_pct = (entry - bar_o) / entry if bar_o < entry and entry > 0 else 0.0
    gap_size_atr = gap_size_pct * entry / atr if atr and atr > 0 else float("nan")

    prev_close = float(daily_row["daily_close"]) if daily_row is not None and pd.notna(daily_row["daily_close"]) else float("nan")
    dist_close_to_level_atr = float("nan")
    dist_close_to_level_pct = float("nan")
    if pd.notna(prev_close):
        if direction == "LONG":
            dist_close_to_level_pct = (entry - prev_close) / prev_close if prev_close > 0 else float("nan")
        else:
            dist_close_to_level_pct = (prev_close - entry) / prev_close if prev_close > 0 else float("nan")
        if atr and atr > 0:
            dist_close_to_level_atr = dist_close_to_level_pct * prev_close / atr

    intraday_drift_pct = (bar_o - period_open) / period_open if period_open > 0 else float("nan")

    feat = {
        "symbol": symbol,
        "signal_idx": int(idx),
        "entry_time": bar_time,
        "entry_date": bar_date,
        "direction": 1 if direction == "LONG" else -1,
        "entry_price": float(entry),
        "sl_price": float(sl),
        "risk_points": float(risk),
        "risk_pct": float(risk_pct) if pd.notna(risk_pct) else float("nan"),
        "pdh": float(pdh),
        "pdl": float(pdl),
        "pdh_pdl_range_atr": pdh_pdl_range_atr,
        "pdh_pdl_range_pct": pdh_pdl_range_pct,
        "intraday_range_atr": intraday_range_atr,
        "intraday_range_pct": intraday_range_pct,
        "intraday_drift_pct": intraday_drift_pct,
        "gap_size_atr": gap_size_atr,
        "gap_size_pct": gap_size_pct,
        "dist_close_to_level_atr": dist_close_to_level_atr,
        "dist_close_to_level_pct": dist_close_to_level_pct,
        "bar_hour_utc": int(bar_time.hour),
        "bar_minute_of_day": int(bar_time.hour) * 60 + int(bar_time.minute),
        "bar_dow": int(bar_time.dayofweek),
        "bar_o": float(bar_o),
        "bar_h": float(bar_h),
        "bar_l": float(bar_l),
    }

    if daily_row is not None:
        for k in (
            "atr14", "atr_pct", "atr_pct_rank_252",
            "adx14", "plus_di14", "minus_di14", "di_diff",
            "bbw", "bbw_pct_100",
            "daily_ret_1", "daily_ret_5", "daily_ret_20",
            "realized_vol_5", "realized_vol_20",
            "vol_ratio_5_100", "vol_ratio_20_100",
            "up_days_5", "up_days_20",
            "daily_range_atr",
        ):
            feat[k] = float(daily_row[k]) if pd.notna(daily_row[k]) else float("nan")

    if intraday_row is not None:
        for k in (
            "rv_20bar", "rv_50bar", "rv_200bar",
            "mom_5bar", "mom_20bar", "mom_50bar",
            "range_5bar", "range_20bar", "vol_ratio_20bar",
        ):
            feat[k] = float(intraday_row[k]) if pd.notna(intraday_row[k]) else float("nan")

    return feat
