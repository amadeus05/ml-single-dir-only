import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "ret_1",
    "ret_3",
    "ret_12",
    "accel_3_12",
    "close_pos_in_bar",
    "body_frac",
    "upper_wick_frac",
    "lower_wick_frac",
    "atr_norm",
    "bar_range_atr",
    "volatility_10",
    "volatility_ratio",
    "range_compression_10_50",
    "volume_zscore_20",
    "volume_ratio_5_20",
    "signed_volume_pressure",
    "close_pos_in_20_range",
    "dist_to_breakout_high_20_atr",
    "dist_to_ema20_atr",
    "ema20_ema50_spread_atr",
    "htf_ret_3",
    "htf_ret_12",
    "htf_atr_norm",
    "htf_volatility_ratio",
    "htf_range_compression_10_50",
    "htf_close_pos_in_20_range",
    "htf_dist_to_ema20_atr",
    "htf_ema20_ema50_spread_atr",
    "funding_rate_last",
    "funding_rate_abs",
    "funding_rate_zscore_30",
    "btc_ret_1",
    "btc_ret_3",
    "btc_ret_12",
    "btc_volatility_ratio",
    "btc_dist_to_ema20_atr",
    "universe_median_ret_1",
    "fraction_symbols_above_ema20",
    "fraction_symbols_above_ema50",
    "fraction_symbols_near_breakout",
    "hour_of_day",
    "day_of_week",
    "ret_1_rank_pct",
    "volume_rank_pct",
    "breakout_proximity_rank_pct",
    "funding_rate_rank_pct",
    "ret_1_minus_btc_ret_1",
    "ret_1_minus_universe_median_ret_1",
]
SETUP_COLUMNS = [
    "candidate_breakout",
    "candidate_pullback",
    "candidate_squeeze",
    "is_candidate",
    "setup_type",
]

HTF_RESAMPLE_RULE = "4h"
HTF_FEATURE_COLUMNS = [
    "htf_ret_3",
    "htf_ret_12",
    "htf_atr_norm",
    "htf_volatility_ratio",
    "htf_range_compression_10_50",
    "htf_close_pos_in_20_range",
    "htf_dist_to_ema20_atr",
    "htf_ema20_ema50_spread_atr",
]
MARKET_FEATURE_COLUMNS = [
    "btc_ret_1",
    "btc_ret_3",
    "btc_ret_12",
    "btc_volatility_ratio",
    "btc_dist_to_ema20_atr",
    "universe_median_ret_1",
    "fraction_symbols_above_ema20",
    "fraction_symbols_above_ema50",
    "fraction_symbols_near_breakout",
    "hour_of_day",
    "day_of_week",
]
CROSS_SECTIONAL_FEATURE_COLUMNS = [
    "ret_1_rank_pct",
    "volume_rank_pct",
    "breakout_proximity_rank_pct",
    "funding_rate_rank_pct",
    "ret_1_minus_btc_ret_1",
    "ret_1_minus_universe_median_ret_1",
]
BETA_TEST_FEATURE_COLUMNS = [
    "dist_to_support_50_atr",
    "dist_to_resistance_50_atr",
]
FEATURE_GROUPS = {
    "base_price_features": [
        "ret_1",
        "ret_3",
        "ret_12",
        "accel_3_12",
        "close_pos_in_bar",
        "body_frac",
        "upper_wick_frac",
        "lower_wick_frac",
        "atr_norm",
        "bar_range_atr",
        "volatility_10",
        "volatility_ratio",
        "range_compression_10_50",
        "close_pos_in_20_range",
        "dist_to_breakout_high_20_atr",
        "dist_to_ema20_atr",
        "ema20_ema50_spread_atr",
    ],
    "volume_features": [
        "volume_zscore_20",
        "volume_ratio_5_20",
        "signed_volume_pressure",
    ],
    "htf_features": HTF_FEATURE_COLUMNS,
    "funding_features": [
        "funding_rate_last",
        "funding_rate_abs",
        "funding_rate_zscore_30",
    ],
    "market_features": MARKET_FEATURE_COLUMNS,
    "cross_sectional_features": CROSS_SECTIONAL_FEATURE_COLUMNS,
    "beta_test_features": BETA_TEST_FEATURE_COLUMNS,
}


def get_feature_columns() -> list[str]:
    return FEATURE_COLUMNS.copy()


def get_setup_columns() -> list[str]:
    return SETUP_COLUMNS.copy()


def get_market_feature_columns() -> list[str]:
    return MARKET_FEATURE_COLUMNS.copy()


def get_cross_sectional_feature_columns() -> list[str]:
    return CROSS_SECTIONAL_FEATURE_COLUMNS.copy()


def get_beta_test_feature_columns() -> list[str]:
    return BETA_TEST_FEATURE_COLUMNS.copy()


def get_feature_groups() -> dict[str, list[str]]:
    return {name: columns.copy() for name, columns in FEATURE_GROUPS.items()}


def resolve_feature_columns_from_groups(enabled_groups: list[str]) -> list[str]:
    groups = get_feature_groups()
    invalid = sorted(set(enabled_groups) - set(groups))
    if invalid:
        raise ValueError(f"Unsupported feature groups: {invalid}")

    ordered_columns: list[str] = []
    seen: set[str] = set()
    for group_name in enabled_groups:
        for column in groups[group_name]:
            if column not in seen:
                ordered_columns.append(column)
                seen.add(column)
    return ordered_columns


def build_features_single_symbol(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build leakage-safe OHLCV features for a SINGLE symbol.

    Important:
    - This function assumes df contains data for ONLY ONE symbol.
    - For multi-symbol datasets, DO NOT run rolling/EMA/ATR on the whole combined dataframe.
      Instead, first group by symbol outside this function, then apply this function per symbol.
      Example:
          df = (
              df.sort_values(["symbol", "timestamp"])
                .groupby("symbol", group_keys=False)
                .apply(build_features_single_symbol)
          )

    Assumptions:
    - Data is sorted in ascending time order before calling this function.
    - Required columns: open, high, low, close, volume
    - For HTF alignment, provide either a UTC-like `timestamp` column or a DatetimeIndex.
    - `funding_rate_last`, if present, must already represent the last funding
      value known by the close of bar t.

    Leakage policy:
    - Features at row t use only information available by CLOSE of bar t.
    - No future data is used in any feature.
    """
    out = df.copy()

    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if "symbol" in out.columns and out["symbol"].nunique() > 1:
        raise ValueError(
            "build_features_single_symbol received multiple symbols. "
            "Group by symbol outside this function first."
        )

    out = out.sort_index().copy()

    eps = 1e-12

    o = out["open"].astype(float)
    h = out["high"].astype(float)
    l = out["low"].astype(float)
    c = out["close"].astype(float)
    v = out["volume"].astype(float)

    # ------------------------------------------------------------------
    # 1) Momentum / returns
    # ------------------------------------------------------------------
    out["ret_1"] = c.pct_change(1)
    out["ret_3"] = c.pct_change(3)
    out["ret_12"] = c.pct_change(12)
    out["accel_3_12"] = out["ret_3"] - (out["ret_12"] / 4.0)

    log_ret = np.log(c / c.shift(1))

    # ------------------------------------------------------------------
    # 2) Candle structure
    # ------------------------------------------------------------------
    bar_range = (h - l).clip(lower=0.0)

    out["close_pos_in_bar"] = (c - l) / (bar_range + eps)
    out["body_frac"] = (c - o).abs() / (bar_range + eps)
    out["upper_wick_frac"] = (h - np.maximum(o, c)) / (bar_range + eps)
    out["lower_wick_frac"] = (np.minimum(o, c) - l) / (bar_range + eps)

    for col in ["close_pos_in_bar", "body_frac", "upper_wick_frac", "lower_wick_frac"]:
        out[col] = out[col].clip(lower=0.0, upper=1.0)

    # ------------------------------------------------------------------
    # 3) ATR / volatility
    # ------------------------------------------------------------------
    prev_close = c.shift(1)

    tr = pd.concat(
        [
            h - l,
            (h - prev_close).abs(),
            (l - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Wilder-style ATR(14), no look-ahead
    out["atr_14"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    # Keep raw ATR as an internal helper for normalized features and labels.
    out["atr_norm"] = out["atr_14"] / (c + eps)
    out["bar_range_atr"] = bar_range / (out["atr_14"] + eps)

    vol_10 = log_ret.rolling(10, min_periods=10).std()
    vol_50 = log_ret.rolling(50, min_periods=50).std()

    out["volatility_10"] = vol_10
    out["volatility_ratio"] = vol_10 / (vol_50 + eps)

    avg_range_10 = bar_range.rolling(10, min_periods=10).mean()
    avg_range_50 = bar_range.rolling(50, min_periods=50).mean()
    out["range_compression_10_50"] = avg_range_10 / (avg_range_50 + eps)

    # ------------------------------------------------------------------
    # 4) Volume
    # ------------------------------------------------------------------
    vol_mean_20 = v.rolling(20, min_periods=20).mean()
    vol_std_20 = v.rolling(20, min_periods=20).std()

    out["volume_zscore_20"] = (v - vol_mean_20) / (vol_std_20 + eps)

    vol_mean_5 = v.rolling(5, min_periods=5).mean()
    out["volume_ratio_5_20"] = vol_mean_5 / (vol_mean_20 + eps)

    candle_sign = np.sign(c - o)
    out["signed_volume_pressure"] = candle_sign * out["volume_zscore_20"]

    # ------------------------------------------------------------------
    # 5) Context / trend
    # ------------------------------------------------------------------
    # Uses bars up to and including current bar t.
    # This is safe if your trading decision is made AFTER close of bar t.
    rolling_high_20 = h.rolling(20, min_periods=20).max()
    rolling_low_20 = l.rolling(20, min_periods=20).min()

    out["close_pos_in_20_range"] = (c - rolling_low_20) / (
        (rolling_high_20 - rolling_low_20) + eps
    )
    out["close_pos_in_20_range"] = out["close_pos_in_20_range"].clip(0.0, 1.0)

    out["dist_to_breakout_high_20_atr"] = (rolling_high_20 - c) / (out["atr_14"] + eps)

    out["ema_20"] = c.ewm(span=20, adjust=False, min_periods=20).mean()
    out["ema_50"] = c.ewm(span=50, adjust=False, min_periods=50).mean()

    out["dist_to_ema20_atr"] = (c - out["ema_20"]) / (out["atr_14"] + eps)
    out["ema20_ema50_spread_atr"] = (out["ema_20"] - out["ema_50"]) / (out["atr_14"] + eps)

    rolling_resistance_50 = h.rolling(50, min_periods=50).max()
    rolling_support_50 = l.rolling(50, min_periods=50).min()
    out["dist_to_resistance_50_atr"] = (rolling_resistance_50 - c) / (out["atr_14"] + eps)
    out["dist_to_support_50_atr"] = (c - rolling_support_50) / (out["atr_14"] + eps)

    # ------------------------------------------------------------------
    # 6) Higher-timeframe context
    # ------------------------------------------------------------------
    # Proxy HTF regime features built from the same single-symbol OHLCV stream.
    # For a 1h base dataset we resample to 4h and join only the LAST fully
    # closed 4h bar available by the close of the current 1h bar.
    out = _attach_htf_features(out, eps=eps)

    # ------------------------------------------------------------------
    # 7) Funding regime
    # ------------------------------------------------------------------
    # These features use the last funding value already known by bar close t.
    if "funding_rate_last" in out.columns:
        funding = pd.to_numeric(out["funding_rate_last"], errors="coerce")
    else:
        funding = pd.Series(np.nan, index=out.index, dtype=float)
    out["funding_rate_last"] = funding
    out["funding_rate_abs"] = funding.abs()

    funding_mean_30 = funding.rolling(30, min_periods=30).mean()
    funding_std_30 = funding.rolling(30, min_periods=30).std()
    out["funding_rate_zscore_30"] = (funding - funding_mean_30) / (funding_std_30 + eps)

    out = _attach_setup_candidates(out)
    out = _ensure_panel_feature_columns(out)

    # Ready mask for features only
    out["features_ready"] = out[get_feature_columns()].notna().all(axis=1)

    return out


def attach_market_and_cross_sectional_features(
    frame: pd.DataFrame,
    *,
    enable_market_features: bool = False,
    enable_cross_sectional_features: bool = False,
    btc_symbol: str = "BTCUSDT",
) -> pd.DataFrame:
    out = frame.copy()
    if out.empty:
        return _ensure_panel_feature_columns(out)

    required = {"timestamp", "symbol", "close", "volume"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"Panel feature assembly requires columns: {missing}")

    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out = out.sort_values(["timestamp", "symbol"]).copy()
    out = _ensure_panel_feature_columns(out)

    requires_btc_symbol = enable_market_features or enable_cross_sectional_features
    if requires_btc_symbol and btc_symbol not in set(out["symbol"].astype(str)):
        raise ValueError(
            f"Panel features require benchmark symbol '{btc_symbol}' in the dataset."
        )

    if enable_market_features:
        out = _attach_market_features(out, btc_symbol=btc_symbol)

    if enable_cross_sectional_features:
        out = _attach_cross_sectional_features(out, btc_symbol=btc_symbol)

    out["features_ready"] = out[get_feature_columns()].notna().all(axis=1)
    return out


def _attach_htf_features(frame: pd.DataFrame, eps: float) -> pd.DataFrame:
    out = frame.copy()
    timestamp = _resolve_timestamp_series(out)
    htf = _build_htf_feature_frame(out, timestamp=timestamp, eps=eps)

    if htf.empty:
        for column in HTF_FEATURE_COLUMNS:
            out[column] = np.nan
        return out

    close_boundary = _resolve_close_boundary(out, timestamp)
    out["_htf_join_timestamp"] = (
        close_boundary.dt.floor(HTF_RESAMPLE_RULE) - pd.Timedelta(HTF_RESAMPLE_RULE)
    )
    out = out.join(htf, on="_htf_join_timestamp")
    out = out.drop(columns="_htf_join_timestamp")
    return out


def _ensure_panel_feature_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in MARKET_FEATURE_COLUMNS + CROSS_SECTIONAL_FEATURE_COLUMNS:
        if column not in out.columns:
            out[column] = 0.0
    return out


def _attach_market_features(frame: pd.DataFrame, btc_symbol: str) -> pd.DataFrame:
    out = frame.copy()
    btc_frame = (
        out.loc[out["symbol"].astype(str) == btc_symbol, ["timestamp"] + [
            "ret_1",
            "ret_3",
            "ret_12",
            "volatility_ratio",
            "dist_to_ema20_atr",
        ]]
        .drop_duplicates(subset=["timestamp"])
        .rename(
            columns={
                "ret_1": "btc_ret_1",
                "ret_3": "btc_ret_3",
                "ret_12": "btc_ret_12",
                "volatility_ratio": "btc_volatility_ratio",
                "dist_to_ema20_atr": "btc_dist_to_ema20_atr",
            }
        )
    )
    btc_lookup = btc_frame.set_index("timestamp")
    for column in btc_lookup.columns:
        out[column] = out["timestamp"].map(btc_lookup[column])

    out["universe_median_ret_1"] = out.groupby("timestamp", observed=False)["ret_1"].transform("median")
    out["_above_ema20"] = (out["close"].astype(float) > out["ema_20"].astype(float)).astype(float)
    out["_above_ema50"] = (out["close"].astype(float) > out["ema_50"].astype(float)).astype(float)
    out["_near_breakout"] = (
        out["dist_to_breakout_high_20_atr"].astype(float) <= 0.6
    ).astype(float)
    out["fraction_symbols_above_ema20"] = out.groupby("timestamp", observed=False)["_above_ema20"].transform("mean")
    out["fraction_symbols_above_ema50"] = out.groupby("timestamp", observed=False)["_above_ema50"].transform("mean")
    out["fraction_symbols_near_breakout"] = out.groupby("timestamp", observed=False)["_near_breakout"].transform("mean")
    out = out.drop(columns=["_above_ema20", "_above_ema50", "_near_breakout"])

    ts = pd.to_datetime(out["timestamp"], utc=True)
    out["hour_of_day"] = ts.dt.hour.astype(float)
    out["day_of_week"] = ts.dt.dayofweek.astype(float)
    return out


def _attach_cross_sectional_features(frame: pd.DataFrame, btc_symbol: str) -> pd.DataFrame:
    out = frame.copy()
    grouped = out.groupby("timestamp", observed=False)
    btc_ret_by_timestamp = (
        out.loc[out["symbol"].astype(str) == btc_symbol, ["timestamp", "ret_1"]]
        .drop_duplicates(subset=["timestamp"])
        .set_index("timestamp")["ret_1"]
    )
    universe_median_ret_1 = grouped["ret_1"].transform("median")

    out["ret_1_rank_pct"] = grouped["ret_1"].rank(method="average", pct=True)
    out["volume_rank_pct"] = grouped["volume"].rank(method="average", pct=True)
    out["breakout_proximity_rank_pct"] = grouped["dist_to_breakout_high_20_atr"].rank(
        method="average",
        pct=True,
        ascending=False,
    )
    out["funding_rate_rank_pct"] = grouped["funding_rate_last"].rank(
        method="average",
        pct=True,
    )
    out["funding_rate_rank_pct"] = out["funding_rate_rank_pct"].fillna(0.5)

    out["ret_1_minus_btc_ret_1"] = out["ret_1"] - out["timestamp"].map(btc_ret_by_timestamp)
    out["ret_1_minus_universe_median_ret_1"] = out["ret_1"] - universe_median_ret_1
    return out


def _build_htf_feature_frame(
    frame: pd.DataFrame,
    timestamp: pd.Series,
    eps: float,
) -> pd.DataFrame:
    base = frame.copy()
    base.index = pd.DatetimeIndex(timestamp)

    resample_kwargs = {"label": "left", "closed": "left"}
    htf = pd.DataFrame(
        {
            "open": base["open"].astype(float).resample(HTF_RESAMPLE_RULE, **resample_kwargs).first(),
            "high": base["high"].astype(float).resample(HTF_RESAMPLE_RULE, **resample_kwargs).max(),
            "low": base["low"].astype(float).resample(HTF_RESAMPLE_RULE, **resample_kwargs).min(),
            "close": base["close"].astype(float).resample(HTF_RESAMPLE_RULE, **resample_kwargs).last(),
            "volume": base["volume"].astype(float).resample(HTF_RESAMPLE_RULE, **resample_kwargs).sum(),
            "_row_count": base["close"].resample(HTF_RESAMPLE_RULE, **resample_kwargs).count(),
        }
    )
    htf = htf.loc[htf["_row_count"] == 4].copy()
    if htf.empty:
        return htf.reindex(columns=HTF_FEATURE_COLUMNS)

    o = htf["open"]
    h = htf["high"]
    l = htf["low"]
    c = htf["close"]

    htf["htf_ret_3"] = c.pct_change(3)
    htf["htf_ret_12"] = c.pct_change(12)

    prev_close = c.shift(1)
    bar_range = (h - l).clip(lower=0.0)
    tr = pd.concat(
        [
            h - l,
            (h - prev_close).abs(),
            (l - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    log_ret = np.log(c / c.shift(1))
    vol_10 = log_ret.rolling(10, min_periods=10).std()
    vol_50 = log_ret.rolling(50, min_periods=50).std()
    avg_range_10 = bar_range.rolling(10, min_periods=10).mean()
    avg_range_50 = bar_range.rolling(50, min_periods=50).mean()
    rolling_high_20 = h.rolling(20, min_periods=20).max()
    rolling_low_20 = l.rolling(20, min_periods=20).min()
    ema_20 = c.ewm(span=20, adjust=False, min_periods=20).mean()
    ema_50 = c.ewm(span=50, adjust=False, min_periods=50).mean()

    htf["htf_atr_norm"] = atr_14 / (c + eps)
    htf["htf_volatility_ratio"] = vol_10 / (vol_50 + eps)
    htf["htf_range_compression_10_50"] = avg_range_10 / (avg_range_50 + eps)
    htf["htf_close_pos_in_20_range"] = (c - rolling_low_20) / (
        (rolling_high_20 - rolling_low_20) + eps
    )
    htf["htf_close_pos_in_20_range"] = htf["htf_close_pos_in_20_range"].clip(0.0, 1.0)
    htf["htf_dist_to_ema20_atr"] = (c - ema_20) / (atr_14 + eps)
    htf["htf_ema20_ema50_spread_atr"] = (ema_20 - ema_50) / (atr_14 + eps)

    return htf[HTF_FEATURE_COLUMNS].copy()


def _resolve_timestamp_series(frame: pd.DataFrame) -> pd.Series:
    if "timestamp" in frame.columns:
        return pd.to_datetime(frame["timestamp"], utc=True)

    if isinstance(frame.index, pd.DatetimeIndex):
        return pd.Series(pd.to_datetime(frame.index, utc=True), index=frame.index)

    raise ValueError(
        "HTF feature alignment requires a 'timestamp' column or a DatetimeIndex."
    )


def _resolve_close_boundary(frame: pd.DataFrame, timestamp: pd.Series) -> pd.Series:
    if "close_time" in frame.columns:
        close_time = pd.to_datetime(frame["close_time"], unit="ms", utc=True)
        return close_time + pd.Timedelta(milliseconds=1)

    delta = timestamp.diff().dropna()
    base_step = delta.mode().iloc[0] if not delta.empty else pd.Timedelta(hours=1)
    return timestamp + base_step


def _attach_setup_candidates(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()

    breakout_candidate = (
        (out["dist_to_breakout_high_20_atr"] >= 0.0)
        & (out["dist_to_breakout_high_20_atr"] <= 0.6)
        & (out["close_pos_in_20_range"] >= 0.65)
        & (out["htf_ret_12"] > 0.0)
        & (out["htf_ema20_ema50_spread_atr"] > 0.0)
        & (
            (out["volume_ratio_5_20"] > 1.05)
            | (out["volume_zscore_20"] > 0.5)
            | ((out["ret_3"] > 0.0) & (out["close_pos_in_bar"] > 0.7))
        )
    )

    pullback_candidate = (
        (out["htf_ret_12"] > 0.0)
        & (out["htf_ema20_ema50_spread_atr"] > 0.0)
        & (out["ema20_ema50_spread_atr"] > 0.0)
        & (out["dist_to_ema20_atr"] >= -0.75)
        & (out["dist_to_ema20_atr"] <= 0.25)
        & (out["close_pos_in_20_range"] >= 0.30)
        & (out["ret_1"] > -0.03)
    )

    squeeze_candidate = (
        (out["range_compression_10_50"] < 0.85)
        & (out["volatility_ratio"] < 0.90)
        & (out["bar_range_atr"] < 1.2)
        & (out["htf_ema20_ema50_spread_atr"] >= 0.0)
        & (
            (out["close_pos_in_bar"] > 0.65)
            | (out["dist_to_breakout_high_20_atr"] <= 0.75)
            | (out["volume_zscore_20"] > 0.5)
        )
    )

    out["candidate_breakout"] = breakout_candidate.fillna(False).astype(bool)
    out["candidate_pullback"] = pullback_candidate.fillna(False).astype(bool)
    out["candidate_squeeze"] = squeeze_candidate.fillna(False).astype(bool)
    out["is_candidate"] = (
        out["candidate_breakout"] | out["candidate_pullback"] | out["candidate_squeeze"]
    )

    out["setup_type"] = "none"
    out.loc[out["candidate_squeeze"], "setup_type"] = "squeeze"
    out.loc[out["candidate_pullback"], "setup_type"] = "pullback"
    out.loc[out["candidate_breakout"], "setup_type"] = "breakout"

    return out
