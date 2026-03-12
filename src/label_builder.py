import numpy as np
import pandas as pd

try:
    from src.trade_execution import build_long_trade_outcomes
except ModuleNotFoundError:  # pragma: no cover - script execution fallback
    from trade_execution import build_long_trade_outcomes


LABEL_COLUMNS = [
    "dir_up_h",
    "future_ret_h",
    "future_log_ret_h",
    "mfe_ge_1_5",
    "mfe_h_atr",
    "mae_h_atr",
    "long_ok",
    "tp_hit_before_sl",
    "trade_return_gross",
    "trade_return_net",
    "exit_reason",
    "bars_to_exit",
    "realized_return_atr",
    "mfe_bucket",
]


def get_label_columns() -> list[str]:
    return LABEL_COLUMNS.copy()


def build_labels_single_symbol(
    df: pd.DataFrame,
    horizon: int = 8,
    entry_mode: str | None = None,
    tp_atr_multiple: float = 1.5,
    sl_atr_multiple: float = 1.0,
    fee_bps: float = 4.0,
) -> pd.DataFrame:
    """
    Build future labels for a SINGLE symbol without leakage in features.

    Important:
    - This function assumes df contains data for ONLY ONE symbol.
    - For multi-symbol datasets, group by symbol outside this function first.
    - Labels intentionally use future bars t+1 ... t+horizon.
    - These future values must NEVER be reused as features.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain at least: open, high, low, close
        For MFE/MAE in ATR units, atr_14 is also required.
    horizon : int
        Number of forward bars used for labels.
    entry_mode : str
        "close"     -> assume entry at close[t]
        "next_open" -> assume entry at open[t+1]
    tp_atr_multiple : float
        Take-profit distance in ATR units for triple-barrier labels.
    sl_atr_multiple : float
        Stop-loss distance in ATR units for triple-barrier labels.
    fee_bps : float
        Per-side fee in basis points used for net trade return labels.

    Notes
    -----
    - Labels are aligned to row t: "what happens after a decision made at t?"
    - Pass entry_mode explicitly from configuration to keep execution assumptions stable.
    """
    out = df.copy()

    required = {"open", "high", "low", "close"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if "atr_14" not in out.columns:
        raise ValueError(
            "Column 'atr_14' not found. Build features first or provide atr_14 "
            "before calling build_labels_single_symbol."
        )

    if "symbol" in out.columns and out["symbol"].nunique() > 1:
        raise ValueError(
            "build_labels_single_symbol received multiple symbols. "
            "Group by symbol outside this function first."
        )

    if entry_mode is None:
        raise ValueError(
            "entry_mode must be provided explicitly. "
            "Use config-driven execution semantics such as entry_mode='next_open'."
        )

    if entry_mode not in {"close", "next_open"}:
        raise ValueError("entry_mode must be either 'close' or 'next_open'")
    if tp_atr_multiple <= 0:
        raise ValueError("tp_atr_multiple must be > 0")
    if sl_atr_multiple <= 0:
        raise ValueError("sl_atr_multiple must be > 0")
    if fee_bps < 0:
        raise ValueError("fee_bps must be >= 0")

    out = out.sort_index().copy()

    eps = 1e-12

    o = out["open"].astype(float)
    h = out["high"].astype(float)
    l = out["low"].astype(float)
    c = out["close"].astype(float)
    atr = out["atr_14"].astype(float)

    # Entry price definition
    # - close: decision at close[t], theoretical entry at close[t]
    # - next_open: decision at close[t], execution at open[t+1]
    if entry_mode == "close":
        entry_price = c
    else:
        entry_price = o.shift(-1)

    # Future windows: strictly t+1 ... t+horizon
    future_highs = pd.concat([h.shift(-i) for i in range(1, horizon + 1)], axis=1)
    future_lows = pd.concat([l.shift(-i) for i in range(1, horizon + 1)], axis=1)
    future_window_ready = future_highs.notna().all(axis=1) & future_lows.notna().all(axis=1)
    future_max_high = future_highs.max(axis=1)
    future_min_low = future_lows.min(axis=1)

    # Fixed-horizon future close
    future_close_h = c.shift(-horizon)

    # Labels
    out["future_ret_h"] = (future_close_h / entry_price) - 1.0
    out["future_log_ret_h"] = np.log(future_close_h / entry_price)
    out["dir_up_h"] = np.where(
        future_close_h.notna() & entry_price.notna(),
        (future_close_h > entry_price).astype(float),
        np.nan,
    )

    # Favorable / adverse excursion in ATR units
    excursion_ready = future_window_ready & entry_price.notna() & atr.notna()
    out["mfe_h_atr"] = np.where(
        excursion_ready,
        (future_max_high - entry_price) / (atr + eps),
        np.nan,
    )
    out["mae_h_atr"] = np.where(
        excursion_ready,
        (entry_price - future_min_low) / (atr + eps),
        np.nan,
    )
    out["mfe_ge_1_5"] = np.where(
        out["mfe_h_atr"].notna(),
        (out["mfe_h_atr"] >= 1.5).astype(float),
        np.nan,
    )
    out["long_ok"] = np.where(
        out["mfe_h_atr"].notna() & out["mae_h_atr"].notna(),
        ((out["mfe_h_atr"] >= 1.5) & (out["mae_h_atr"] <= 1.0)).astype(float),
        np.nan,
    )

    trade_outcomes = build_long_trade_outcomes(
        open_prices=o.to_numpy(dtype=float),
        high_prices=h.to_numpy(dtype=float),
        low_prices=l.to_numpy(dtype=float),
        close_prices=c.to_numpy(dtype=float),
        atr_values=atr.to_numpy(dtype=float),
        horizon=horizon,
        tp_atr_multiple=tp_atr_multiple,
        sl_atr_multiple=sl_atr_multiple,
        fee_bps=fee_bps,
        entry_mode=entry_mode,
    )
    out["tp_hit_before_sl"] = trade_outcomes["tp_hit_before_sl"]
    out["trade_return_gross"] = trade_outcomes["trade_return_gross"]
    out["trade_return_net"] = trade_outcomes["trade_return_net"]
    out["exit_reason"] = trade_outcomes["exit_reason"]
    out["bars_to_exit"] = trade_outcomes["bars_to_exit"]
    out["realized_return_atr"] = trade_outcomes["realized_return_atr"]

    # Optional bucket label for MFE
    out["mfe_bucket"] = pd.cut(
        out["mfe_h_atr"],
        bins=[-np.inf, 0.5, 1.0, 2.0, np.inf],
        labels=[0, 1, 2, 3],
    )

    # Ready mask for labels only
    core_label_cols = [
        "dir_up_h",
        "future_ret_h",
        "future_log_ret_h",
        "mfe_ge_1_5",
        "mfe_h_atr",
        "mae_h_atr",
        "long_ok",
        "tp_hit_before_sl",
        "trade_return_gross",
        "trade_return_net",
        "exit_reason",
        "bars_to_exit",
        "realized_return_atr",
    ]
    out["labels_ready"] = out[core_label_cols].notna().all(axis=1)

    return out
