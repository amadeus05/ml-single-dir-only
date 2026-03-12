from __future__ import annotations

import numpy as np
import pandas as pd


def build_long_trade_outcomes(
    *,
    open_prices: np.ndarray,
    high_prices: np.ndarray,
    low_prices: np.ndarray,
    close_prices: np.ndarray,
    atr_values: np.ndarray,
    horizon: int,
    tp_atr_multiple: float,
    sl_atr_multiple: float,
    fee_bps: float,
    entry_mode: str = "next_open",
) -> dict[str, object]:
    if entry_mode not in {"close", "next_open"}:
        raise ValueError("entry_mode must be either 'close' or 'next_open'")
    if horizon <= 0:
        raise ValueError("horizon must be > 0")
    if tp_atr_multiple <= 0:
        raise ValueError("tp_atr_multiple must be > 0")
    if sl_atr_multiple <= 0:
        raise ValueError("sl_atr_multiple must be > 0")
    if fee_bps < 0:
        raise ValueError("fee_bps must be >= 0")

    size = len(close_prices)
    fee_rate = fee_bps / 10_000.0
    eps = 1e-12

    if entry_mode == "close":
        entry_prices = close_prices.astype(float, copy=True)
    else:
        entry_prices = np.roll(open_prices.astype(float, copy=True), -1)
        if size > 0:
            entry_prices[-1] = np.nan

    tp_prices = np.full(size, np.nan, dtype=float)
    sl_prices = np.full(size, np.nan, dtype=float)
    exit_prices = np.full(size, np.nan, dtype=float)
    exit_bar_index = np.full(size, np.nan, dtype=float)
    bars_to_exit = np.full(size, np.nan, dtype=float)
    tp_hit_before_sl = np.full(size, np.nan, dtype=float)
    trade_return_gross = np.full(size, np.nan, dtype=float)
    trade_return_net = np.full(size, np.nan, dtype=float)
    realized_return_atr = np.full(size, np.nan, dtype=float)
    exit_reason = np.full(size, None, dtype=object)

    for index in range(size):
        timeout_index = index + horizon
        entry_price = entry_prices[index]
        atr_value = atr_values[index]

        if timeout_index >= size:
            continue
        if not np.isfinite(entry_price) or not np.isfinite(atr_value):
            continue

        tp_price = entry_price + (tp_atr_multiple * atr_value)
        sl_price = entry_price - (sl_atr_multiple * atr_value)
        tp_prices[index] = tp_price
        sl_prices[index] = sl_price

        resolved_exit_price = np.nan
        resolved_exit_bar_index: int | None = None
        resolved_exit_reason: str | None = None

        for step in range(1, horizon + 1):
            future_index = index + step
            bar_high = high_prices[future_index]
            bar_low = low_prices[future_index]

            if not np.isfinite(bar_high) or not np.isfinite(bar_low):
                resolved_exit_price = np.nan
                resolved_exit_bar_index = None
                resolved_exit_reason = None
                break

            tp_hit = bar_high >= tp_price
            sl_hit = bar_low <= sl_price

            # Ambiguous intrabar touches are resolved in favor of SL first.
            # With OHLC data only, this avoids optimistic bias for long trades.
            if sl_hit and tp_hit:
                resolved_exit_price = sl_price
                resolved_exit_bar_index = future_index
                resolved_exit_reason = "sl"
                break
            if sl_hit:
                resolved_exit_price = sl_price
                resolved_exit_bar_index = future_index
                resolved_exit_reason = "sl"
                break
            if tp_hit:
                resolved_exit_price = tp_price
                resolved_exit_bar_index = future_index
                resolved_exit_reason = "tp"
                break
        else:
            resolved_exit_price = close_prices[timeout_index]
            resolved_exit_bar_index = timeout_index
            resolved_exit_reason = "timeout"

        if (
            resolved_exit_reason is None
            or resolved_exit_bar_index is None
            or not np.isfinite(resolved_exit_price)
        ):
            continue

        gross_return = (resolved_exit_price / entry_price) - 1.0
        net_return = gross_return - fee_rate - ((resolved_exit_price / entry_price) * fee_rate)

        exit_prices[index] = resolved_exit_price
        exit_bar_index[index] = float(resolved_exit_bar_index)
        bars_to_exit[index] = float(resolved_exit_bar_index - index)
        tp_hit_before_sl[index] = 1.0 if resolved_exit_reason == "tp" else 0.0
        trade_return_gross[index] = gross_return
        trade_return_net[index] = net_return
        realized_return_atr[index] = (resolved_exit_price - entry_price) / (atr_value + eps)
        exit_reason[index] = resolved_exit_reason

    return {
        "entry_price": entry_prices,
        "tp_price": tp_prices,
        "sl_price": sl_prices,
        "exit_price": exit_prices,
        "exit_bar_index": pd.array(exit_bar_index, dtype="Int64"),
        "bars_to_exit": pd.array(bars_to_exit, dtype="Int64"),
        "tp_hit_before_sl": tp_hit_before_sl,
        "trade_return_gross": trade_return_gross,
        "trade_return_net": trade_return_net,
        "realized_return_atr": realized_return_atr,
        "exit_reason": pd.array(exit_reason, dtype="string"),
    }
