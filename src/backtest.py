from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, Field, field_validator

try:
    from src.trade_execution import build_long_trade_outcomes
    from src.trade_chart_reporter import TradeChartReporter
    from src.time_utils import parse_config_timestamp
    from src.trainer import LightGBMTrainerV2, TrainerConfig
except ModuleNotFoundError:  # pragma: no cover
    from trade_execution import build_long_trade_outcomes
    from trade_chart_reporter import TradeChartReporter
    from time_utils import parse_config_timestamp
    from trainer import LightGBMTrainerV2, TrainerConfig


LOGGER = logging.getLogger(__name__)
SelectionMode = Literal["threshold", "top_k", "composite_rank"]
CompositeFormula = Literal["rank_sum", "probability_times_clipped_return"]
PortfolioMode = Literal["simple", "baseline"]
ANSI_RED = "\033[31m"
ANSI_GREEN = "\033[32m"
ANSI_RESET = "\033[0m"


class BacktestConfig(BaseModel):
    feature_data_path: Path = Field(default=Path("./data/features/features_1h.parquet"))
    model_dir: Path = Field(default=Path("./data/models/lgbm_tradeability"))
    primary_model_dir: Path | None = None
    secondary_model_dir: Path | None = None
    output_dir: Path = Field(default=Path("./data/backtests/lgbm_tradeability"))

    primary_target: str = Field(default="mfe_ge_1_5")
    secondary_target: str = Field(default="mfe_h_atr")
    direction: str = Field(default="long")
    training_mode: str | None = None
    enabled_setup_types: list[str] | None = None
    excluded_symbols: list[str] | None = None

    start_date: str | None = None
    end_date: str | None = None

    initial_balance: float = Field(default=100.0, gt=0.0)
    risk_per_trade: float = Field(default=0.01, gt=0.0)
    leverage: float = Field(default=3.0, gt=0.0)
    commission_rate: float = Field(default=0.0004, ge=0.0)
    fee_bps: float | None = Field(default=None, ge=0.0)
    slippage_rate: float = Field(default=0.0, ge=0.0)
    max_positions: int = Field(default=1, ge=1)
    max_concurrent_positions: int | None = Field(default=None, ge=1)
    one_position_per_symbol: bool = Field(default=True)
    cooldown_bars_after_exit: int = Field(default=0, ge=0)
    portfolio_mode: PortfolioMode = Field(default="simple")
    holding_period_bars: int = Field(default=8, ge=1)
    tp_atr_multiple: float = Field(default=1.5, gt=0.0)
    sl_atr_multiple: float = Field(default=1.0, gt=0.0)
    selection_mode: SelectionMode = Field(default="threshold")
    composite_formula: CompositeFormula = Field(default="rank_sum")
    top_k_per_timestamp: int = Field(default=1, ge=1)
    min_probability: float | None = Field(default=None)
    min_predicted_return: float | None = Field(default=None)
    entry_score_min: float | None = Field(default=0.50)
    primary_score_min: float | None = None
    secondary_score_min: float | None = None
    log_trade_events: bool = Field(default=True)
    generate_trade_reports: bool = Field(default=True)
    trade_report_lookback_bars: int = Field(default=1500, ge=50)

    @field_validator("slippage_rate")
    @classmethod
    def validate_slippage_rate(cls, value: float) -> float:
        if value != 0.0:
            raise ValueError(
                "Label-consistent triple-barrier backtest requires slippage_rate=0.0."
            )
        return value


@dataclass
class Position:
    symbol: str
    direction: str
    signal_timestamp: pd.Timestamp
    entry_timestamp: pd.Timestamp
    exit_bar_timestamp: pd.Timestamp
    exit_timestamp: pd.Timestamp
    entry_price: float
    exit_price: float
    take_profit_price: float
    quantity: float
    notional_entry: float
    stop_price: float
    stop_distance_abs: float
    risk_budget: float
    setup_type: str
    pred_primary: float
    pred_secondary: float
    selection_score: float
    balance_before: float
    exit_reason: str
    gross_return: float
    net_return: float
    holding_bars: int
    realized_return_atr: float


def load_config(config_path: str | Path) -> BacktestConfig:
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    return BacktestConfig.model_validate(raw)


def run_backtest(config_path: str | Path) -> dict:
    config = load_config(config_path)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    scored = _build_scored_frame(config)
    selection_diagnostics = _build_selection_diagnostics(scored, config)
    trades = _simulate_backtest(scored, config)
    trades = _attach_trade_reports(scored, trades, config)
    summary = _summarize_trades(trades, config, selection_diagnostics=selection_diagnostics)

    trades.to_csv(config.output_dir / "trades.csv", index=False)
    equity_curve = _build_equity_curve(trades, config)
    equity_curve.to_csv(config.output_dir / "equity_curve.csv", index=False)
    pd.DataFrame(summary.get("pnl_by_symbol", [])).to_csv(
        config.output_dir / "pnl_by_symbol.csv",
        index=False,
    )
    pd.DataFrame(summary.get("pnl_by_setup_type", [])).to_csv(
        config.output_dir / "pnl_by_setup_type.csv",
        index=False,
    )
    pd.DataFrame(selection_diagnostics.get("bucket_report", [])).to_csv(
        config.output_dir / "selection_buckets.csv",
        index=False,
    )
    (config.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(_render_backtest_summary(summary, config.output_dir))
    return summary


def _build_scored_frame(config: BacktestConfig) -> pd.DataFrame:
    df = pd.read_parquet(config.feature_data_path)
    if df.empty:
        raise ValueError(f"Feature dataset is empty: {config.feature_data_path}")

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    if config.start_date is not None:
        start_ts = parse_config_timestamp(config.start_date, end_of_day=False)
        df = df.loc[df["timestamp"] >= start_ts].copy()
    if config.end_date is not None:
        end_ts = parse_config_timestamp(config.end_date, end_of_day=True)
        df = df.loc[df["timestamp"] < end_ts].copy()
    df = _filter_excluded_symbols(df, excluded_symbols=config.excluded_symbols)

    primary_trainer = _load_target_trainer(
        config=config,
        target_name=config.primary_target,
        model_dir=_resolve_target_model_dir(config, "primary"),
    )
    secondary_trainer = _load_target_trainer(
        config=config,
        target_name=config.secondary_target,
        model_dir=_resolve_target_model_dir(config, "secondary"),
    )

    primary_training_mode = _resolve_inference_training_mode(config, primary_trainer)
    primary_enabled_setup_types = _resolve_inference_enabled_setup_types(config, primary_trainer)
    secondary_training_mode = _resolve_inference_training_mode(config, secondary_trainer)
    secondary_enabled_setup_types = _resolve_inference_enabled_setup_types(config, secondary_trainer)

    config.training_mode = (
        primary_training_mode
        if primary_training_mode == secondary_training_mode
        else f"mixed:{primary_training_mode}/{secondary_training_mode}"
    )
    config.enabled_setup_types = sorted(
        set(primary_enabled_setup_types) | set(secondary_enabled_setup_types)
    )

    required_features = set(primary_trainer.feature_columns_) | set(secondary_trainer.feature_columns_)
    missing_features = sorted(required_features - set(df.columns))
    if missing_features:
        raise ValueError(
            "Feature dataset does not match model artifacts. Missing columns: "
            f"{missing_features}. Rebuild ETL and retrain the models against the same feature set."
        )

    scored = df.copy()
    scored["pred_primary"] = np.nan
    scored["pred_secondary"] = np.nan

    primary_inference_df = (
        _filter_inference_candidate_rows(df, primary_enabled_setup_types)
        if primary_training_mode in {"candidate_only", "meta_labeling"}
        else df.copy()
    )
    primary_inference_df = _filter_supported_inference_rows(
        primary_inference_df,
        trainer=primary_trainer,
        target_name=config.primary_target,
    )
    secondary_inference_df = (
        _filter_inference_candidate_rows(df, secondary_enabled_setup_types)
        if secondary_training_mode in {"candidate_only", "meta_labeling"}
        else df.copy()
    )
    secondary_inference_df = _filter_supported_inference_rows(
        secondary_inference_df,
        trainer=secondary_trainer,
        target_name=config.secondary_target,
    )

    if not primary_inference_df.empty:
        primary_scored = primary_trainer.predict_frame(
            primary_inference_df,
            config.primary_target,
            prediction_col="pred_primary",
        )
        scored.loc[primary_scored.index, "pred_primary"] = primary_scored["pred_primary"].to_numpy()

    if not secondary_inference_df.empty:
        secondary_scored = secondary_trainer.predict_frame(
            secondary_inference_df,
            config.secondary_target,
            prediction_col="pred_secondary",
        )
        scored.loc[secondary_scored.index, "pred_secondary"] = secondary_scored["pred_secondary"].to_numpy()

    scored = _attach_execution_columns(scored, config)
    return _attach_selection_columns(scored, config)


def _attach_execution_columns(df: pd.DataFrame, config: BacktestConfig) -> pd.DataFrame:
    if "atr_14" not in df.columns:
        raise ValueError(
            "Feature dataset is missing 'atr_14'. Rebuild ETL so backtest can reproduce "
            "triple-barrier execution logic."
        )

    out = df.sort_values(["symbol", "timestamp"]).copy()
    out["entry_timestamp"] = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
    out["entry_price_raw"] = pd.NA
    out["exit_bar_timestamp"] = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
    out["exit_timestamp"] = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
    out["exit_price_raw"] = pd.NA
    out["exit_reason"] = pd.NA
    out["gross_return"] = pd.NA
    out["net_return"] = pd.NA
    out["holding_bars"] = pd.NA
    out["realized_return_atr"] = pd.NA
    out["stop_price_raw"] = pd.NA
    out["take_profit_price_raw"] = pd.NA
    out["stop_distance_abs"] = pd.NA

    fee_bps = _resolve_fee_bps(config)

    for _, group in out.groupby("symbol", sort=False):
        outcomes = build_long_trade_outcomes(
            open_prices=group["open"].to_numpy(dtype=float),
            high_prices=group["high"].to_numpy(dtype=float),
            low_prices=group["low"].to_numpy(dtype=float),
            close_prices=group["close"].to_numpy(dtype=float),
            atr_values=group["atr_14"].to_numpy(dtype=float),
            horizon=config.holding_period_bars,
            tp_atr_multiple=config.tp_atr_multiple,
            sl_atr_multiple=config.sl_atr_multiple,
            fee_bps=fee_bps,
            entry_mode="next_open",
        )

        entry_timestamp = group["timestamp"].shift(-1)
        exit_bar_index = pd.Series(outcomes["exit_bar_index"], index=group.index, dtype="Int64")
        exit_bar_timestamp = pd.Series(pd.NaT, index=group.index, dtype="datetime64[ns, UTC]")
        exit_timestamp = pd.Series(pd.NaT, index=group.index, dtype="datetime64[ns, UTC]")

        valid_exit_bar_index = exit_bar_index.dropna()
        if not valid_exit_bar_index.empty:
            exit_positions = valid_exit_bar_index.astype(int).to_numpy()
            exit_bar_timestamp.loc[valid_exit_bar_index.index] = (
                group["timestamp"].iloc[exit_positions].to_numpy()
            )
            if "close_time" in group.columns:
                exit_timestamp.loc[valid_exit_bar_index.index] = pd.to_datetime(
                    group["close_time"].iloc[exit_positions],
                    unit="ms",
                    utc=True,
                ).to_numpy()
            else:
                exit_timestamp.loc[valid_exit_bar_index.index] = (
                    group["timestamp"].iloc[exit_positions].to_numpy()
                )

        out.loc[group.index, "entry_timestamp"] = entry_timestamp.to_numpy()
        out.loc[group.index, "entry_price_raw"] = outcomes["entry_price"]
        out.loc[group.index, "exit_bar_timestamp"] = exit_bar_timestamp.to_numpy()
        out.loc[group.index, "exit_timestamp"] = exit_timestamp.to_numpy()
        out.loc[group.index, "exit_price_raw"] = outcomes["exit_price"]
        out.loc[group.index, "exit_reason"] = outcomes["exit_reason"]
        out.loc[group.index, "gross_return"] = outcomes["trade_return_gross"]
        out.loc[group.index, "net_return"] = outcomes["trade_return_net"]
        out.loc[group.index, "holding_bars"] = outcomes["bars_to_exit"]
        out.loc[group.index, "realized_return_atr"] = outcomes["realized_return_atr"]
        out.loc[group.index, "stop_distance_abs"] = config.sl_atr_multiple * group["atr_14"].to_numpy(dtype=float)
        out.loc[group.index, "stop_price_raw"] = (
            pd.to_numeric(pd.Series(outcomes["entry_price"], index=group.index), errors="coerce")
            - (config.sl_atr_multiple * group["atr_14"].to_numpy(dtype=float))
        )
        out.loc[group.index, "take_profit_price_raw"] = (
            pd.to_numeric(pd.Series(outcomes["entry_price"], index=group.index), errors="coerce")
            + (config.tp_atr_multiple * group["atr_14"].to_numpy(dtype=float))
        )

    return out


def _attach_selection_columns(df: pd.DataFrame, config: BacktestConfig) -> pd.DataFrame:
    out = df.copy()
    threshold_primary_min = _resolve_primary_score_min(config)
    threshold_secondary_min = config.secondary_score_min
    min_probability = _resolve_min_probability(config)
    min_predicted_return = _resolve_min_predicted_return(config)

    prediction_ready = out["pred_primary"].notna() & out["pred_secondary"].notna()
    execution_ready = (
        prediction_ready
        &
        out["entry_timestamp"].notna()
        & out["entry_price_raw"].notna()
        & out["exit_bar_timestamp"].notna()
        & out["exit_timestamp"].notna()
        & out["exit_price_raw"].notna()
        & out["exit_reason"].notna()
        & out["gross_return"].notna()
        & out["net_return"].notna()
        & out["holding_bars"].notna()
        & out["realized_return_atr"].notna()
    )

    out["selection_score"] = out["pred_primary"].astype(float)
    out["probability_rank"] = pd.NA
    out["predicted_return_rank"] = pd.NA
    out["clipped_predicted_return"] = pd.NA
    out["passes_threshold"] = (
        (out["pred_primary"] >= threshold_primary_min)
        & (
            True
            if threshold_secondary_min is None
            else out["pred_secondary"] >= float(threshold_secondary_min)
        )
    )
    out["passes_min_probability"] = out["pred_primary"] >= min_probability
    out["passes_min_predicted_return"] = (
        True
        if min_predicted_return is None
        else out["pred_secondary"] >= min_predicted_return
    )
    out["selection_floor_pass"] = (
        out["passes_min_probability"].astype(bool) & out["passes_min_predicted_return"].astype(bool)
    )
    out["candidate_filter_pass"] = (
        out["is_candidate"].astype(bool) if "is_candidate" in out.columns else True
    )

    if config.selection_mode == "composite_rank":
        if config.composite_formula == "rank_sum":
            out["probability_rank"] = out.groupby("timestamp")["pred_primary"].rank(
                method="average",
                pct=True,
            )
            out["predicted_return_rank"] = out.groupby("timestamp")["pred_secondary"].rank(
                method="average",
                pct=True,
            )
            out["selection_score"] = (
                out["probability_rank"].astype(float) + out["predicted_return_rank"].astype(float)
            )
        else:
            clip_floor = min_predicted_return if min_predicted_return is not None else 0.0
            out["clipped_predicted_return"] = out["pred_secondary"].clip(lower=clip_floor)
            out["selection_score"] = (
                out["pred_primary"].astype(float) * out["clipped_predicted_return"].astype(float)
            )

    out["selection_eligible"] = (
        execution_ready
        & out["candidate_filter_pass"].astype(bool)
        & (
            out["passes_threshold"].astype(bool)
            if config.selection_mode == "threshold"
            else out["selection_floor_pass"].astype(bool)
        )
    )
    return out


def _simulate_backtest(scored: pd.DataFrame, config: BacktestConfig) -> pd.DataFrame:
    if config.direction != "long":
        raise ValueError("Current backtester supports only direction='long'")

    balance = float(config.initial_balance)
    open_positions: list[Position] = []
    trade_rows: list[dict] = []
    last_exit_bar_index: dict[str, int] = {}
    unique_timestamps = list(sorted(pd.unique(scored["timestamp"])))

    for current_bar_index, current_ts in enumerate(unique_timestamps):
        next_open_positions: list[Position] = []
        for position in open_positions:
            if position.exit_bar_timestamp <= current_ts:
                trade_row, balance = _close_position(position, balance, config)
                trade_rows.append(trade_row)
                last_exit_bar_index[position.symbol] = current_bar_index
                _log_trade_event("EXIT", trade_row, config)
            else:
                next_open_positions.append(position)
        open_positions = next_open_positions

        available_slots = _resolve_max_concurrent_positions(config) - len(open_positions)
        if available_slots <= 0:
            continue

        current_rows = scored.loc[scored["timestamp"] == current_ts].copy()
        if current_rows.empty:
            continue

        open_symbols = {position.symbol for position in open_positions}
        if config.one_position_per_symbol:
            current_rows = current_rows.loc[~current_rows["symbol"].isin(open_symbols)].copy()
        if config.portfolio_mode == "baseline" and config.cooldown_bars_after_exit > 0:
            current_rows = current_rows.loc[
                current_rows["symbol"].map(
                    lambda symbol: _is_symbol_out_of_cooldown(
                        symbol=str(symbol),
                        current_bar_index=current_bar_index,
                        last_exit_bar_index=last_exit_bar_index,
                        cooldown_bars_after_exit=config.cooldown_bars_after_exit,
                    )
                )
            ].copy()
        current_rows = current_rows.loc[current_rows["selection_eligible"].astype(bool)].copy()
        if current_rows.empty:
            continue

        current_rows = _rank_selection_rows(current_rows, config)
        selection_limit = _resolve_selection_limit(config, available_slots)

        for _, row in current_rows.head(selection_limit).iterrows():
            sizing = _resolve_position_sizing(row, balance, config)
            if sizing is None:
                continue

            entry_price = float(row["entry_price_raw"])
            exit_price = float(row["exit_price_raw"])

            open_positions.append(
                Position(
                    symbol=str(row["symbol"]),
                    direction=config.direction,
                    signal_timestamp=pd.Timestamp(row["timestamp"]),
                    entry_timestamp=pd.Timestamp(row["entry_timestamp"]),
                    exit_bar_timestamp=pd.Timestamp(row["exit_bar_timestamp"]),
                    exit_timestamp=pd.Timestamp(row["exit_timestamp"]),
                    entry_price=entry_price,
                    exit_price=exit_price,
                    take_profit_price=float(row["take_profit_price_raw"]),
                    quantity=sizing["quantity"],
                    notional_entry=sizing["notional_entry"],
                    stop_price=sizing["stop_price"],
                    stop_distance_abs=sizing["stop_distance_abs"],
                    risk_budget=sizing["risk_budget"],
                    setup_type=str(row["setup_type"]) if "setup_type" in row else "none",
                    pred_primary=float(row["pred_primary"]),
                    pred_secondary=float(row["pred_secondary"]),
                    selection_score=float(row["selection_score"]),
                    balance_before=balance,
                    exit_reason=str(row["exit_reason"]),
                    gross_return=float(row["gross_return"]),
                    net_return=float(row["net_return"]),
                    holding_bars=int(row["holding_bars"]),
                    realized_return_atr=float(row["realized_return_atr"]),
                )
            )
            _log_trade_event(
                "ENTRY",
                {
                    "signal_timestamp": pd.Timestamp(row["timestamp"]).isoformat(),
                    "entry_timestamp": pd.Timestamp(row["entry_timestamp"]).isoformat(),
                    "exit_bar_timestamp": pd.Timestamp(row["exit_bar_timestamp"]).isoformat(),
                    "symbol": str(row["symbol"]),
                    "direction": config.direction,
                    "pred_primary": float(row["pred_primary"]),
                    "pred_secondary": float(row["pred_secondary"]),
                    "atr_14": float(row["atr_14"]),
                    "expected_move_pct": float(row["pred_secondary"])
                    * (float(row["atr_14"]) / max(entry_price, 1e-12))
                    * 100.0,
                    "selection_score": float(row["selection_score"]),
                    "setup_type": str(row["setup_type"]) if "setup_type" in row else "none",
                    "entry_price": entry_price,
                    "quantity": sizing["quantity"],
                    "stop_price": sizing["stop_price"],
                    "take_profit_price": float(row["take_profit_price_raw"]),
                    "stop_distance_abs": sizing["stop_distance_abs"],
                    "selection_mode": config.selection_mode,
                    "portfolio_mode": config.portfolio_mode,
                    "composite_formula": config.composite_formula,
                    "primary_score_min": _resolve_primary_score_min(config),
                    "secondary_score_min": config.secondary_score_min,
                    "min_probability": _resolve_min_probability(config),
                    "min_predicted_return": _resolve_min_predicted_return(config),
                    "top_k_per_timestamp": int(config.top_k_per_timestamp),
                    "risk_per_trade": float(config.risk_per_trade),
                    "leverage": float(config.leverage),
                    "balance_before": balance,
                },
                config,
            )

    for position in open_positions:
        trade_row, balance = _close_position(position, balance, config)
        trade_rows.append(trade_row)

    if not trade_rows:
        return pd.DataFrame(
            columns=[
                "signal_timestamp",
                "entry_timestamp",
                "exit_bar_timestamp",
                "exit_timestamp",
                "symbol",
                "direction",
                "pred_primary",
                "pred_secondary",
                "setup_type",
                "take_profit_price",
                "exit_reason",
                "gross_return",
                "net_return",
                "holding_bars",
                "realized_return_atr",
                "pnl",
                "balance_after",
                "report_path",
            ]
        )

    return pd.DataFrame(trade_rows).sort_values(["entry_timestamp", "symbol"]).reset_index(drop=True)


def _close_position(position: Position, balance: float, config: BacktestConfig) -> tuple[dict, float]:
    fee_rate = _resolve_fee_rate(config)
    gross_pnl = position.gross_return * position.notional_entry
    fees = (position.gross_return - position.net_return) * position.notional_entry
    net_pnl = position.net_return * position.notional_entry
    balance_after = balance + net_pnl

    trade_row = {
        "signal_timestamp": position.signal_timestamp.isoformat(),
        "entry_timestamp": position.entry_timestamp.isoformat(),
        "exit_bar_timestamp": position.exit_bar_timestamp.isoformat(),
        "exit_timestamp": position.exit_timestamp.isoformat(),
        "symbol": position.symbol,
        "direction": position.direction,
        "primary_target": config.primary_target,
        "secondary_target": config.secondary_target,
        "portfolio_mode": config.portfolio_mode,
        "max_concurrent_positions": int(_resolve_max_concurrent_positions(config)),
        "one_position_per_symbol": bool(config.one_position_per_symbol),
        "cooldown_bars_after_exit": int(config.cooldown_bars_after_exit),
        "selection_mode": config.selection_mode,
        "composite_formula": config.composite_formula,
        "top_k_per_timestamp": int(config.top_k_per_timestamp),
        "primary_score_min": float(_resolve_primary_score_min(config)),
        "secondary_score_min": (
            float(config.secondary_score_min) if config.secondary_score_min is not None else None
        ),
        "min_probability": float(_resolve_min_probability(config)),
        "min_predicted_return": (
            float(_resolve_min_predicted_return(config))
            if _resolve_min_predicted_return(config) is not None
            else None
        ),
        "holding_period_bars": int(config.holding_period_bars),
        "tp_atr_multiple": float(config.tp_atr_multiple),
        "sl_atr_multiple": float(config.sl_atr_multiple),
        "risk_per_trade": float(config.risk_per_trade),
        "leverage": float(config.leverage),
        "commission_rate": float(fee_rate),
        "fee_bps": float(_resolve_fee_bps(config)),
        "slippage_rate": float(config.slippage_rate),
        "pred_primary": position.pred_primary,
        "pred_secondary": position.pred_secondary,
        "selection_score": position.selection_score,
        "entry_price": position.entry_price,
        "exit_price": position.exit_price,
        "take_profit_price": position.take_profit_price,
        "stop_price": position.stop_price,
        "stop_distance_abs": position.stop_distance_abs,
        "exit_reason": position.exit_reason,
        "gross_return": position.gross_return,
        "net_return": position.net_return,
        "holding_bars": position.holding_bars,
        "realized_return_atr": position.realized_return_atr,
        "quantity": position.quantity,
        "risk_budget": position.risk_budget,
        "gross_pnl": gross_pnl,
        "fees": fees,
        "pnl": net_pnl,
        "pnl_pct": position.net_return,
        "setup_type": position.setup_type,
        "balance_before": position.balance_before,
        "balance_after": balance_after,
        "report_path": None,
    }
    return trade_row, balance_after


def _attach_trade_reports(
    scored: pd.DataFrame,
    trades: pd.DataFrame,
    config: BacktestConfig,
) -> pd.DataFrame:
    if trades.empty:
        out = trades.copy()
        if "report_path" not in out.columns:
            out["report_path"] = pd.Series(dtype="string")
        return out

    out = trades.copy()
    if not config.generate_trade_reports:
        out["report_path"] = pd.NA
        return out

    reporter = TradeChartReporter(
        config.output_dir / "trade_reports",
        lookback_bars=int(config.trade_report_lookback_bars),
        overwrite=True,
    )

    report_paths: list[str] = []
    for report_index, trade_row in enumerate(out.to_dict("records"), start=1):
        symbol_slice = reporter.build_symbol_slice(
            scored,
            symbol=str(trade_row["symbol"]),
            end_timestamp=trade_row.get("exit_bar_timestamp") or trade_row["exit_timestamp"],
        )
        if symbol_slice.empty:
            report_paths.append("")
            continue
        report_path = reporter.write_trade_report(
            symbol_slice,
            trade_row,
            report_index=report_index,
        )
        report_paths.append(str(report_path))

    out["report_path"] = report_paths
    return out


def _summarize_trades(
    trades: pd.DataFrame,
    config: BacktestConfig,
    selection_diagnostics: dict | None = None,
) -> dict:
    if trades.empty:
        return {
            "backtest_period": _resolve_backtest_period(trades, config),
            "initial_balance": float(config.initial_balance),
            "final_balance": float(config.initial_balance),
            "total_return_pct": 0.0,
            "trade_count": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "avg_trade_pnl": 0.0,
            "avg_trade_return": 0.0,
            "expectancy_pnl": 0.0,
            "expectancy_return": 0.0,
            "max_drawdown_pct": 0.0,
            "equity_curve_summary": _empty_equity_curve_summary(config),
            "long": {"trades": 0, "wins": 0, "losses": 0},
            "short": {"trades": 0, "wins": 0, "losses": 0},
            "pnl_by_symbol": [],
            "pnl_by_setup_type": [],
            "monthly_summary": [],
            "selection": _selection_summary(config),
            "selection_diagnostics": selection_diagnostics or {},
        }

    wins = int((trades["pnl"] > 0).sum())
    losses = int((trades["pnl"] <= 0).sum())

    def side_stats(direction: str) -> dict:
        side = trades.loc[trades["direction"] == direction]
        return {
            "trades": int(len(side)),
            "wins": int((side["pnl"] > 0).sum()),
            "losses": int((side["pnl"] <= 0).sum()),
        }

    final_balance = float(trades.iloc[-1]["balance_after"])
    avg_trade_pnl = float(trades["pnl"].mean())
    avg_trade_return = float(trades["pnl_pct"].mean())
    avg_win_pnl = float(trades.loc[trades["pnl"] > 0, "pnl"].mean()) if wins > 0 else 0.0
    avg_loss_pnl = float(trades.loc[trades["pnl"] <= 0, "pnl"].mean()) if losses > 0 else 0.0
    avg_win_return = (
        float(trades.loc[trades["pnl"] > 0, "pnl_pct"].mean()) if wins > 0 else 0.0
    )
    avg_loss_return = (
        float(trades.loc[trades["pnl"] <= 0, "pnl_pct"].mean()) if losses > 0 else 0.0
    )
    win_rate = wins / max(len(trades), 1)
    equity_curve = _build_equity_curve(trades, config)
    return {
        "backtest_period": _resolve_backtest_period(trades, config),
        "initial_balance": float(config.initial_balance),
        "final_balance": final_balance,
        "total_return_pct": ((final_balance / float(config.initial_balance)) - 1.0) * 100.0,
        "trade_count": int(len(trades)),
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "avg_trade_pnl": avg_trade_pnl,
        "avg_trade_return": avg_trade_return,
        "expectancy_pnl": (win_rate * avg_win_pnl) + ((1.0 - win_rate) * avg_loss_pnl),
        "expectancy_return": (win_rate * avg_win_return) + ((1.0 - win_rate) * avg_loss_return),
        "max_drawdown_pct": float(equity_curve["drawdown_pct"].max()) if not equity_curve.empty else 0.0,
        "equity_curve_summary": _summarize_equity_curve(equity_curve, config),
        "long": side_stats("long"),
        "short": side_stats("short"),
        "pnl_by_symbol": _summarize_group_pnl(trades, "symbol"),
        "pnl_by_setup_type": _summarize_group_pnl(trades, "setup_type"),
        "monthly_summary": _summarize_monthly_pnl(trades),
        "selection": _selection_summary(config),
        "selection_diagnostics": selection_diagnostics or {},
    }


def _log_trade_event(event_type: str, payload: dict, config: BacktestConfig) -> None:
    if not config.log_trade_events:
        return

    if event_type == "ENTRY":
        LOGGER.info(
            "%s 🚀 %s %s | setup=%s | p=%.4f | r=%.4f ATR (%.2f%%) | sel=%.4f | top_k=%s | qty=%.6f | stop=%.6f | entry=%.6f | balance=%.6f",
            _format_log_timestamp(payload["entry_timestamp"], include_tz=False),
            str(payload["direction"]).upper(),
            payload["symbol"],
            payload["setup_type"],
            payload["pred_primary"],
            payload["pred_secondary"],
            payload["expected_move_pct"],
            payload["selection_score"],
            payload["top_k_per_timestamp"],
            payload["quantity"],
            payload["stop_price"],
            payload["entry_price"],
            payload["balance_before"],
        )
        return

    result_tag = "✅" if payload["pnl"] > 0 else "❌"
    LOGGER.info(
        "%s %s %s %s | reason=%s | pnl=%s | fees=%.6f | balance=%.6f",
        _format_log_timestamp(payload["exit_timestamp"], include_tz=False),
        result_tag,
        str(payload["direction"]).upper(),
        payload["symbol"],
        payload["exit_reason"],
        _format_colored_pnl(payload["pnl"]),
        payload["fees"],
        payload["balance_after"],
    )


def _resolve_primary_score_min(config: BacktestConfig) -> float:
    if config.primary_score_min is not None:
        return float(config.primary_score_min)
    if config.entry_score_min is not None:
        return float(config.entry_score_min)
    return 0.50


def _resolve_min_probability(config: BacktestConfig) -> float:
    if config.min_probability is not None:
        return float(config.min_probability)
    return _resolve_primary_score_min(config)


def _resolve_min_predicted_return(config: BacktestConfig) -> float | None:
    if config.min_predicted_return is not None:
        return float(config.min_predicted_return)
    if config.secondary_score_min is not None:
        return float(config.secondary_score_min)
    return None


def _resolve_fee_bps(config: BacktestConfig) -> float:
    if config.fee_bps is not None:
        return float(config.fee_bps)
    return float(config.commission_rate) * 10_000.0


def _resolve_fee_rate(config: BacktestConfig) -> float:
    return _resolve_fee_bps(config) / 10_000.0


def _resolve_max_concurrent_positions(config: BacktestConfig) -> int:
    if config.max_concurrent_positions is not None:
        return int(config.max_concurrent_positions)
    return int(config.max_positions)


def _rank_selection_rows(rows: pd.DataFrame, config: BacktestConfig) -> pd.DataFrame:
    if config.selection_mode == "threshold":
        return rows.sort_values(
            ["pred_primary", "pred_secondary", "symbol"],
            ascending=[False, False, True],
        )

    if config.selection_mode == "top_k":
        return rows.sort_values(
            ["pred_primary", "pred_secondary", "symbol"],
            ascending=[False, False, True],
        )

    return rows.sort_values(
        ["selection_score", "pred_primary", "pred_secondary", "symbol"],
        ascending=[False, False, False, True],
    )


def _resolve_selection_limit(config: BacktestConfig, available_slots: int) -> int:
    if config.portfolio_mode == "baseline":
        return min(available_slots, int(config.top_k_per_timestamp))
    return available_slots if config.selection_mode == "threshold" else min(
        available_slots,
        int(config.top_k_per_timestamp),
    )


def _is_symbol_out_of_cooldown(
    *,
    symbol: str,
    current_bar_index: int,
    last_exit_bar_index: dict[str, int],
    cooldown_bars_after_exit: int,
) -> bool:
    if symbol not in last_exit_bar_index:
        return True
    # cooldown_bars_after_exit counts full signal bars to skip after the exit bar.
    return current_bar_index > (last_exit_bar_index[symbol] + cooldown_bars_after_exit)


def _resolve_position_sizing(
    row: pd.Series,
    balance: float,
    config: BacktestConfig,
) -> dict | None:
    entry_price = float(row["entry_price_raw"])
    if not np.isfinite(entry_price) or entry_price <= 0.0:
        return None

    risk_budget = balance * config.risk_per_trade
    if risk_budget <= 0.0:
        return None

    if config.portfolio_mode == "baseline":
        stop_distance_abs = float(row["stop_distance_abs"])
        if not np.isfinite(stop_distance_abs) or stop_distance_abs <= 0.0:
            return None
        max_notional = (balance * config.leverage) / max(_resolve_max_concurrent_positions(config), 1)
        quantity_from_risk = risk_budget / stop_distance_abs
        quantity_from_leverage = max_notional / entry_price
        quantity = min(quantity_from_risk, quantity_from_leverage)
        notional_entry = quantity * entry_price
        stop_price = entry_price - stop_distance_abs
    else:
        notional_entry = risk_budget * config.leverage
        quantity = notional_entry / entry_price
        stop_distance_abs = float(row["stop_distance_abs"]) if pd.notna(row["stop_distance_abs"]) else 0.0
        stop_price = entry_price - stop_distance_abs if stop_distance_abs > 0.0 else entry_price

    if not np.isfinite(quantity) or quantity <= 0.0:
        return None

    return {
        "quantity": float(quantity),
        "notional_entry": float(notional_entry),
        "stop_price": float(stop_price),
        "stop_distance_abs": float(stop_distance_abs),
        "risk_budget": float(risk_budget),
    }


def _selection_summary(config: BacktestConfig) -> dict:
    return {
        "training_mode": config.training_mode,
        "enabled_setup_types": config.enabled_setup_types,
        "excluded_symbols": _resolved_excluded_symbols(config.excluded_symbols),
        "portfolio_mode": config.portfolio_mode,
        "max_concurrent_positions": int(_resolve_max_concurrent_positions(config)),
        "one_position_per_symbol": bool(config.one_position_per_symbol),
        "cooldown_bars_after_exit": int(config.cooldown_bars_after_exit),
        "selection_mode": config.selection_mode,
        "composite_formula": config.composite_formula,
        "top_k_per_timestamp": int(config.top_k_per_timestamp),
        "primary_score_min": float(_resolve_primary_score_min(config)),
        "secondary_score_min": (
            float(config.secondary_score_min) if config.secondary_score_min is not None else None
        ),
        "min_probability": float(_resolve_min_probability(config)),
        "min_predicted_return": (
            float(_resolve_min_predicted_return(config))
            if _resolve_min_predicted_return(config) is not None
            else None
        ),
    }


def _build_selection_diagnostics(scored: pd.DataFrame, config: BacktestConfig) -> dict:
    if scored.empty or "selection_score" not in scored.columns:
        return {
            "eligible_rows": 0,
            "candidate_rows": 0,
            "score_percentiles": {},
            "bucket_report": [],
            "monotonicity": {},
        }

    eligible = scored.loc[scored["selection_eligible"].astype(bool)].copy()
    if eligible.empty:
        return {
            "eligible_rows": 0,
            "candidate_rows": int(scored["candidate_filter_pass"].astype(bool).sum())
            if "candidate_filter_pass" in scored.columns
            else 0,
            "score_percentiles": {},
            "bucket_report": [],
            "monotonicity": {},
        }

    eligible["selection_score"] = eligible["selection_score"].astype(float)
    eligible["net_return"] = eligible["net_return"].astype(float)
    eligible["is_win"] = (eligible["net_return"] > 0.0).astype(float)

    quantiles = eligible["selection_score"].quantile([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    score_percentiles = {
        str(int(q * 100)): float(value)
        for q, value in quantiles.items()
    }

    bucket_count = min(10, int(eligible["selection_score"].nunique()))
    bucket_report: list[dict] = []
    monotonicity: dict = {}

    if bucket_count >= 2:
        ranked = eligible["selection_score"].rank(method="first")
        eligible["score_bucket"] = pd.qcut(
            ranked,
            q=bucket_count,
            labels=[f"q{i}" for i in range(1, bucket_count + 1)],
            duplicates="drop",
        )

        bucket_table = (
            eligible.groupby("score_bucket", observed=False)
            .agg(
                rows=("selection_score", "size"),
                score_min=("selection_score", "min"),
                score_max=("selection_score", "max"),
                selection_score_mean=("selection_score", "mean"),
                realized_net_return_mean=("net_return", "mean"),
                realized_gross_return_mean=("gross_return", "mean"),
                hit_rate=("is_win", "mean"),
            )
            .reset_index()
        )
        bucket_table["score_bucket"] = bucket_table["score_bucket"].astype(str)
        bucket_report = bucket_table.to_dict(orient="records")

        net_values = bucket_table["realized_net_return_mean"].tolist()
        hit_values = bucket_table["hit_rate"].tolist()
        monotonicity = {
            "bucket_count": int(len(bucket_table)),
            "net_return_non_decreasing": all(
                right >= left for left, right in zip(net_values, net_values[1:])
            ),
            "hit_rate_non_decreasing": all(
                right >= left for left, right in zip(hit_values, hit_values[1:])
            ),
            "score_net_return_spearman": _safe_spearman(
                eligible["selection_score"],
                eligible["net_return"],
            ),
            "score_hit_rate_spearman": _safe_spearman(
                eligible["selection_score"],
                eligible["is_win"],
            ),
        }

    return {
        "eligible_rows": int(len(eligible)),
        "candidate_rows": int(scored["candidate_filter_pass"].astype(bool).sum())
        if "candidate_filter_pass" in scored.columns
        else 0,
        "score_percentiles": score_percentiles,
        "bucket_report": bucket_report,
        "monotonicity": monotonicity,
    }


def _resolve_inference_training_mode(
    config: BacktestConfig,
    trainer: LightGBMTrainerV2,
) -> str:
    if config.training_mode is not None and not str(config.training_mode).startswith("mixed:"):
        return config.training_mode
    return trainer._resolved_training_mode()


def _resolve_inference_enabled_setup_types(
    config: BacktestConfig,
    trainer: LightGBMTrainerV2,
) -> list[str]:
    if config.enabled_setup_types is not None:
        return [item.strip().lower() for item in config.enabled_setup_types if item.strip()]
    return trainer._resolved_setup_types()


def _filter_inference_candidate_rows(
    df: pd.DataFrame,
    enabled_setup_types: list[str],
) -> pd.DataFrame:
    setup_to_column = {
        "breakout": "candidate_breakout",
        "pullback": "candidate_pullback",
        "squeeze": "candidate_squeeze",
    }
    missing_columns = [
        setup_to_column[setup_type]
        for setup_type in enabled_setup_types
        if setup_to_column[setup_type] not in df.columns
    ]
    if missing_columns:
        raise ValueError(
            "Feature dataset is missing candidate setup columns required for candidate-only inference: "
            f"{missing_columns}"
        )

    mask = pd.Series(False, index=df.index, dtype=bool)
    for setup_type in enabled_setup_types:
        mask = mask | df[setup_to_column[setup_type]].astype(bool)
    return df.loc[mask].copy()


def _resolved_excluded_symbols(excluded_symbols: list[str] | None) -> list[str]:
    raw = excluded_symbols or []
    return sorted({item.strip().upper() for item in raw if item.strip()})


def _filter_excluded_symbols(
    df: pd.DataFrame,
    *,
    excluded_symbols: list[str] | None,
    symbol_col: str = "symbol",
) -> pd.DataFrame:
    resolved = _resolved_excluded_symbols(excluded_symbols)
    if not resolved or symbol_col not in df.columns:
        return df

    mask = ~df[symbol_col].astype(str).str.upper().isin(resolved)
    filtered = df.loc[mask].copy()
    if filtered.empty:
        raise ValueError(f"Backtest frame is empty after excluded_symbols filtering: {resolved}")
    return filtered


def _filter_supported_inference_rows(
    df: pd.DataFrame,
    *,
    trainer: LightGBMTrainerV2,
    target_name: str,
) -> pd.DataFrame:
    if df.empty or not trainer.config.include_symbol_id:
        return df

    symbol_col = trainer.config.symbol_col
    if symbol_col not in df.columns or not trainer.symbol_mapping_:
        return df

    supported_symbols = set(trainer.symbol_mapping_)
    mask = df[symbol_col].astype(str).isin(supported_symbols)
    if mask.all():
        return df

    unknown_symbols = sorted(df.loc[~mask, symbol_col].astype(str).unique().tolist())
    skipped_rows = int((~mask).sum())
    LOGGER.warning(
        "Skipping %s rows for target=%s with unseen symbols: %s",
        skipped_rows,
        target_name,
        unknown_symbols,
    )
    return df.loc[mask].copy()


def _resolve_target_model_dir(config: BacktestConfig, target_role: str) -> Path:
    if target_role == "primary" and config.primary_model_dir is not None:
        return Path(config.primary_model_dir)
    if target_role == "secondary" and config.secondary_model_dir is not None:
        return Path(config.secondary_model_dir)
    return Path(config.model_dir)


def _load_target_trainer(
    *,
    config: BacktestConfig,
    target_name: str,
    model_dir: Path,
) -> LightGBMTrainerV2:
    trainer = LightGBMTrainerV2(
        TrainerConfig(
            dataset_path=config.feature_data_path,
            output_dir=model_dir,
        )
    )
    trainer.load_target(target_name)
    return trainer


def _build_equity_curve(trades: pd.DataFrame, config: BacktestConfig) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(
            [
                {
                    "timestamp": pd.NaT,
                    "balance": float(config.initial_balance),
                    "running_peak": float(config.initial_balance),
                    "drawdown_pct": 0.0,
                }
            ]
        )

    curve = trades[["exit_timestamp", "balance_after"]].copy()
    curve["timestamp"] = pd.to_datetime(curve["exit_timestamp"], utc=True)
    curve = curve.rename(columns={"balance_after": "balance"})
    curve = curve.sort_values("timestamp").reset_index(drop=True)
    curve["running_peak"] = curve["balance"].cummax()
    curve["drawdown_pct"] = ((curve["running_peak"] - curve["balance"]) / curve["running_peak"]) * 100.0
    return curve[["timestamp", "balance", "running_peak", "drawdown_pct"]]


def _summarize_equity_curve(equity_curve: pd.DataFrame, config: BacktestConfig) -> dict:
    if equity_curve.empty or equity_curve["timestamp"].isna().all():
        return _empty_equity_curve_summary(config)

    return {
        "points": int(len(equity_curve)),
        "start_balance": float(config.initial_balance),
        "end_balance": float(equity_curve.iloc[-1]["balance"]),
        "peak_balance": float(equity_curve["running_peak"].max()),
        "max_drawdown_pct": float(equity_curve["drawdown_pct"].max()),
    }


def _empty_equity_curve_summary(config: BacktestConfig) -> dict:
    return {
        "points": 0,
        "start_balance": float(config.initial_balance),
        "end_balance": float(config.initial_balance),
        "peak_balance": float(config.initial_balance),
        "max_drawdown_pct": 0.0,
    }


def _summarize_group_pnl(trades: pd.DataFrame, group_col: str) -> list[dict]:
    if group_col not in trades.columns or trades.empty:
        return []

    grouped = (
        trades.groupby(group_col, dropna=False, observed=False)
        .agg(
            trades=("pnl", "size"),
            pnl=("pnl", "sum"),
            avg_trade_pnl=("pnl", "mean"),
            win_rate=("pnl", lambda values: float((values > 0).mean())),
        )
        .reset_index()
    )
    grouped[group_col] = grouped[group_col].astype(str)
    return grouped.rename(columns={group_col: "group"}).to_dict(orient="records")


def _resolve_backtest_period(trades: pd.DataFrame, config: BacktestConfig) -> dict:
    start = config.start_date
    end = config.end_date

    if start is None and not trades.empty and "timestamp" in trades.columns:
        start = str(pd.to_datetime(trades["timestamp"], utc=True).min().date())
    if end is None and not trades.empty and "exit_timestamp" in trades.columns:
        end = str(pd.to_datetime(trades["exit_timestamp"], utc=True).max().date())

    return {
        "start": start,
        "end": end,
    }


def _summarize_monthly_pnl(trades: pd.DataFrame) -> list[dict]:
    if trades.empty or "exit_timestamp" not in trades.columns:
        return []

    monthly = trades.copy()
    monthly["exit_timestamp"] = pd.to_datetime(monthly["exit_timestamp"], utc=True)
    monthly["month"] = monthly["exit_timestamp"].dt.strftime("%Y-%m")

    grouped = (
        monthly.groupby("month", observed=False)
        .agg(
            trade_count=("pnl", "size"),
            wins=("pnl", lambda values: int((values > 0).sum())),
            losses=("pnl", lambda values: int((values <= 0).sum())),
            pnl=("pnl", "sum"),
        )
        .reset_index()
        .sort_values("month")
    )
    return grouped.to_dict(orient="records")


def _format_backtest_summary(summary: dict) -> str:
    lines = [
        "╔════════════════════════════════════════════════════════════════╗",
        "║                    📊 BACKTEST SUMMARY                         ║",
        "╚════════════════════════════════════════════════════════════════╝",
        "",
        "📈 OVERALL PERFORMANCE",
        f"   ├─ Initial Balance:   {summary['initial_balance']:.2f} USDT",
        f"   ├─ Final Balance:     {summary['final_balance']:.2f} USDT",
        f"   ├─ Total Return:      {_format_signed_pct(summary['total_return_pct'])} {'📈' if summary['total_return_pct'] >= 0 else '📉'}",
        f"   ├─ Max Drawdown:      -{summary['max_drawdown_pct']:.2f}% 📉",
        f"   └─ Trade Count:       {summary['trade_count']}",
        "",
        "🎯 TRADING STATISTICS",
        f"   ├─ Win Rate:          {summary['win_rate'] * 100:.1f}% ({summary['wins']}/{summary['trade_count']}) {'⚖️' if 0.45 <= summary['win_rate'] <= 0.55 else ''}".rstrip(),
        f"   ├─ Avg Trade PnL:     {_format_signed_number(summary['avg_trade_pnl'])} USDT",
        f"   ├─ Avg Trade Return:  {_format_signed_pct(summary['avg_trade_return'] * 100.0)}",
        f"   └─ Expectancy:        {_format_signed_number(summary['expectancy_pnl'])} USDT/trade",
        "",
        "📊 PERFORMANCE BY SYMBOL",
    ]

    pnl_by_symbol = summary.get("pnl_by_symbol", [])
    for index, row in enumerate(sorted(pnl_by_symbol, key=lambda item: item["pnl"], reverse=True)):
        branch = "└─" if index == len(pnl_by_symbol) - 1 else "├─"
        lines.append(
            f"   {branch} {row['group']:<10} │ {_format_rate_bar(row['win_rate'], width=20)} {row['win_rate'] * 100:>5.1f}% │ "
            f"{_format_signed_number(row['pnl'], digits=3):>10} USDT │ {row['trades']:>2} trades {_result_icon(row['pnl'])}"
        )

    lines.extend(
        [
            "",
            "🎯 PERFORMANCE BY SETUP TYPE",
        ]
    )
    pnl_by_setup_type = summary.get("pnl_by_setup_type", [])
    for index, row in enumerate(sorted(pnl_by_setup_type, key=lambda item: item["pnl"], reverse=True)):
        branch = "└─" if index == len(pnl_by_setup_type) - 1 else "├─"
        lines.append(
            f"   {branch} {row['group']:<10} │ {_format_rate_bar(row['win_rate'], width=14)} {row['win_rate'] * 100:>5.1f}% │ "
            f"{_format_signed_number(row['pnl'], digits=3):>10} USDT │ {row['trades']:>2} trades"
        )

    lines.extend(
        [
            "",
            "🔍 SELECTION DIAGNOSTICS (Score Buckets)",
            "   Score Range     Win Rate           Net Return     Trades",
            "   ─────────────────────────────────────────────────────────",
        ]
    )

    bucket_report = summary.get("selection_diagnostics", {}).get("bucket_report", [])
    best_bucket = None
    if bucket_report:
        best_bucket = max(bucket_report, key=lambda item: item["realized_net_return_mean"])
    for row in bucket_report:
        best_tag = " ⭐ BEST" if best_bucket is row else ""
        lines.append(
            f"   {row['score_min']:.3f}-{row['score_max']:.3f}     "
            f"{_format_rate_bar(row['hit_rate'], width=10)} {row['hit_rate'] * 100:>4.0f}%   "
            f"{_format_signed_pct(row['realized_net_return_mean'] * 100.0):>7}  │ {row['rows']:>3}{best_tag}"
        )

    selection = summary.get("selection", {})
    lines.extend(
        [
            "",
            "📌 CONFIGURATION",
            f"   ├─ Portfolio Mode:     {selection.get('portfolio_mode', '-')} (max {selection.get('max_concurrent_positions', '-') } positions)",
            f"   ├─ Selection Mode:     {selection.get('selection_mode', '-')} (k={selection.get('top_k_per_timestamp', '-')})",
            f"   ├─ Min Probability:    {float(selection.get('min_probability', 0.0)) * 100:.0f}%",
            f"   ├─ Setup Types:        {', '.join(selection.get('enabled_setup_types', []) or ['-'])}",
            f"   └─ Training Mode:      {selection.get('training_mode', '-')}",
            "",
            "⚠️ NOTES",
        ]
    )

    monotonicity = summary.get("selection_diagnostics", {}).get("monotonicity", {})
    spearman = monotonicity.get("score_net_return_spearman")
    lines.append(
        f"   ├─ Monotonicity:       {_describe_monotonicity(spearman)}"
    )
    if best_bucket is not None:
        lines.append(
            f"   ├─ Best bucket:        Score {best_bucket['score_min']:.3f}-{best_bucket['score_max']:.3f} ({best_bucket['hit_rate'] * 100:.0f}% win rate)"
        )
    worst_symbols = [row["group"] for row in sorted(pnl_by_symbol, key=lambda item: item["pnl"])[:2]]
    lines.append(f"   └─ Worst symbols:      {', '.join(worst_symbols) if worst_symbols else '-'}")
    return "\n".join(lines)


def _format_signed_number(value: float, digits: int = 4) -> str:
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.{digits}f}"


def _format_signed_pct(value: float) -> str:
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.2f}%"


def _format_rate_bar(rate: float, width: int) -> str:
    filled = int(round(max(0.0, min(1.0, rate)) * width))
    return ("█" * filled) + ("░" * (width - filled))


def _result_icon(value: float) -> str:
    if value > 0:
        return "✅"
    if value < 0:
        return "❌"
    return ""


def _describe_monotonicity(spearman: float | None) -> str:
    if spearman is None or pd.isna(spearman):
        return "Unknown"
    if spearman >= 0.15:
        label = "Decent"
    elif spearman >= 0.05:
        label = "Weak"
    else:
        label = "Very weak"
    return f"{label} (Spearman: {spearman:.3f})"


def _safe_spearman(left: pd.Series, right: pd.Series) -> float | None:
    value = left.astype(float).corr(right.astype(float), method="spearman")
    if pd.isna(value):
        return None
    return float(value)


def _format_threshold(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _format_log_timestamp(value: str, include_tz: bool = True) -> str:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.strftime("%Y-%m-%d %H:%M UTC" if include_tz else "%Y-%m-%d %H:%M")


def _format_colored_pnl(value: float) -> str:
    color = ANSI_GREEN if value > 0 else ANSI_RED
    return f"{color}{value:.6f}{ANSI_RESET}"


def _render_backtest_summary(summary: dict, output_dir: Path | None = None) -> str:
    total_return = float(summary.get("total_return_pct", 0.0))
    max_drawdown = float(summary.get("max_drawdown_pct", 0.0))
    trade_count = int(summary.get("trade_count", 0))
    win_rate = float(summary.get("win_rate", 0.0))
    avg_trade_return_pct = float(summary.get("avg_trade_return", 0.0)) * 100.0
    pnl_by_symbol = summary.get("pnl_by_symbol", [])
    pnl_by_setup_type = summary.get("pnl_by_setup_type", [])
    bucket_report = summary.get("selection_diagnostics", {}).get("bucket_report", [])
    selection = summary.get("selection", {})

    lines = [
        "╔════════════════════════════════════════════════════════════════╗",
        "║                    📊 BACKTEST SUMMARY                         ║",
        "╚════════════════════════════════════════════════════════════════╝",
        "",
        "🗓️ BACKTEST PERIOD",
        f"   └─ Range:             {_render_period(summary.get('backtest_period', {}))}",
        "",
        "📈 OVERALL PERFORMANCE",
        f"   ├─ Initial Balance:   {summary['initial_balance']:.2f} USDT",
        f"   ├─ Final Balance:     {summary['final_balance']:.2f} USDT",
        f"   ├─ Total Return:      {_render_signed_pct(total_return)} {'📈' if total_return >= 0 else '📉'}",
        f"   ├─ Max Drawdown:      -{max_drawdown:.2f}% 📉",
        f"   └─ Trade Count:       {trade_count}",
        "",
        "🎯 TRADING STATISTICS",
        f"   ├─ Win Rate:          {win_rate * 100:.1f}% ({summary['wins']}/{trade_count}) {'⚖️' if 0.45 <= win_rate <= 0.55 else ''}".rstrip(),
        f"   ├─ Avg Trade PnL:     {_format_signed_number(summary['avg_trade_pnl'])} USDT",
        f"   ├─ Avg Trade Return:  {_render_signed_pct(avg_trade_return_pct, digits=3)}",
        f"   └─ Expectancy:        {_format_signed_number(summary['expectancy_pnl'])} USDT/trade",
        "",
        "📊 PERFORMANCE BY SYMBOL",
    ]

    for index, row in enumerate(sorted(pnl_by_symbol, key=lambda item: item["pnl"], reverse=True)):
        branch = "└─" if index == len(pnl_by_symbol) - 1 else "├─"
        lines.append(
            f"   {branch} {row['group']:<10} │ {_render_rate_bar(row['win_rate'], width=20)} {row['win_rate'] * 100:>5.1f}% │ "
            f"{_format_signed_number(row['pnl'], digits=3):>10} USDT │ {row['trades']:>2} trades {_render_result_icon(row['pnl'])}"
        )

    lines.extend(["", "🎯 PERFORMANCE BY SETUP TYPE"])
    for index, row in enumerate(sorted(pnl_by_setup_type, key=lambda item: item["pnl"], reverse=True)):
        branch = "└─" if index == len(pnl_by_setup_type) - 1 else "├─"
        lines.append(
            f"   {branch} {row['group']:<10} │ {_render_rate_bar(row['win_rate'], width=14)} {row['win_rate'] * 100:>5.1f}% │ "
            f"{_format_signed_number(row['pnl'], digits=3):>10} USDT │ {row['trades']:>2} trades"
        )

    monthly_summary = summary.get("monthly_summary", [])
    lines.extend(
        [
            "",
            "🗓️ MONTHLY SUMMARY",
            "   Month        Trades   Wins   Losses        PnL",
            "   ──────────────────────────────────────────────",
        ]
    )
    if monthly_summary:
        for row in monthly_summary:
            lines.append(
                f"   {row['month']:<12} {row['trade_count']:>6} {row['wins']:>6} {row['losses']:>8} {(_format_signed_number(float(row['pnl']), digits=3) + ' USDT'):>12}"
            )
    else:
        lines.append("   -")

    lines.extend(
        [
            "",
            "🔍 SELECTION DIAGNOSTICS (Score Buckets)",
            "   Score Range     Win Rate           Net Return     Trades",
            "   ─────────────────────────────────────────────────────────",
        ]
    )

    best_bucket = None
    if bucket_report:
        best_bucket = max(bucket_report, key=lambda item: item["realized_net_return_mean"])
    for row in bucket_report:
        score_min = float(row.get("score_min", row.get("selection_score_mean", 0.0)))
        score_max = float(row.get("score_max", row.get("selection_score_mean", 0.0)))
        best_tag = " ⭐ BEST" if best_bucket is row else ""
        lines.append(
            f"   {score_min:.3f}-{score_max:.3f}     "
            f"{_render_rate_bar(row['hit_rate'], width=10)} {row['hit_rate'] * 100:>4.0f}%   "
            f"{_render_signed_pct(float(row['realized_net_return_mean']) * 100.0):>7} │ {row['rows']:>3}{best_tag}"
        )

    lines.extend(
        [
            "",
            "📌 CONFIGURATION",
            f"   ├─ Portfolio Mode:     {selection.get('portfolio_mode', '-')} (max {selection.get('max_concurrent_positions', '-')} positions)",
            f"   ├─ Selection Mode:     {selection.get('selection_mode', '-')} (k={selection.get('top_k_per_timestamp', '-')})",
            f"   ├─ Min Probability:    {_render_config_probability(selection.get('min_probability'))}",
            f"   ├─ Setup Types:        {', '.join(selection.get('enabled_setup_types', []) or ['-'])}",
            f"   └─ Training Mode:      {selection.get('training_mode', '-')}",
            "",
            "⚠️ NOTES",
        ]
    )

    monotonicity = summary.get("selection_diagnostics", {}).get("monotonicity", {})
    spearman = monotonicity.get("score_net_return_spearman")
    lines.append(f"   ├─ Monotonicity:       {_render_monotonicity(spearman)}")
    if best_bucket is not None:
        lines.append(
            f"   ├─ Best bucket:        Score {float(best_bucket.get('score_min', best_bucket.get('selection_score_mean', 0.0))):.3f}-"
            f"{float(best_bucket.get('score_max', best_bucket.get('selection_score_mean', 0.0))):.3f} "
            f"({float(best_bucket['hit_rate']) * 100:.0f}% win rate)"
        )
    lines.append(f"   ├─ Worst symbols:      {_render_worst_symbols(pnl_by_symbol)}")
    lines.append(f"   └─ Artifacts:          {output_dir if output_dir is not None else '-'}")
    return "\n".join(lines)


def _render_signed_pct(value: float, digits: int = 2) -> str:
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.{digits}f}%"


def _render_rate_bar(rate: float, width: int) -> str:
    filled = int(round(max(0.0, min(1.0, float(rate))) * width))
    return ("█" * filled) + ("░" * (width - filled))


def _render_result_icon(value: float) -> str:
    if value > 0:
        return "✅"
    if value < 0:
        return "❌"
    return ""


def _render_monotonicity(spearman: float | None) -> str:
    if spearman is None or pd.isna(spearman):
        return "Unknown"
    if spearman >= 0.15:
        label = "Decent"
    elif spearman >= 0.05:
        label = "Weak"
    else:
        label = "Very weak"
    return f"{label} (Spearman: {spearman:.3f})"


def _render_config_probability(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{float(value) * 100:.0f}%"


def _render_worst_symbols(rows: list[dict]) -> str:
    if not rows:
        return "-"
    worst_rows = sorted(rows, key=lambda item: item["pnl"])[:2]
    labels: list[str] = []
    for row in worst_rows:
        loss_rate = 1.0 - float(row["win_rate"])
        if loss_rate >= 0.999:
            labels.append(f"{row['group']} (100% loss rate)")
        else:
            labels.append(row["group"])
    return ", ".join(labels)


def _render_period(period: dict) -> str:
    start = period.get("start") or "-"
    end = period.get("end") or "-"
    return f"{start} -> {end}"


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run multi-symbol model-driven backtest.")
    parser.add_argument("--config", default="config/backtest.yaml", help="Path to backtest YAML config.")
    parser.add_argument("--log-level", default="INFO", help="Python logging level.")
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except AttributeError:  # pragma: no cover
        pass

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(message)s",
    )

    run_backtest(args.config)


if __name__ == "__main__":
    main()
