from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import yaml
from pydantic import BaseModel, Field, field_validator

try:
    from src.binance_service import BinanceFuturesKlinesService
    from src.features_builder import (
        attach_market_and_cross_sectional_features,
        build_features_single_symbol,
        get_beta_test_feature_columns,
        get_cross_sectional_feature_columns,
        get_feature_columns,
        get_market_feature_columns,
        get_setup_columns,
    )
    from src.label_builder import build_labels_single_symbol, get_label_columns
    from src.sqlite_connection import SQLiteKlinesRepository
    from src.time_utils import align_timestamp, parse_config_timestamp, timeframe_to_milliseconds
except ModuleNotFoundError:  # pragma: no cover - script execution fallback
    from binance_service import BinanceFuturesKlinesService
    from features_builder import (
        attach_market_and_cross_sectional_features,
        build_features_single_symbol,
        get_beta_test_feature_columns,
        get_cross_sectional_feature_columns,
        get_feature_columns,
        get_market_feature_columns,
        get_setup_columns,
    )
    from label_builder import build_labels_single_symbol, get_label_columns
    from sqlite_connection import SQLiteKlinesRepository
    from time_utils import align_timestamp, parse_config_timestamp, timeframe_to_milliseconds


LOGGER = logging.getLogger(__name__)
FUNDING_INTERVAL_MS = 8 * 60 * 60 * 1000


class EtlConfig(BaseModel):
    database_path: Path = Field(default=Path("./data/ml.sqlite3"))
    feature_output_path: Path = Field(default=Path("./data/features/features_1h.parquet"))
    base_url: str = Field(default="https://fapi.binance.com")
    start_date: str
    end_date: str
    symbols: list[str]
    timeframe: str
    label_horizon: int = Field(default=8, ge=1)
    label_entry_mode: str
    tp_atr_multiple: float = Field(default=1.5, gt=0.0)
    sl_atr_multiple: float = Field(default=1.0, gt=0.0)
    fee_bps: float = Field(default=4.0, ge=0.0)
    enable_market_features: bool = Field(default=False)
    enable_cross_sectional_features: bool = Field(default=False)
    warmup_candles: int = Field(default=2000, ge=0)
    request_limit: int = Field(default=1500, ge=1, le=1500)
    min_request_delay_seconds: float = Field(default=0.25, ge=0.0)
    request_timeout_seconds: float = Field(default=30.0, gt=0.0)

    @field_validator("symbols")
    @classmethod
    def validate_symbols(cls, value: list[str]) -> list[str]:
        normalized = [item.strip().upper() for item in value if item.strip()]
        if not normalized:
            raise ValueError("symbols must not be empty")
        return normalized

    @field_validator("timeframe")
    @classmethod
    def validate_timeframe(cls, value: str) -> str:
        timeframe_to_milliseconds(value)
        return value

    @field_validator("label_entry_mode")
    @classmethod
    def validate_label_entry_mode(cls, value: str) -> str:
        if value not in {"close", "next_open"}:
            raise ValueError("label_entry_mode must be either 'close' or 'next_open'")
        return value


def load_config(config_path: str | Path) -> EtlConfig:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as file_obj:
        raw = yaml.safe_load(file_obj) or {}
    return EtlConfig.model_validate(raw)


def run_etl(config_path: str | Path) -> Path:
    config = load_config(config_path)

    timeframe_ms = timeframe_to_milliseconds(config.timeframe)
    requested_start = align_timestamp(
        parse_config_timestamp(config.start_date, end_of_day=False),
        timeframe_ms,
        mode="floor",
    )
    requested_end = align_timestamp(
        parse_config_timestamp(config.end_date, end_of_day=True),
        timeframe_ms,
        mode="ceil",
    )
    fetch_start = requested_start - pd.Timedelta(milliseconds=timeframe_ms * config.warmup_candles)

    repository = SQLiteKlinesRepository(config.database_path)
    config.feature_output_path.parent.mkdir(parents=True, exist_ok=True)

    LOGGER.info(
        "ETL window %s -> %s, timeframe=%s, warmup=%s candles, label_entry_mode=%s, market_features=%s, cross_sectional_features=%s",
        requested_start.isoformat(),
        requested_end.isoformat(),
        config.timeframe,
        config.warmup_candles,
        config.label_entry_mode,
        config.enable_market_features,
        config.enable_cross_sectional_features,
    )

    with BinanceFuturesKlinesService(
        base_url=config.base_url,
        request_limit=config.request_limit,
        min_request_delay_seconds=config.min_request_delay_seconds,
        request_timeout_seconds=config.request_timeout_seconds,
        logger=LOGGER,
    ) as service:
        for symbol in config.symbols:
            start_ms = int(fetch_start.value // 1_000_000)
            end_ms = int(requested_end.value // 1_000_000)
            funding_start_ms = max(0, start_ms - FUNDING_INTERVAL_MS)
            fetch_plan = _resolve_fetch_window(
                repository=repository,
                symbol=symbol,
                timeframe=config.timeframe,
                timeframe_ms=timeframe_ms,
                start_ms=start_ms,
                end_ms=end_ms,
            )

            if fetch_plan is None:
                LOGGER.info(
                    "SQLite cache hit for %s %s: full range already present in %s",
                    symbol,
                    config.timeframe,
                    config.database_path,
                )
            else:
                klines = service.fetch_klines(
                    symbol=symbol,
                    timeframe=config.timeframe,
                    start_ms=fetch_plan[0],
                    end_ms=fetch_plan[1],
                )
                written = repository.upsert_klines(klines)
                LOGGER.info(
                    "Persisted %s candles for %s %s into %s",
                    written,
                    symbol,
                    config.timeframe,
                    config.database_path,
                )

            funding_fetch_plan = _resolve_funding_fetch_window(
                repository=repository,
                symbol=symbol,
                start_ms=funding_start_ms,
                end_ms=end_ms,
            )
            if funding_fetch_plan is None:
                LOGGER.info(
                    "Funding cache hit for %s: full range already present in %s",
                    symbol,
                    config.database_path,
                )
            else:
                funding_rows = service.fetch_funding_rates(
                    symbol=symbol,
                    start_ms=funding_fetch_plan[0],
                    end_ms=funding_fetch_plan[1],
                )
                written = repository.upsert_funding_rates(funding_rows)
                LOGGER.info(
                    "Persisted %s funding rows for %s into %s",
                    written,
                    symbol,
                    config.database_path,
                )

    feature_frames: list[pd.DataFrame] = []

    for symbol in config.symbols:
        raw = repository.read_klines(
            symbol=symbol,
            timeframe=config.timeframe,
            start_ms=int(fetch_start.value // 1_000_000),
            end_ms=int(requested_end.value // 1_000_000),
        )
        if raw.empty:
            LOGGER.warning("No klines found in SQLite for %s %s", symbol, config.timeframe)
            continue

        raw["timestamp"] = pd.to_datetime(raw["open_time"], unit="ms", utc=True)
        raw = raw.set_index("timestamp", drop=False)

        funding = repository.read_funding_rates(
            symbol=symbol,
            start_ms=max(0, int(fetch_start.value // 1_000_000) - FUNDING_INTERVAL_MS),
            end_ms=int(requested_end.value // 1_000_000),
        )

        raw = _attach_last_known_funding(raw, funding)
        featured = build_features_single_symbol(raw)
        labeled = build_labels_single_symbol(
            featured,
            horizon=config.label_horizon,
            entry_mode=config.label_entry_mode,
            tp_atr_multiple=config.tp_atr_multiple,
            sl_atr_multiple=config.sl_atr_multiple,
            fee_bps=config.fee_bps,
        )
        labeled = labeled.loc[
            (labeled["timestamp"] >= requested_start) & (labeled["timestamp"] < requested_end)
        ].copy()

        if labeled.empty:
            LOGGER.warning("No ready features produced for %s %s", symbol, config.timeframe)
            continue

        feature_frames.append(labeled)
        LOGGER.info(
            "Prepared %s labeled rows before panel features for %s %s",
            len(labeled),
            symbol,
            config.timeframe,
        )

    if not feature_frames:
        raise RuntimeError("ETL completed without any feature rows to export")

    feature_data = pd.concat(feature_frames, ignore_index=True)
    feature_data = feature_data.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    feature_data = attach_market_and_cross_sectional_features(
        feature_data,
        enable_market_features=config.enable_market_features,
        enable_cross_sectional_features=config.enable_cross_sectional_features,
    )
    feature_data = feature_data.loc[feature_data["features_ready"]].copy()
    feature_data = feature_data.sort_values(["symbol", "open_time"]).reset_index(drop=True)
    feature_data = _select_export_columns(feature_data)
    feature_data.to_parquet(config.feature_output_path, index=False)

    feature_summary = _build_feature_dataset_summary(
        feature_data,
        enable_market_features=config.enable_market_features,
        enable_cross_sectional_features=config.enable_cross_sectional_features,
    )

    LOGGER.info(
        "Feature parquet written to %s with %s rows and %s symbols | market_cols=%s | cross_cols=%s",
        config.feature_output_path,
        len(feature_data),
        feature_data["symbol"].nunique(),
        feature_summary["market_feature_columns_present"],
        feature_summary["cross_sectional_feature_columns_present"],
    )

    return config.feature_output_path


def _select_export_columns(frame: pd.DataFrame) -> pd.DataFrame:
    base_columns = [
        "symbol",
        "timeframe",
        "timestamp",
        "open_time",
        "close_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "trade_count",
        "taker_base_volume",
        "taker_quote_volume",
        "atr_14",
        "features_ready",
        "labels_ready",
    ]
    ordered_columns = (
        base_columns
        + get_feature_columns()
        + get_beta_test_feature_columns()
        + get_setup_columns()
        + get_label_columns()
    )
    return frame[ordered_columns].copy()


def _resolve_fetch_window(
    repository: SQLiteKlinesRepository,
    symbol: str,
    timeframe: str,
    timeframe_ms: int,
    start_ms: int,
    end_ms: int,
) -> tuple[int, int] | None:
    expected_rows = max((end_ms - start_ms) // timeframe_ms, 0)
    if expected_rows == 0:
        return None

    cached_rows = repository.count_klines(
        symbol=symbol,
        timeframe=timeframe,
        start_ms=start_ms,
        end_ms=end_ms,
    )
    if cached_rows >= expected_rows:
        return None

    min_open_time, max_open_time = repository.get_open_time_bounds(
        symbol=symbol,
        timeframe=timeframe,
        start_ms=start_ms,
        end_ms=end_ms,
    )
    if min_open_time is None or max_open_time is None:
        return start_ms, end_ms

    covered_until = max_open_time + timeframe_ms
    cached_span_rows = repository.count_klines(
        symbol=symbol,
        timeframe=timeframe,
        start_ms=min_open_time,
        end_ms=covered_until,
    )
    expected_span_rows = max((covered_until - min_open_time) // timeframe_ms, 0)
    if cached_span_rows == expected_span_rows:
        # Late-listed symbols legitimately have no candles before their first trade.
        # Once we have a contiguous cached suffix from the earliest known candle to
        # the requested end, treat the cache as complete and avoid re-fetching the
        # non-existent pre-listing prefix on every ETL run.
        if covered_until >= end_ms:
            return None
        return covered_until, end_ms

    return start_ms, end_ms


def _resolve_funding_fetch_window(
    repository: SQLiteKlinesRepository,
    symbol: str,
    start_ms: int,
    end_ms: int,
) -> tuple[int, int] | None:
    min_funding_time, max_funding_time = repository.get_funding_time_bounds(
        symbol=symbol,
        start_ms=start_ms,
        end_ms=end_ms,
    )
    if max_funding_time is None:
        return start_ms, end_ms

    next_expected_funding_ms = ((max_funding_time // FUNDING_INTERVAL_MS) + 1) * FUNDING_INTERVAL_MS
    if next_expected_funding_ms >= end_ms:
        return None

    next_start_ms = max_funding_time + 1
    if next_start_ms >= end_ms:
        return None

    return next_start_ms, end_ms


def _attach_last_known_funding(frame: pd.DataFrame, funding: pd.DataFrame) -> pd.DataFrame:
    out = frame.reset_index(drop=True).copy()

    if funding.empty:
        out["funding_rate_last"] = pd.NA
        return out

    funding_frame = funding.copy()

    merge_left = out.sort_values("timestamp").copy()
    if "close_time" in merge_left.columns:
        merge_left["candle_close_boundary_ms"] = merge_left["close_time"].astype("int64") + 1
    else:
        merge_left["candle_close_boundary_ms"] = (
            pd.to_datetime(merge_left["timestamp"], utc=True).astype("int64") // 1_000_000
        )

    merged = pd.merge_asof(
        merge_left,
        funding_frame[["funding_time", "funding_rate"]].sort_values("funding_time"),
        left_on="candle_close_boundary_ms",
        right_on="funding_time",
        direction="backward",
    )
    merged = merged.rename(columns={"funding_rate": "funding_rate_last"})
    merged = merged.drop(columns=["funding_time", "candle_close_boundary_ms"])
    return merged.sort_index()


def _build_feature_dataset_summary(
    frame: pd.DataFrame,
    *,
    enable_market_features: bool,
    enable_cross_sectional_features: bool,
) -> dict:
    return {
        "rows": int(len(frame)),
        "symbols": int(frame["symbol"].nunique()) if "symbol" in frame.columns else 0,
        "market_features_enabled": enable_market_features,
        "cross_sectional_features_enabled": enable_cross_sectional_features,
        "market_feature_columns_present": [
            column for column in get_market_feature_columns() if column in frame.columns
        ],
        "cross_sectional_feature_columns_present": [
            column for column in get_cross_sectional_feature_columns() if column in frame.columns
        ],
    }


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download Binance klines into SQLite and export features to parquet.")
    parser.add_argument(
        "--config",
        default="config/data.yaml",
        help="Path to ETL YAML config.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Python logging level.",
    )
    return parser


def main() -> None:
    parser = build_argument_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    run_etl(args.config)


if __name__ == "__main__":
    main()
