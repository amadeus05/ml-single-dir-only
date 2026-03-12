from __future__ import annotations

from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from src.binance_service import BinanceFuturesKlinesService
from src.etl import _resolve_fetch_window, run_etl
from src.features_builder import (
    _attach_setup_candidates,
    attach_market_and_cross_sectional_features,
    build_features_single_symbol,
    get_feature_columns,
)
from src.label_builder import build_labels_single_symbol
from src.sqlite_connection import SQLiteKlinesRepository


def test_binance_service_paginates_in_1500_chunks() -> None:
    calls: list[tuple[int, int]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        start_time = int(request.url.params["startTime"])
        end_time = int(request.url.params["endTime"])
        limit = int(request.url.params["limit"])
        calls.append((start_time, end_time))

        timeframe_ms = 3_600_000
        total_rows = 1_600
        all_rows = []
        for index in range(total_rows):
            open_time = index * timeframe_ms
            all_rows.append(
                [
                    open_time,
                    "100.0",
                    "101.0",
                    "99.0",
                    "100.5",
                    "10.0",
                    open_time + timeframe_ms - 1,
                    "1000.0",
                    "10",
                    "5.0",
                    "500.0",
                    "0",
                ]
            )

        batch = [row for row in all_rows if start_time <= int(row[0]) < end_time][:limit]
        return httpx.Response(200, json=batch, headers={"x-mbx-used-weight-1m": "100"})

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport, base_url="https://test.local")

    service = BinanceFuturesKlinesService(
        base_url="https://test.local",
        request_limit=1500,
        min_request_delay_seconds=0.0,
        client=client,
    )

    rows = service.fetch_klines(
        symbol="SOLUSDT",
        timeframe="1h",
        start_ms=0,
        end_ms=1_600 * 3_600_000,
    )

    assert len(rows) == 1_600
    assert len(calls) == 2
    assert calls[1][0] == 1_500 * 3_600_000

    client.close()


def test_binance_service_paginates_funding_history() -> None:
    calls: list[tuple[int, int]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/fapi/v1/fundingRate":
            return httpx.Response(404)

        start_time = int(request.url.params["startTime"])
        end_time = int(request.url.params["endTime"])
        limit = int(request.url.params["limit"])
        calls.append((start_time, end_time))

        funding_interval_ms = 8 * 3_600_000
        total_rows = 1_050
        all_rows = []
        for index in range(total_rows):
            funding_time = index * funding_interval_ms
            all_rows.append(
                {
                    "symbol": "SOLUSDT",
                    "fundingRate": "0.0001",
                    "fundingTime": funding_time,
                    "markPrice": "100.0",
                }
            )

        batch = [row for row in all_rows if start_time <= int(row["fundingTime"]) < end_time][:limit]
        return httpx.Response(200, json=batch, headers={"x-mbx-used-weight-1m": "100"})

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport, base_url="https://test.local")

    service = BinanceFuturesKlinesService(
        base_url="https://test.local",
        request_limit=1500,
        min_request_delay_seconds=0.0,
        client=client,
    )

    rows = service.fetch_funding_rates(
        symbol="SOLUSDT",
        start_ms=0,
        end_ms=1_050 * 8 * 3_600_000,
    )

    assert len(rows) == 1_050
    assert len(calls) == 2
    assert calls[1][0] == (999 * 8 * 3_600_000) + 1

    client.close()


def test_sqlite_repository_enforces_unique_klines(tmp_path: Path) -> None:
    repository = SQLiteKlinesRepository(tmp_path / "test.sqlite3")
    row = {
        "symbol": "SOLUSDT",
        "timeframe": "1h",
        "open_time": 0,
        "close_time": 3_599_999,
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.5,
        "volume": 10.0,
        "quote_volume": 1000.0,
        "trade_count": 10,
        "taker_base_volume": 5.0,
        "taker_quote_volume": 500.0,
    }

    repository.upsert_klines([row, row])

    assert repository.count_klines("SOLUSDT", "1h", 0, 3_600_000) == 1


def test_run_etl_exports_feature_parquet(tmp_path: Path, monkeypatch) -> None:
    database_path = tmp_path / "ml.sqlite3"
    parquet_path = tmp_path / "features.parquet"
    config_path = tmp_path / "data.yaml"

    config_path.write_text(
        "\n".join(
            [
                f'database_path: "{database_path.as_posix()}"',
                f'feature_output_path: "{parquet_path.as_posix()}"',
                'base_url: "https://test.local"',
                'start_date: "2024-01-03"',
                'end_date: "2024-01-05"',
                "symbols:",
                '  - "SOLUSDT"',
                'timeframe: "1h"',
                "label_horizon: 8",
                'label_entry_mode: "next_open"',
                "warmup_candles: 250",
                "request_limit: 1500",
                "min_request_delay_seconds: 0.0",
                "request_timeout_seconds: 5.0",
            ]
        ),
        encoding="utf-8",
    )

    class FakeService:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self) -> "FakeService":
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def fetch_klines(self, symbol: str, timeframe: str, start_ms: int, end_ms: int) -> list[dict]:
            timeframe_ms = 3_600_000
            rows = []
            current = start_ms
            price = 100.0

            while current < end_ms:
                rows.append(
                    {
                        "symbol": symbol,
                        "timeframe": timeframe,
                        "open_time": current,
                        "close_time": current + timeframe_ms - 1,
                        "open": price,
                        "high": price + 2.0,
                        "low": price - 2.0,
                        "close": price + 1.0,
                        "volume": 1000.0 + price,
                        "quote_volume": 2000.0 + price,
                        "trade_count": 100,
                        "taker_base_volume": 500.0,
                        "taker_quote_volume": 1000.0,
                    }
                )
                current += timeframe_ms
                price += 1.0

            return rows

        def fetch_funding_rates(self, symbol: str, start_ms: int, end_ms: int) -> list[dict]:
            funding_interval_ms = 8 * 3_600_000
            rows = []
            current = start_ms - (start_ms % funding_interval_ms)
            while current < end_ms:
                if current >= start_ms:
                    rows.append(
                        {
                            "symbol": symbol,
                            "funding_time": current,
                            "funding_rate": 0.0001 + ((current // funding_interval_ms) % 5) * 0.00001,
                            "mark_price": 100.0,
                        }
                    )
                current += funding_interval_ms

            return rows

    monkeypatch.setattr("src.etl.BinanceFuturesKlinesService", FakeService)

    output_path = run_etl(config_path)
    frame = pd.read_parquet(output_path)

    assert output_path == parquet_path
    assert not frame.empty
    assert frame["symbol"].tolist()[0] == "SOLUSDT"
    assert "atr_14" in frame.columns
    assert "future_ret_h" in frame.columns
    assert "mfe_ge_1_5" in frame.columns
    assert "long_ok" in frame.columns
    assert "tp_hit_before_sl" in frame.columns
    assert "trade_return_gross" in frame.columns
    assert "trade_return_net" in frame.columns
    assert "exit_reason" in frame.columns
    assert "bars_to_exit" in frame.columns
    assert "realized_return_atr" in frame.columns
    assert "candidate_breakout" in frame.columns
    assert "candidate_pullback" in frame.columns
    assert "candidate_squeeze" in frame.columns
    assert "is_candidate" in frame.columns
    assert "setup_type" in frame.columns
    assert "labels_ready" in frame.columns
    assert frame["features_ready"].all()
    assert frame["labels_ready"].notna().all()
    assert "htf_ret_3" in frame.columns
    assert "htf_ema20_ema50_spread_atr" in frame.columns
    assert "funding_rate_last" in frame.columns
    assert "funding_rate_abs" in frame.columns
    assert "funding_rate_zscore_30" in frame.columns
    assert "btc_ret_1" in frame.columns
    assert "btc_ret_3" in frame.columns
    assert "btc_ret_12" in frame.columns
    assert "btc_volatility_ratio" in frame.columns
    assert "btc_dist_to_ema20_atr" in frame.columns
    assert "universe_median_ret_1" in frame.columns
    assert "fraction_symbols_above_ema20" in frame.columns
    assert "fraction_symbols_above_ema50" in frame.columns
    assert "fraction_symbols_near_breakout" in frame.columns
    assert "hour_of_day" in frame.columns
    assert "day_of_week" in frame.columns
    assert "ret_1_rank_pct" in frame.columns
    assert "volume_rank_pct" in frame.columns
    assert "breakout_proximity_rank_pct" in frame.columns
    assert "funding_rate_rank_pct" in frame.columns
    assert "ret_1_minus_btc_ret_1" in frame.columns
    assert "ret_1_minus_universe_median_ret_1" in frame.columns
    assert "dist_to_support_50_atr" in frame.columns
    assert "dist_to_resistance_50_atr" in frame.columns
    assert frame["funding_rate_last"].notna().any()


def test_run_etl_skips_download_when_sqlite_range_is_complete(tmp_path: Path, monkeypatch) -> None:
    database_path = tmp_path / "ml.sqlite3"
    parquet_path = tmp_path / "features.parquet"
    config_path = tmp_path / "data.yaml"

    config_path.write_text(
        "\n".join(
            [
                f'database_path: "{database_path.as_posix()}"',
                f'feature_output_path: "{parquet_path.as_posix()}"',
                'base_url: "https://test.local"',
                'start_date: "2024-01-03"',
                'end_date: "2024-01-05"',
                "symbols:",
                '  - "SOLUSDT"',
                'timeframe: "1h"',
                "label_horizon: 8",
                'label_entry_mode: "next_open"',
                "warmup_candles: 250",
                "request_limit: 1500",
                "min_request_delay_seconds: 0.0",
                "request_timeout_seconds: 5.0",
            ]
        ),
        encoding="utf-8",
    )

    repository = SQLiteKlinesRepository(database_path)
    timeframe_ms = 3_600_000
    fetch_start = pd.Timestamp("2024-01-03T00:00:00Z") - pd.Timedelta(hours=250)
    requested_end = pd.Timestamp("2024-01-06T00:00:00Z")

    rows = []
    current = int(fetch_start.value // 1_000_000)
    end_ms = int(requested_end.value // 1_000_000)
    price = 100.0
    while current < end_ms:
        rows.append(
            {
                "symbol": "SOLUSDT",
                "timeframe": "1h",
                "open_time": current,
                "close_time": current + timeframe_ms - 1,
                "open": price,
                "high": price + 2.0,
                "low": price - 2.0,
                "close": price + 1.0,
                "volume": 1000.0 + price,
                "quote_volume": 2000.0 + price,
                "trade_count": 100,
                "taker_base_volume": 500.0,
                "taker_quote_volume": 1000.0,
            }
        )
        current += timeframe_ms
        price += 1.0
    repository.upsert_klines(rows)

    funding_rows = []
    funding_interval_ms = 8 * timeframe_ms
    current_funding = int(fetch_start.value // 1_000_000) - (int(fetch_start.value // 1_000_000) % funding_interval_ms)
    while current_funding < end_ms:
        if current_funding >= int(fetch_start.value // 1_000_000):
            funding_rows.append(
                {
                    "symbol": "SOLUSDT",
                    "funding_time": current_funding,
                    "funding_rate": 0.0001,
                    "mark_price": 100.0,
                }
            )
        current_funding += funding_interval_ms
    repository.upsert_funding_rates(funding_rows)

    class FailIfCalledService:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self) -> "FailIfCalledService":
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def fetch_klines(self, symbol: str, timeframe: str, start_ms: int, end_ms: int) -> list[dict]:
            raise AssertionError("fetch_klines should not be called on a full SQLite cache hit")

        def fetch_funding_rates(self, symbol: str, start_ms: int, end_ms: int) -> list[dict]:
            raise AssertionError("fetch_funding_rates should not be called on a full SQLite cache hit")

    monkeypatch.setattr("src.etl.BinanceFuturesKlinesService", FailIfCalledService)

    output_path = run_etl(config_path)
    frame = pd.read_parquet(output_path)

    assert output_path == parquet_path
    assert not frame.empty


def test_resolve_fetch_window_treats_late_listing_suffix_as_complete(tmp_path: Path) -> None:
    repository = SQLiteKlinesRepository(tmp_path / "late_listing.sqlite3")
    timeframe_ms = 3_600_000
    start_ms = 0
    listing_start_ms = 10 * timeframe_ms
    end_ms = 20 * timeframe_ms

    rows = []
    price = 100.0
    current = listing_start_ms
    while current < end_ms:
        rows.append(
            {
                "symbol": "SEIUSDT",
                "timeframe": "1h",
                "open_time": current,
                "close_time": current + timeframe_ms - 1,
                "open": price,
                "high": price + 1.0,
                "low": price - 1.0,
                "close": price + 0.5,
                "volume": 1000.0,
                "quote_volume": 2000.0,
                "trade_count": 100,
                "taker_base_volume": 500.0,
                "taker_quote_volume": 1000.0,
            }
        )
        current += timeframe_ms
        price += 1.0
    repository.upsert_klines(rows)

    fetch_plan = _resolve_fetch_window(
        repository=repository,
        symbol="SEIUSDT",
        timeframe="1h",
        timeframe_ms=timeframe_ms,
        start_ms=start_ms,
        end_ms=end_ms,
    )

    assert fetch_plan is None


def test_run_etl_fetches_only_missing_tail(tmp_path: Path, monkeypatch) -> None:
    database_path = tmp_path / "ml.sqlite3"
    parquet_path = tmp_path / "features.parquet"
    config_path = tmp_path / "data.yaml"

    config_path.write_text(
        "\n".join(
            [
                f'database_path: "{database_path.as_posix()}"',
                f'feature_output_path: "{parquet_path.as_posix()}"',
                'base_url: "https://test.local"',
                'start_date: "2024-01-03"',
                'end_date: "2024-01-05"',
                "symbols:",
                '  - "SOLUSDT"',
                'timeframe: "1h"',
                "label_horizon: 8",
                'label_entry_mode: "next_open"',
                "warmup_candles: 250",
                "request_limit: 1500",
                "min_request_delay_seconds: 0.0",
                "request_timeout_seconds: 5.0",
            ]
        ),
        encoding="utf-8",
    )

    repository = SQLiteKlinesRepository(database_path)
    timeframe_ms = 3_600_000
    fetch_start = pd.Timestamp("2024-01-03T00:00:00Z") - pd.Timedelta(hours=250)
    requested_end = pd.Timestamp("2024-01-06T00:00:00Z")
    start_ms = int(fetch_start.value // 1_000_000)
    end_ms = int(requested_end.value // 1_000_000)

    rows = []
    current = start_ms
    price = 100.0
    cutoff_ms = end_ms - (12 * timeframe_ms)
    while current < cutoff_ms:
        rows.append(
            {
                "symbol": "SOLUSDT",
                "timeframe": "1h",
                "open_time": current,
                "close_time": current + timeframe_ms - 1,
                "open": price,
                "high": price + 2.0,
                "low": price - 2.0,
                "close": price + 1.0,
                "volume": 1000.0 + price,
                "quote_volume": 2000.0 + price,
                "trade_count": 100,
                "taker_base_volume": 500.0,
                "taker_quote_volume": 1000.0,
            }
        )
        current += timeframe_ms
        price += 1.0
    repository.upsert_klines(rows)

    kline_calls: list[tuple[int, int]] = []
    funding_calls: list[tuple[int, int]] = []

    funding_interval_ms = 8 * timeframe_ms
    funding_cutoff_ms = end_ms - (2 * funding_interval_ms)
    funding_rows = []
    current_funding = start_ms - (start_ms % funding_interval_ms)
    while current_funding < funding_cutoff_ms:
        if current_funding >= start_ms:
            funding_rows.append(
                {
                    "symbol": "SOLUSDT",
                    "funding_time": current_funding,
                    "funding_rate": 0.0001,
                    "mark_price": 100.0,
                }
            )
        current_funding += funding_interval_ms
    repository.upsert_funding_rates(funding_rows)

    class TailOnlyService:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self) -> "TailOnlyService":
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def fetch_klines(self, symbol: str, timeframe: str, start_ms: int, end_ms: int) -> list[dict]:
            kline_calls.append((start_ms, end_ms))
            rows = []
            current = start_ms
            price = 100.0 + ((start_ms - int(fetch_start.value // 1_000_000)) // timeframe_ms)
            while current < end_ms:
                rows.append(
                    {
                        "symbol": symbol,
                        "timeframe": timeframe,
                        "open_time": current,
                        "close_time": current + timeframe_ms - 1,
                        "open": price,
                        "high": price + 2.0,
                        "low": price - 2.0,
                        "close": price + 1.0,
                        "volume": 1000.0 + price,
                        "quote_volume": 2000.0 + price,
                        "trade_count": 100,
                        "taker_base_volume": 500.0,
                        "taker_quote_volume": 1000.0,
                    }
                )
                current += timeframe_ms
                price += 1.0
            return rows

        def fetch_funding_rates(self, symbol: str, start_ms: int, end_ms: int) -> list[dict]:
            funding_calls.append((start_ms, end_ms))
            rows = []
            current = start_ms - (start_ms % funding_interval_ms)
            while current < end_ms:
                if current >= start_ms:
                    rows.append(
                        {
                            "symbol": symbol,
                            "funding_time": current,
                            "funding_rate": 0.0001,
                            "mark_price": 100.0,
                        }
                    )
                current += funding_interval_ms
            return rows

    monkeypatch.setattr("src.etl.BinanceFuturesKlinesService", TailOnlyService)

    run_etl(config_path)

    assert kline_calls == [(cutoff_ms, end_ms)]
    assert funding_calls == [(funding_rows[-1]["funding_time"] + 1, end_ms)]


def test_label_builder_requires_explicit_entry_mode() -> None:
    frame = pd.DataFrame(
        {
            "open": [100.0, 101.0, 102.0],
            "high": [101.0, 102.0, 103.0],
            "low": [99.0, 100.0, 101.0],
            "close": [100.5, 101.5, 102.5],
            "atr_14": [1.0, 1.0, 1.0],
        }
    )

    try:
        build_labels_single_symbol(frame)
    except ValueError as exc:
        assert "entry_mode must be provided explicitly" in str(exc)
    else:
        raise AssertionError("build_labels_single_symbol should require explicit entry_mode")


def test_label_builder_builds_long_ok_and_keeps_tail_nan() -> None:
    frame = pd.DataFrame(
        {
            "open": [100.0, 101.0, 101.0, 100.0],
            "high": [101.0, 102.0, 101.4, 101.2],
            "low": [99.0, 99.5, 100.5, 98.5],
            "close": [100.0, 101.0, 101.0, 100.0],
            "atr_14": [1.0, 1.0, 1.0, 1.0],
        }
    )

    labeled = build_labels_single_symbol(frame, horizon=2, entry_mode="close")

    assert labeled.loc[0, "mfe_h_atr"] == pytest.approx(2.0)
    assert labeled.loc[0, "mae_h_atr"] == pytest.approx(0.5)
    assert labeled.loc[0, "long_ok"] == 1.0
    assert labeled.loc[1, "long_ok"] == 0.0
    assert pd.isna(labeled.loc[2, "long_ok"])
    assert pd.isna(labeled.loc[3, "long_ok"])


def test_label_builder_builds_execution_aware_triple_barrier_labels() -> None:
    def build_case(frame: pd.DataFrame) -> pd.DataFrame:
        return build_labels_single_symbol(
            frame,
            horizon=2,
            entry_mode="next_open",
            tp_atr_multiple=1.0,
            sl_atr_multiple=1.0,
            fee_bps=10.0,
        )

    tp_case = pd.DataFrame(
        {
            "open": [99.0, 100.0, 100.5],
            "high": [99.5, 101.4, 100.9],
            "low": [98.5, 99.4, 99.8],
            "close": [99.2, 100.8, 100.6],
            "atr_14": [1.0, 1.0, 1.0],
        }
    )
    tp_labeled = build_case(tp_case)
    assert tp_labeled.loc[0, "tp_hit_before_sl"] == 1.0
    assert tp_labeled.loc[0, "exit_reason"] == "tp"
    assert tp_labeled.loc[0, "bars_to_exit"] == 1
    assert tp_labeled.loc[0, "trade_return_gross"] == pytest.approx(0.01)
    assert tp_labeled.loc[0, "trade_return_net"] == pytest.approx(0.00799)
    assert tp_labeled.loc[0, "realized_return_atr"] == pytest.approx(1.0)

    sl_case = pd.DataFrame(
        {
            "open": [99.0, 100.0, 100.0],
            "high": [99.5, 100.4, 100.3],
            "low": [98.5, 98.9, 99.2],
            "close": [99.1, 99.3, 99.8],
            "atr_14": [1.0, 1.0, 1.0],
        }
    )
    sl_labeled = build_case(sl_case)
    assert sl_labeled.loc[0, "tp_hit_before_sl"] == 0.0
    assert sl_labeled.loc[0, "exit_reason"] == "sl"
    assert sl_labeled.loc[0, "bars_to_exit"] == 1
    assert sl_labeled.loc[0, "trade_return_gross"] == pytest.approx(-0.01)
    assert sl_labeled.loc[0, "realized_return_atr"] == pytest.approx(-1.0)

    timeout_case = pd.DataFrame(
        {
            "open": [99.0, 100.0, 100.2],
            "high": [99.5, 100.4, 100.8],
            "low": [98.5, 99.2, 99.4],
            "close": [99.0, 100.1, 100.5],
            "atr_14": [1.0, 1.0, 1.0],
        }
    )
    timeout_labeled = build_case(timeout_case)
    assert timeout_labeled.loc[0, "tp_hit_before_sl"] == 0.0
    assert timeout_labeled.loc[0, "exit_reason"] == "timeout"
    assert timeout_labeled.loc[0, "bars_to_exit"] == 2
    assert timeout_labeled.loc[0, "trade_return_gross"] == pytest.approx(0.005)
    assert timeout_labeled.loc[0, "trade_return_net"] == pytest.approx(0.002995)
    assert timeout_labeled.loc[0, "realized_return_atr"] == pytest.approx(0.5)

    ambiguous_case = pd.DataFrame(
        {
            "open": [99.0, 100.0, 100.1],
            "high": [99.5, 101.2, 100.2],
            "low": [98.5, 98.8, 99.7],
            "close": [99.1, 100.0, 100.0],
            "atr_14": [1.0, 1.0, 1.0],
        }
    )
    ambiguous_labeled = build_case(ambiguous_case)
    assert ambiguous_labeled.loc[0, "tp_hit_before_sl"] == 0.0
    assert ambiguous_labeled.loc[0, "exit_reason"] == "sl"
    assert ambiguous_labeled.loc[0, "trade_return_gross"] == pytest.approx(-0.01)


def test_htf_features_join_last_closed_4h_bar_without_lookahead() -> None:
    rows = []
    start = pd.Timestamp("2024-01-01T00:00:00Z")
    for hour in range(320):
        ts = start + pd.Timedelta(hours=hour)
        price = 100.0 + hour
        rows.append(
            {
                "timestamp": ts,
                "open_time": int(ts.value // 1_000_000),
                "close_time": int((ts + pd.Timedelta(hours=1) - pd.Timedelta(milliseconds=1)).value // 1_000_000),
                "open": price,
                "high": price + 1.0,
                "low": price - 1.0,
                "close": price + 0.5,
                "volume": 1000.0,
            }
        )

    frame = pd.DataFrame(rows).set_index("timestamp", drop=False)
    featured = build_features_single_symbol(frame)

    manual_htf = (
        frame[["open", "high", "low", "close", "volume"]]
        .resample("4h", label="left", closed="left")
        .agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
    )
    manual_htf["row_count"] = frame["close"].resample("4h", label="left", closed="left").count()
    manual_htf = manual_htf.loc[manual_htf["row_count"] == 4].copy()
    manual_htf["htf_ret_3"] = manual_htf["close"].pct_change(3)

    target_ts = pd.Timestamp("2024-01-12T15:00:00Z")
    expected_htf_ts = pd.Timestamp("2024-01-12T12:00:00Z")

    assert featured.loc[target_ts, "htf_ret_3"] == pytest.approx(manual_htf.loc[expected_htf_ts, "htf_ret_3"])


def test_attach_setup_candidates_assigns_expected_setup_types() -> None:
    frame = pd.DataFrame(
        [
            {
                "dist_to_breakout_high_20_atr": 0.2,
                "close_pos_in_20_range": 0.8,
                "htf_ret_12": 0.12,
                "htf_ema20_ema50_spread_atr": 0.25,
                "volume_ratio_5_20": 1.2,
                "volume_zscore_20": 0.0,
                "ret_3": 0.01,
                "close_pos_in_bar": 0.8,
                "ema20_ema50_spread_atr": 0.1,
                "dist_to_ema20_atr": 0.6,
                "ret_1": 0.01,
                "range_compression_10_50": 0.95,
                "volatility_ratio": 1.0,
                "bar_range_atr": 1.4,
            },
            {
                "dist_to_breakout_high_20_atr": 1.2,
                "close_pos_in_20_range": 0.55,
                "htf_ret_12": 0.10,
                "htf_ema20_ema50_spread_atr": 0.2,
                "volume_ratio_5_20": 1.0,
                "volume_zscore_20": 0.0,
                "ret_3": -0.01,
                "close_pos_in_bar": 0.45,
                "ema20_ema50_spread_atr": 0.12,
                "dist_to_ema20_atr": 0.05,
                "ret_1": -0.01,
                "range_compression_10_50": 0.92,
                "volatility_ratio": 1.0,
                "bar_range_atr": 1.3,
            },
            {
                "dist_to_breakout_high_20_atr": 0.7,
                "close_pos_in_20_range": 0.2,
                "htf_ret_12": -0.02,
                "htf_ema20_ema50_spread_atr": 0.02,
                "volume_ratio_5_20": 1.0,
                "volume_zscore_20": 0.0,
                "ret_3": 0.0,
                "close_pos_in_bar": 0.72,
                "ema20_ema50_spread_atr": -0.05,
                "dist_to_ema20_atr": 1.0,
                "ret_1": -0.05,
                "range_compression_10_50": 0.7,
                "volatility_ratio": 0.8,
                "bar_range_atr": 0.9,
            },
            {
                "dist_to_breakout_high_20_atr": 1.5,
                "close_pos_in_20_range": 0.25,
                "htf_ret_12": -0.05,
                "htf_ema20_ema50_spread_atr": -0.1,
                "volume_ratio_5_20": 0.9,
                "volume_zscore_20": -0.4,
                "ret_3": -0.02,
                "close_pos_in_bar": 0.35,
                "ema20_ema50_spread_atr": -0.1,
                "dist_to_ema20_atr": 1.2,
                "ret_1": -0.04,
                "range_compression_10_50": 1.1,
                "volatility_ratio": 1.2,
                "bar_range_atr": 1.6,
            },
        ]
    )

    featured = _attach_setup_candidates(frame)

    assert featured["candidate_breakout"].tolist() == [True, False, False, False]
    assert featured["candidate_pullback"].tolist() == [False, True, False, False]
    assert featured["candidate_squeeze"].tolist() == [False, False, True, False]
    assert featured["is_candidate"].tolist() == [True, True, True, False]
    assert featured["setup_type"].tolist() == ["breakout", "pullback", "squeeze", "none"]


def test_attach_market_and_cross_sectional_features_is_timestamp_local() -> None:
    timestamps = pd.to_datetime(
        [
            "2024-01-01T00:00:00Z",
            "2024-01-01T00:00:00Z",
            "2024-01-01T00:00:00Z",
            "2024-01-01T01:00:00Z",
            "2024-01-01T01:00:00Z",
            "2024-01-01T01:00:00Z",
        ],
        utc=True,
    )
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BTCUSDT", "ETHUSDT", "SOLUSDT"]
    ret_1 = [0.01, 0.02, 0.03, -0.02, 0.01, 0.04]
    volume = [1000.0, 1500.0, 800.0, 1200.0, 900.0, 1800.0]
    breakout_dist = [0.40, 0.20, 0.60, 0.80, 0.30, 0.10]
    funding = [0.0001, 0.0002, 0.00005, -0.0001, 0.0003, 0.0000]
    close = [100.0, 110.0, 120.0, 101.0, 111.0, 121.0]
    ema20 = [99.0, 109.0, 121.0, 102.0, 110.0, 120.0]
    ema50 = [98.0, 108.0, 119.0, 103.0, 109.0, 119.0]

    rows = []
    for idx, ts in enumerate(timestamps):
        row = {column: 0.0 for column in get_feature_columns()}
        row.update(
            {
                "timestamp": ts,
                "symbol": symbols[idx],
                "close": close[idx],
                "volume": volume[idx],
                "ret_1": ret_1[idx],
                "ret_3": ret_1[idx] * 2.0,
                "ret_12": ret_1[idx] * 3.0,
                "volatility_ratio": 1.0 + idx,
                "dist_to_ema20_atr": 0.1 * (idx + 1),
                "ema_20": ema20[idx],
                "ema_50": ema50[idx],
                "dist_to_breakout_high_20_atr": breakout_dist[idx],
                "funding_rate_last": funding[idx],
                "features_ready": True,
            }
        )
        rows.append(row)

    frame = pd.DataFrame(rows)
    featured = attach_market_and_cross_sectional_features(
        frame,
        enable_market_features=True,
        enable_cross_sectional_features=True,
    )

    eth_t0 = featured.loc[
        (featured["timestamp"] == timestamps[1]) & (featured["symbol"] == "ETHUSDT")
    ].iloc[0]
    btc_t1 = featured.loc[
        (featured["timestamp"] == timestamps[3]) & (featured["symbol"] == "BTCUSDT")
    ].iloc[0]

    assert eth_t0["btc_ret_1"] == pytest.approx(0.01)
    assert eth_t0["universe_median_ret_1"] == pytest.approx(0.02)
    assert eth_t0["fraction_symbols_above_ema20"] == pytest.approx(2 / 3)
    assert eth_t0["fraction_symbols_above_ema50"] == pytest.approx(1.0)
    assert eth_t0["fraction_symbols_near_breakout"] == pytest.approx(1.0)
    assert eth_t0["hour_of_day"] == 0.0
    assert eth_t0["day_of_week"] == 0.0
    assert eth_t0["ret_1_rank_pct"] == pytest.approx(2 / 3)
    assert eth_t0["volume_rank_pct"] == pytest.approx(1.0)
    assert eth_t0["breakout_proximity_rank_pct"] == pytest.approx(1.0)
    assert eth_t0["funding_rate_rank_pct"] == pytest.approx(1.0)
    assert eth_t0["ret_1_minus_btc_ret_1"] == pytest.approx(0.01)
    assert eth_t0["ret_1_minus_universe_median_ret_1"] == pytest.approx(0.0)

    assert btc_t1["btc_ret_1"] == pytest.approx(-0.02)
    assert btc_t1["universe_median_ret_1"] == pytest.approx(0.01)
    assert btc_t1["ret_1_rank_pct"] == pytest.approx(1 / 3)


def test_build_features_single_symbol_computes_support_resistance_beta_features() -> None:
    timestamps = pd.date_range("2024-01-01", periods=60, freq="h", tz="UTC")
    frame = pd.DataFrame(
        {
            "symbol": ["SOLUSDT"] * len(timestamps),
            "timestamp": timestamps,
            "open": np.linspace(100.0, 120.0, len(timestamps)),
            "high": np.linspace(101.0, 121.0, len(timestamps)),
            "low": np.linspace(99.0, 119.0, len(timestamps)),
            "close": np.linspace(100.5, 120.5, len(timestamps)),
            "volume": np.linspace(1000.0, 1600.0, len(timestamps)),
        }
    )

    featured = build_features_single_symbol(frame)

    assert "dist_to_support_50_atr" in featured.columns
    assert "dist_to_resistance_50_atr" in featured.columns
    assert pd.notna(featured["dist_to_resistance_50_atr"].iloc[-1])
    assert pd.notna(featured["dist_to_support_50_atr"].iloc[-1])
    assert featured["dist_to_resistance_50_atr"].iloc[-1] >= 0.0
    assert featured["dist_to_support_50_atr"].iloc[-1] >= 0.0
