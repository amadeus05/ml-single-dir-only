from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.backtest import (
    BacktestConfig,
    _attach_trade_reports,
    _attach_execution_columns,
    _attach_selection_columns,
    _build_selection_diagnostics,
    _filter_excluded_symbols,
    _filter_inference_candidate_rows,
    _filter_supported_inference_rows,
    _simulate_backtest,
    _summarize_trades,
)
from src.label_builder import build_labels_single_symbol


def test_backtest_shared_clock_uses_triple_barrier_execution() -> None:
    timestamps = pd.to_datetime(
        [
            "2024-01-01T00:00:00Z",
            "2024-01-01T01:00:00Z",
            "2024-01-01T02:00:00Z",
        ],
        utc=True,
    )

    frame = pd.DataFrame(
        [
            {
                "symbol": "AAAUSDT",
                "timestamp": timestamps[0],
                "close_time": int((timestamps[0] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 99.0,
                "high": 99.5,
                "low": 98.5,
                "close": 99.2,
                "atr_14": 1.0,
                "pred_primary": 0.90,
                "pred_secondary": 2.0,
            },
            {
                "symbol": "AAAUSDT",
                "timestamp": timestamps[1],
                "close_time": int((timestamps[1] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 100.0,
                "high": 101.4,
                "low": 99.4,
                "close": 100.8,
                "atr_14": 1.0,
                "pred_primary": 0.10,
                "pred_secondary": 1.0,
            },
            {
                "symbol": "AAAUSDT",
                "timestamp": timestamps[2],
                "close_time": int((timestamps[2] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 100.6,
                "high": 100.8,
                "low": 100.0,
                "close": 100.4,
                "atr_14": 1.0,
                "pred_primary": 0.10,
                "pred_secondary": 1.0,
            },
            {
                "symbol": "BBBUSDT",
                "timestamp": timestamps[0],
                "close_time": int((timestamps[0] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 199.0,
                "high": 199.5,
                "low": 198.5,
                "close": 199.1,
                "atr_14": 1.0,
                "pred_primary": 0.80,
                "pred_secondary": 3.0,
            },
            {
                "symbol": "BBBUSDT",
                "timestamp": timestamps[1],
                "close_time": int((timestamps[1] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 199.5,
                "high": 200.0,
                "low": 199.2,
                "close": 199.6,
                "atr_14": 1.0,
                "pred_primary": 0.95,
                "pred_secondary": 4.0,
            },
            {
                "symbol": "BBBUSDT",
                "timestamp": timestamps[2],
                "close_time": int((timestamps[2] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 200.0,
                "high": 200.3,
                "low": 198.8,
                "close": 199.2,
                "atr_14": 1.0,
                "pred_primary": 0.20,
                "pred_secondary": 1.0,
            },
        ]
    )

    config = BacktestConfig(
        initial_balance=100.0,
        risk_per_trade=0.10,
        leverage=1.0,
        commission_rate=0.0,
        fee_bps=0.0,
        slippage_rate=0.0,
        max_positions=1,
        max_concurrent_positions=1,
        holding_period_bars=1,
        tp_atr_multiple=1.0,
        sl_atr_multiple=1.0,
        primary_score_min=0.50,
        secondary_score_min=1.50,
        portfolio_mode="baseline",
    )

    scored = _attach_execution_columns(frame, config)
    scored = _attach_selection_columns(scored, config)
    trades = _simulate_backtest(scored, config)
    diagnostics = _build_selection_diagnostics(scored, config)
    summary = _summarize_trades(trades, config, selection_diagnostics=diagnostics)

    assert len(trades) == 2
    assert trades.loc[0, "symbol"] == "AAAUSDT"
    assert trades.loc[0, "direction"] == "long"
    assert trades.loc[0, "pred_primary"] == 0.90
    assert trades.loc[0, "selection_mode"] == "threshold"
    assert trades.loc[0, "selection_score"] == pytest.approx(0.90)
    assert trades.loc[0, "portfolio_mode"] == "baseline"
    assert trades.loc[0, "primary_score_min"] == 0.50
    assert trades.loc[0, "secondary_score_min"] == 1.50
    assert trades.loc[0, "exit_reason"] == "tp"
    assert trades.loc[0, "gross_return"] == pytest.approx(0.01)
    assert trades.loc[0, "net_return"] == pytest.approx(0.01)
    assert trades.loc[0, "holding_bars"] == 1
    assert trades.loc[0, "realized_return_atr"] == pytest.approx(1.0)

    assert trades.loc[1, "symbol"] == "BBBUSDT"
    assert trades.loc[1, "pred_primary"] == 0.95
    assert trades.loc[1, "exit_reason"] == "sl"
    assert trades.loc[1, "gross_return"] == pytest.approx(-0.005)
    assert trades.loc[1, "holding_bars"] == 1
    assert trades.loc[0, "balance_after"] > trades.loc[0, "balance_before"]
    assert trades.loc[1, "balance_after"] < trades.loc[1, "balance_before"]

    assert summary["trade_count"] == 2
    assert summary["wins"] == 1
    assert summary["losses"] == 1
    assert summary["long"]["trades"] == 2
    assert summary["long"]["wins"] == 1
    assert summary["long"]["losses"] == 1
    assert summary["short"]["trades"] == 0
    assert summary["selection"]["selection_mode"] == "threshold"
    assert summary["selection"]["portfolio_mode"] == "baseline"
    assert "score_percentiles" in summary["selection_diagnostics"]
    assert "equity_curve_summary" in summary
    assert summary["pnl_by_symbol"]
    assert summary["pnl_by_setup_type"]
    assert "monthly_summary" in summary


def test_backtest_execution_matches_label_builder_on_same_row() -> None:
    timestamps = pd.to_datetime(
        [
            "2024-01-01T00:00:00Z",
            "2024-01-01T01:00:00Z",
            "2024-01-01T02:00:00Z",
        ],
        utc=True,
    )

    frame = pd.DataFrame(
        {
            "symbol": ["AAAUSDT", "AAAUSDT", "AAAUSDT"],
            "timestamp": timestamps,
            "close_time": [
                int((timestamps[0] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                int((timestamps[1] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                int((timestamps[2] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
            ],
            "open": [99.0, 100.0, 100.2],
            "high": [99.4, 100.4, 100.8],
            "low": [98.5, 99.2, 99.4],
            "close": [99.0, 100.1, 100.5],
            "atr_14": [1.0, 1.0, 1.0],
            "pred_primary": [0.90, 0.10, 0.10],
            "pred_secondary": [2.0, 1.0, 1.0],
        }
    )

    config = BacktestConfig(
        commission_rate=0.0,
        fee_bps=10.0,
        slippage_rate=0.0,
        holding_period_bars=2,
        tp_atr_multiple=1.0,
        sl_atr_multiple=1.0,
        log_trade_events=False,
    )

    labeled = build_labels_single_symbol(
        frame,
        horizon=2,
        entry_mode="next_open",
        tp_atr_multiple=1.0,
        sl_atr_multiple=1.0,
        fee_bps=10.0,
    )
    scored = _attach_execution_columns(frame, config)
    scored = _attach_selection_columns(scored, config)

    assert scored.loc[0, "exit_reason"] == labeled.loc[0, "exit_reason"]
    assert scored.loc[0, "gross_return"] == pytest.approx(labeled.loc[0, "trade_return_gross"])
    assert scored.loc[0, "net_return"] == pytest.approx(labeled.loc[0, "trade_return_net"])
    assert scored.loc[0, "holding_bars"] == labeled.loc[0, "bars_to_exit"]
    assert scored.loc[0, "realized_return_atr"] == pytest.approx(labeled.loc[0, "realized_return_atr"])


def test_backtest_generates_trade_html_reports(tmp_path) -> None:
    timestamps = pd.to_datetime(
        [
            "2024-01-01T00:00:00Z",
            "2024-01-01T01:00:00Z",
            "2024-01-01T02:00:00Z",
        ],
        utc=True,
    )

    frame = pd.DataFrame(
        {
            "symbol": ["AAAUSDT", "AAAUSDT", "AAAUSDT"],
            "timestamp": timestamps,
            "close_time": [
                int((timestamps[0] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                int((timestamps[1] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                int((timestamps[2] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
            ],
            "open": [99.0, 100.0, 100.2],
            "high": [99.4, 101.2, 101.4],
            "low": [98.5, 99.4, 100.0],
            "close": [99.0, 100.9, 101.0],
            "volume": [10.0, 12.0, 11.0],
            "atr_14": [1.0, 1.0, 1.0],
            "pred_primary": [0.90, 0.10, 0.10],
            "pred_secondary": [2.0, 1.0, 1.0],
        }
    )

    config = BacktestConfig(
        output_dir=tmp_path / "backtest_reports",
        commission_rate=0.0,
        fee_bps=0.0,
        slippage_rate=0.0,
        holding_period_bars=2,
        tp_atr_multiple=1.0,
        sl_atr_multiple=1.0,
        primary_score_min=0.50,
        secondary_score_min=1.0,
        portfolio_mode="baseline",
        generate_trade_reports=True,
        trade_report_lookback_bars=50,
        log_trade_events=False,
    )

    scored = _attach_execution_columns(frame, config)
    scored = _attach_selection_columns(scored, config)
    trades = _simulate_backtest(scored, config)

    first_report_dir = config.output_dir / "trade_reports"
    first_report_dir.mkdir(parents=True, exist_ok=True)
    stale_file = first_report_dir / "stale.html"
    stale_file.write_text("old", encoding="utf-8")

    trades_with_reports = _attach_trade_reports(scored, trades, config)

    assert len(trades_with_reports) == 1
    assert stale_file.exists() is False
    report_path = str(pd.Series(trades_with_reports["report_path"]).iloc[0])
    assert isinstance(report_path, str)
    assert report_path.endswith(".html")
    assert Path(report_path).exists()
    html = Path(report_path).read_text(encoding="utf-8")
    assert "lightweight-charts" in html
    assert "ENTRY" in html
    assert "TP" in html or "SL" in html


def test_backtest_top_k_selection_limits_entries_per_timestamp() -> None:
    timestamps = pd.to_datetime(
        [
            "2024-01-01T00:00:00Z",
            "2024-01-01T01:00:00Z",
            "2024-01-01T02:00:00Z",
        ],
        utc=True,
    )
    rows = []
    for symbol, primary, secondary, entry_open in [
        ("AAAUSDT", 0.95, 2.5, 100.0),
        ("BBBUSDT", 0.85, 2.0, 110.0),
        ("CCCUSDT", 0.75, 1.5, 120.0),
    ]:
        rows.extend(
            [
                {
                    "symbol": symbol,
                    "timestamp": timestamps[0],
                    "close_time": int((timestamps[0] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                    "open": entry_open - 1.0,
                    "high": entry_open - 0.5,
                    "low": entry_open - 1.5,
                    "close": entry_open - 0.8,
                    "atr_14": 1.0,
                    "pred_primary": primary,
                    "pred_secondary": secondary,
                },
                {
                    "symbol": symbol,
                    "timestamp": timestamps[1],
                    "close_time": int((timestamps[1] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                    "open": entry_open,
                    "high": entry_open + 0.4,
                    "low": entry_open - 0.4,
                    "close": entry_open + 0.1,
                    "atr_14": 1.0,
                    "pred_primary": 0.1,
                    "pred_secondary": 0.1,
                },
                {
                    "symbol": symbol,
                    "timestamp": timestamps[2],
                    "close_time": int((timestamps[2] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                    "open": entry_open + 0.1,
                    "high": entry_open + 0.2,
                    "low": entry_open - 0.2,
                    "close": entry_open + 0.05,
                    "atr_14": 1.0,
                    "pred_primary": 0.1,
                    "pred_secondary": 0.1,
                },
            ]
        )

    frame = pd.DataFrame(rows)
    config = BacktestConfig(
        commission_rate=0.0,
        fee_bps=0.0,
        slippage_rate=0.0,
        holding_period_bars=1,
        tp_atr_multiple=1.0,
        sl_atr_multiple=1.0,
        max_positions=3,
        max_concurrent_positions=3,
        selection_mode="top_k",
        top_k_per_timestamp=2,
        min_probability=0.70,
        min_predicted_return=1.0,
        portfolio_mode="baseline",
        log_trade_events=False,
    )

    scored = _attach_selection_columns(_attach_execution_columns(frame, config), config)
    trades = _simulate_backtest(scored, config)

    assert trades["symbol"].tolist() == ["AAAUSDT", "BBBUSDT"]


def test_backtest_filters_unseen_symbols_for_inference() -> None:
    frame = pd.DataFrame(
        {
            "symbol": ["AAAUSDT", "NEWUSDT", "BBBUSDT"],
            "timestamp": pd.to_datetime(
                [
                    "2024-01-01T00:00:00Z",
                    "2024-01-01T00:00:00Z",
                    "2024-01-01T00:00:00Z",
                ],
                utc=True,
            ),
            "ret_1": [0.1, 0.2, 0.3],
        }
    )
    trainer = SimpleNamespace(
        config=SimpleNamespace(include_symbol_id=True, symbol_col="symbol"),
        symbol_mapping_={"AAAUSDT": 0, "BBBUSDT": 1},
    )

    filtered = _filter_supported_inference_rows(
        frame,
        trainer=trainer,
        target_name="mfe_ge_1_5",
    )

    assert filtered["symbol"].tolist() == ["AAAUSDT", "BBBUSDT"]


def test_backtest_filters_excluded_symbols_from_rows() -> None:
    frame = pd.DataFrame(
        {
            "symbol": ["BTCUSDT", "ETHUSDT", "BTCUSDT", "SOLUSDT"],
            "timestamp": pd.to_datetime(
                [
                    "2024-01-01T00:00:00Z",
                    "2024-01-01T00:00:00Z",
                    "2024-01-01T01:00:00Z",
                    "2024-01-01T01:00:00Z",
                ],
                utc=True,
            ),
        }
    )

    filtered = _filter_excluded_symbols(frame, excluded_symbols=["BTCUSDT"])

    assert filtered["symbol"].tolist() == ["ETHUSDT", "SOLUSDT"]


def test_backtest_composite_rank_prefers_joint_probability_and_return_rank() -> None:
    timestamps = pd.to_datetime(
        [
            "2024-01-01T00:00:00Z",
            "2024-01-01T01:00:00Z",
            "2024-01-01T02:00:00Z",
        ],
        utc=True,
    )
    rows = []
    for symbol, primary, secondary, entry_open in [
        ("AAAUSDT", 0.95, 0.5, 100.0),
        ("BBBUSDT", 0.90, 3.0, 110.0),
        ("CCCUSDT", 0.70, 2.0, 120.0),
        ("DDDUSDT", 0.60, 1.0, 130.0),
    ]:
        rows.extend(
            [
                {
                    "symbol": symbol,
                    "timestamp": timestamps[0],
                    "close_time": int((timestamps[0] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                    "open": entry_open - 1.0,
                    "high": entry_open - 0.5,
                    "low": entry_open - 1.5,
                    "close": entry_open - 0.8,
                    "atr_14": 1.0,
                    "pred_primary": primary,
                    "pred_secondary": secondary,
                },
                {
                    "symbol": symbol,
                    "timestamp": timestamps[1],
                    "close_time": int((timestamps[1] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                    "open": entry_open,
                    "high": entry_open + 0.4,
                    "low": entry_open - 0.4,
                    "close": entry_open + 0.1,
                    "atr_14": 1.0,
                    "pred_primary": 0.1,
                    "pred_secondary": 0.1,
                },
                {
                    "symbol": symbol,
                    "timestamp": timestamps[2],
                    "close_time": int((timestamps[2] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                    "open": entry_open + 0.1,
                    "high": entry_open + 0.2,
                    "low": entry_open - 0.2,
                    "close": entry_open + 0.05,
                    "atr_14": 1.0,
                    "pred_primary": 0.1,
                    "pred_secondary": 0.1,
                },
            ]
        )

    frame = pd.DataFrame(rows)
    config = BacktestConfig(
        commission_rate=0.0,
        fee_bps=0.0,
        slippage_rate=0.0,
        holding_period_bars=1,
        tp_atr_multiple=1.0,
        sl_atr_multiple=1.0,
        max_positions=1,
        max_concurrent_positions=1,
        selection_mode="composite_rank",
        composite_formula="rank_sum",
        top_k_per_timestamp=1,
        min_probability=0.50,
        min_predicted_return=0.0,
        portfolio_mode="baseline",
        log_trade_events=False,
    )

    scored = _attach_selection_columns(_attach_execution_columns(frame, config), config)
    trades = _simulate_backtest(scored, config)

    assert trades.loc[0, "symbol"] == "BBBUSDT"
    bbb_score = scored.loc[
        (scored["timestamp"] == timestamps[0]) & (scored["symbol"] == "BBBUSDT"),
        "selection_score",
    ].iloc[0]
    aaa_score = scored.loc[
        (scored["timestamp"] == timestamps[0]) & (scored["symbol"] == "AAAUSDT"),
        "selection_score",
    ].iloc[0]
    assert bbb_score > aaa_score


def test_backtest_composite_product_uses_clipped_predicted_return() -> None:
    timestamps = pd.to_datetime(
        [
            "2024-01-01T00:00:00Z",
            "2024-01-01T01:00:00Z",
            "2024-01-01T02:00:00Z",
        ],
        utc=True,
    )

    frame = pd.DataFrame(
        [
            {
                "symbol": "AAAUSDT",
                "timestamp": timestamps[0],
                "close_time": int((timestamps[0] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 99.0,
                "high": 99.4,
                "low": 98.6,
                "close": 99.1,
                "atr_14": 1.0,
                "pred_primary": 0.60,
                "pred_secondary": 0.20,
            },
            {
                "symbol": "AAAUSDT",
                "timestamp": timestamps[1],
                "close_time": int((timestamps[1] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 100.0,
                "high": 100.3,
                "low": 99.7,
                "close": 100.1,
                "atr_14": 1.0,
                "pred_primary": 0.1,
                "pred_secondary": 0.1,
            },
            {
                "symbol": "AAAUSDT",
                "timestamp": timestamps[2],
                "close_time": int((timestamps[2] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 100.1,
                "high": 100.2,
                "low": 99.9,
                "close": 100.0,
                "atr_14": 1.0,
                "pred_primary": 0.1,
                "pred_secondary": 0.1,
            },
            {
                "symbol": "BBBUSDT",
                "timestamp": timestamps[0],
                "close_time": int((timestamps[0] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 109.0,
                "high": 109.4,
                "low": 108.6,
                "close": 109.1,
                "atr_14": 1.0,
                "pred_primary": 0.45,
                "pred_secondary": 3.00,
            },
            {
                "symbol": "BBBUSDT",
                "timestamp": timestamps[1],
                "close_time": int((timestamps[1] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 110.0,
                "high": 110.3,
                "low": 109.7,
                "close": 110.1,
                "atr_14": 1.0,
                "pred_primary": 0.1,
                "pred_secondary": 0.1,
            },
            {
                "symbol": "BBBUSDT",
                "timestamp": timestamps[2],
                "close_time": int((timestamps[2] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 110.1,
                "high": 110.2,
                "low": 109.9,
                "close": 110.0,
                "atr_14": 1.0,
                "pred_primary": 0.1,
                "pred_secondary": 0.1,
            },
        ]
    )

    config = BacktestConfig(
        commission_rate=0.0,
        fee_bps=0.0,
        slippage_rate=0.0,
        holding_period_bars=1,
        tp_atr_multiple=1.0,
        sl_atr_multiple=1.0,
        selection_mode="composite_rank",
        composite_formula="probability_times_clipped_return",
        top_k_per_timestamp=1,
        min_probability=0.40,
        min_predicted_return=1.0,
        portfolio_mode="baseline",
        log_trade_events=False,
    )

    scored = _attach_selection_columns(_attach_execution_columns(frame, config), config)

    assert scored.loc[scored["symbol"] == "AAAUSDT", "selection_score"].iloc[0] == pytest.approx(0.60)
    assert scored.loc[scored["symbol"] == "BBBUSDT", "selection_score"].iloc[0] == pytest.approx(1.35)


def test_selection_diagnostics_report_buckets_and_monotonicity() -> None:
    scored = pd.DataFrame(
        {
            "selection_score": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "selection_eligible": [True, True, True, True, True, True],
            "gross_return": [0.00, 0.01, 0.02, 0.03, 0.04, 0.05],
            "net_return": [-0.01, 0.00, 0.01, 0.02, 0.03, 0.04],
        }
    )
    config = BacktestConfig(log_trade_events=False)

    diagnostics = _build_selection_diagnostics(scored, config)

    assert diagnostics["eligible_rows"] == 6
    assert "50" in diagnostics["score_percentiles"]
    assert len(diagnostics["bucket_report"]) >= 2
    assert diagnostics["monotonicity"]["net_return_non_decreasing"] is True


def test_backtest_candidate_only_filter_keeps_only_enabled_setups() -> None:
    frame = pd.DataFrame(
        {
            "symbol": ["AAAUSDT", "BBBUSDT", "CCCUSDT"],
            "candidate_breakout": [True, False, False],
            "candidate_pullback": [False, True, False],
            "candidate_squeeze": [False, False, False],
        }
    )

    filtered = _filter_inference_candidate_rows(frame, ["breakout"])

    assert filtered["symbol"].tolist() == ["AAAUSDT"]


def test_backtest_baseline_portfolio_applies_cooldown_and_one_position_per_symbol() -> None:
    timestamps = pd.to_datetime(
        [
            "2024-01-01T00:00:00Z",
            "2024-01-01T01:00:00Z",
            "2024-01-01T02:00:00Z",
            "2024-01-01T03:00:00Z",
            "2024-01-01T04:00:00Z",
        ],
        utc=True,
    )
    frame = pd.DataFrame(
        [
            {
                "symbol": "AAAUSDT",
                "timestamp": timestamps[0],
                "close_time": int((timestamps[0] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 99.0,
                "high": 99.5,
                "low": 98.5,
                "close": 99.2,
                "atr_14": 1.0,
                "pred_primary": 0.95,
                "pred_secondary": 2.0,
                "setup_type": "breakout",
            },
            {
                "symbol": "AAAUSDT",
                "timestamp": timestamps[1],
                "close_time": int((timestamps[1] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 100.0,
                "high": 101.2,
                "low": 99.7,
                "close": 100.8,
                "atr_14": 1.0,
                "pred_primary": 0.92,
                "pred_secondary": 2.0,
                "setup_type": "breakout",
            },
            {
                "symbol": "AAAUSDT",
                "timestamp": timestamps[2],
                "close_time": int((timestamps[2] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 100.8,
                "high": 101.0,
                "low": 100.1,
                "close": 100.6,
                "atr_14": 1.0,
                "pred_primary": 0.93,
                "pred_secondary": 2.0,
                "setup_type": "pullback",
            },
                {
                    "symbol": "AAAUSDT",
                    "timestamp": timestamps[3],
                "close_time": int((timestamps[3] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 100.5,
                "high": 100.8,
                "low": 100.1,
                "close": 100.4,
                "atr_14": 1.0,
                "pred_primary": 0.94,
                    "pred_secondary": 2.0,
                    "setup_type": "squeeze",
                },
                {
                    "symbol": "AAAUSDT",
                    "timestamp": timestamps[4],
                    "close_time": int((timestamps[4] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                    "open": 100.4,
                    "high": 100.6,
                    "low": 100.0,
                    "close": 100.5,
                    "atr_14": 1.0,
                    "pred_primary": 0.10,
                    "pred_secondary": 0.5,
                    "setup_type": "none",
                },
            ]
        )

    config = BacktestConfig(
        commission_rate=0.0,
        fee_bps=0.0,
        slippage_rate=0.0,
        holding_period_bars=1,
        tp_atr_multiple=1.0,
        sl_atr_multiple=1.0,
        selection_mode="top_k",
        top_k_per_timestamp=1,
        max_concurrent_positions=1,
        one_position_per_symbol=True,
        cooldown_bars_after_exit=1,
        portfolio_mode="baseline",
        log_trade_events=False,
    )

    scored = _attach_selection_columns(_attach_execution_columns(frame, config), config)
    trades = _simulate_backtest(scored, config)

    assert len(trades) == 2
    assert trades["setup_type"].tolist() == ["breakout", "squeeze"]


def test_backtest_baseline_sizing_uses_stop_distance() -> None:
    timestamps = pd.to_datetime(
        [
            "2024-01-01T00:00:00Z",
            "2024-01-01T01:00:00Z",
            "2024-01-01T02:00:00Z",
        ],
        utc=True,
    )
    frame = pd.DataFrame(
        [
            {
                "symbol": "AAAUSDT",
                "timestamp": timestamps[0],
                "close_time": int((timestamps[0] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 99.0,
                "high": 99.5,
                "low": 98.5,
                "close": 99.2,
                "atr_14": 1.0,
                "pred_primary": 0.95,
                "pred_secondary": 2.0,
                "setup_type": "breakout",
            },
            {
                "symbol": "AAAUSDT",
                "timestamp": timestamps[1],
                "close_time": int((timestamps[1] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 100.0,
                "high": 101.2,
                "low": 99.7,
                "close": 100.8,
                "atr_14": 1.0,
                "pred_primary": 0.1,
                "pred_secondary": 0.1,
                "setup_type": "breakout",
            },
            {
                "symbol": "AAAUSDT",
                "timestamp": timestamps[2],
                "close_time": int((timestamps[2] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 100.8,
                "high": 101.0,
                "low": 100.1,
                "close": 100.6,
                "atr_14": 1.0,
                "pred_primary": 0.1,
                "pred_secondary": 0.1,
                "setup_type": "breakout",
            },
            {
                "symbol": "BBBUSDT",
                "timestamp": timestamps[0],
                "close_time": int((timestamps[0] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 199.0,
                "high": 199.5,
                "low": 198.5,
                "close": 199.2,
                "atr_14": 4.0,
                "pred_primary": 0.90,
                "pred_secondary": 2.0,
                "setup_type": "pullback",
            },
            {
                "symbol": "BBBUSDT",
                "timestamp": timestamps[1],
                "close_time": int((timestamps[1] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 200.0,
                "high": 201.0,
                "low": 199.0,
                "close": 200.5,
                "atr_14": 4.0,
                "pred_primary": 0.1,
                "pred_secondary": 0.1,
                "setup_type": "pullback",
            },
            {
                "symbol": "BBBUSDT",
                "timestamp": timestamps[2],
                "close_time": int((timestamps[2] + pd.Timedelta(hours=1)).value // 1_000_000) - 1,
                "open": 200.5,
                "high": 200.8,
                "low": 199.9,
                "close": 200.1,
                "atr_14": 4.0,
                "pred_primary": 0.1,
                "pred_secondary": 0.1,
                "setup_type": "pullback",
            },
        ]
    )

    config = BacktestConfig(
        initial_balance=100.0,
        risk_per_trade=0.01,
        leverage=10.0,
        commission_rate=0.0,
        fee_bps=0.0,
        slippage_rate=0.0,
        holding_period_bars=1,
        tp_atr_multiple=1.0,
        sl_atr_multiple=1.0,
        selection_mode="top_k",
        top_k_per_timestamp=2,
        max_concurrent_positions=2,
        portfolio_mode="baseline",
        log_trade_events=False,
    )

    scored = _attach_selection_columns(_attach_execution_columns(frame, config), config)
    trades = _simulate_backtest(scored, config)

    aaa_qty = trades.loc[trades["symbol"] == "AAAUSDT", "quantity"].iloc[0]
    bbb_qty = trades.loc[trades["symbol"] == "BBBUSDT", "quantity"].iloc[0]

    assert aaa_qty > bbb_qty
