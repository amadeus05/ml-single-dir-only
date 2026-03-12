from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.trainer import (
    AblationConfig,
    FoldSpec,
    LightGBMTrainerV2,
    TargetSpec,
    TrainerConfig,
    load_train_bundle,
    run_ablation_study,
)


def _make_training_frame() -> pd.DataFrame:
    rows = []
    start = pd.Timestamp("2024-01-01T00:00:00Z")
    for i in range(240):
        ts = start + pd.Timedelta(hours=i)
        candidate_breakout = i % 6 == 0
        candidate_pullback = i % 6 == 1
        candidate_squeeze = i % 6 == 2
        setup_type = "none"
        if candidate_squeeze:
            setup_type = "squeeze"
        if candidate_pullback:
            setup_type = "pullback"
        if candidate_breakout:
            setup_type = "breakout"
        rows.append(
            {
                "timestamp": ts,
                "symbol": "SOLUSDT" if i % 2 == 0 else "ETHUSDT",
                "labels_ready": True,
                "ret_1": float(i % 5) / 10.0,
                "ret_3": float(i % 7) / 10.0,
                "ret_12": float(i % 11) / 10.0,
                "accel_3_12": float(i % 3) / 10.0,
                "close_pos_in_bar": 0.5,
                "body_frac": 0.4,
                "upper_wick_frac": 0.2,
                "lower_wick_frac": 0.2,
                "atr_14": 1.0 + (i % 5) * 0.1,
                "atr_norm": 0.01,
                "bar_range_atr": 1.2,
                "volatility_10": 0.02,
                "volatility_ratio": 1.1,
                "range_compression_10_50": 0.95,
                "volume_zscore_20": 0.1,
                "volume_ratio_5_20": 1.05,
                "signed_volume_pressure": 0.1,
                "close_pos_in_20_range": 0.6,
                "dist_to_breakout_high_20_atr": 0.3,
                "dist_to_ema20_atr": 0.2,
                "ema20_ema50_spread_atr": 0.1,
                "htf_ret_3": 0.05,
                "htf_ret_12": 0.08,
                "htf_atr_norm": 0.02,
                "htf_volatility_ratio": 1.0,
                "htf_range_compression_10_50": 0.97,
                "htf_close_pos_in_20_range": 0.55,
                "htf_dist_to_ema20_atr": 0.15,
                "htf_ema20_ema50_spread_atr": 0.12,
                "funding_rate_last": 0.0001,
                "funding_rate_abs": 0.0001,
                "funding_rate_zscore_30": 0.5,
                "btc_ret_1": 0.01,
                "btc_ret_3": 0.02,
                "btc_ret_12": 0.04,
                "btc_volatility_ratio": 1.1,
                "btc_dist_to_ema20_atr": 0.2,
                "universe_median_ret_1": 0.01,
                "fraction_symbols_above_ema20": 0.6,
                "fraction_symbols_above_ema50": 0.5,
                "fraction_symbols_near_breakout": 0.4,
                "hour_of_day": float(ts.hour),
                "day_of_week": float(ts.dayofweek),
                "ret_1_rank_pct": 0.5,
                "volume_rank_pct": 0.5,
                "breakout_proximity_rank_pct": 0.5,
                "funding_rate_rank_pct": 0.5,
                "ret_1_minus_btc_ret_1": float(i % 5) / 10.0 - 0.01,
                "ret_1_minus_universe_median_ret_1": float(i % 5) / 10.0 - 0.01,
                "candidate_breakout": candidate_breakout,
                "candidate_pullback": candidate_pullback,
                "candidate_squeeze": candidate_squeeze,
                "is_candidate": candidate_breakout or candidate_pullback or candidate_squeeze,
                "setup_type": setup_type,
                "tp_hit_before_sl": float(i % 3 == 0),
                "trade_return_net": 0.02 if i % 3 == 0 else -0.01,
                "dir_up_h": float(i % 2),
                "long_ok": float(i % 2),
            }
        )
    return pd.DataFrame(rows)


def test_load_train_bundle_reads_yaml(tmp_path: Path) -> None:
    config_path = tmp_path / "train.yaml"
    config_path.write_text(
        "\n".join(
            [
                "trainer:",
                '  dataset_path: "./data/features/features_1h.parquet"',
                '  output_dir: "./data/models/test_model"',
                "target:",
                '  name: "dir_up_h"',
                '  task_type: "classifier"',
                "fold:",
                '  train_start: "2024-01-01"',
                '  train_end: "2024-01-02"',
                '  valid_start: "2024-01-02"',
                '  valid_end: "2024-01-03"',
                '  test_start: "2024-01-03"',
                '  test_end: "2024-01-04"',
            ]
        ),
        encoding="utf-8",
    )

    trainer_config, targets, fold, folds = load_train_bundle(config_path)

    assert trainer_config.sample_ready_col == "labels_ready"
    assert targets[0].name == "dir_up_h"
    assert fold is not None
    assert folds is None


def test_load_train_bundle_can_generate_window_folds(tmp_path: Path) -> None:
    config_path = tmp_path / "train.yaml"
    config_path.write_text(
        "\n".join(
            [
                "trainer:",
                '  dataset_path: "./data/features/features_1h.parquet"',
                '  output_dir: "./data/models/test_model"',
                "targets:",
                '  - name: "dir_up_h"',
                '    task_type: "classifier"',
                "split:",
                '  start: "2024-01-01"',
                '  train_window: "3D"',
                '  valid_window: "2D"',
                '  test_window: "2D"',
                '  step_window: "2D"',
                "  purge_bars: 8",
                "  n_folds: 2",
            ]
        ),
        encoding="utf-8",
    )

    trainer_config, targets, fold, folds = load_train_bundle(config_path)

    assert targets[0].name == "dir_up_h"
    assert fold is None
    assert folds is not None
    assert len(folds) == 2
    assert trainer_config.purge_bars == 8


def test_resolved_feature_columns_can_exclude_atr_14(tmp_path: Path) -> None:
    config = TrainerConfig(
        dataset_path=tmp_path / "dataset.parquet",
        output_dir=tmp_path / "model",
        exclude_feature_columns=["atr_14"],
    )

    feature_columns = config.resolved_feature_columns()

    assert "atr_14" not in feature_columns
    assert "atr_norm" in feature_columns


def test_resolved_feature_columns_can_use_feature_groups(tmp_path: Path) -> None:
    config = TrainerConfig(
        dataset_path=tmp_path / "dataset.parquet",
        output_dir=tmp_path / "model",
        enabled_feature_groups=["base_price_features", "volume_features"],
    )

    feature_columns = config.resolved_feature_columns()

    assert "ret_1" in feature_columns
    assert "volume_zscore_20" in feature_columns
    assert "htf_ret_3" not in feature_columns
    assert "btc_ret_1" not in feature_columns


def test_resolved_feature_columns_can_include_beta_test_group(tmp_path: Path) -> None:
    config = TrainerConfig(
        dataset_path=tmp_path / "dataset.parquet",
        output_dir=tmp_path / "model",
        enabled_feature_groups=["base_price_features", "beta_test_features"],
    )

    feature_columns = config.resolved_feature_columns()

    assert "ret_1" in feature_columns
    assert "dist_to_support_50_atr" in feature_columns
    assert "dist_to_resistance_50_atr" in feature_columns
    assert "volume_zscore_20" not in feature_columns


def test_trainer_train_one_target_saves_artifacts(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.parquet"
    output_dir = tmp_path / "model"
    _make_training_frame().to_parquet(dataset_path, index=False)

    config = TrainerConfig(
        dataset_path=dataset_path,
        output_dir=output_dir,
        sample_ready_col="labels_ready",
        purge_bars=4,
        early_stopping_rounds=10,
        n_estimators=50,
    )
    target = TargetSpec(name="dir_up_h", task_type="classifier")
    fold = FoldSpec(
        train_start="2024-01-01",
        train_end="2024-01-06",
        valid_start="2024-01-06",
        valid_end="2024-01-09",
        test_start="2024-01-09",
        test_end="2024-01-11",
    )

    trainer = LightGBMTrainerV2(config)
    trainer.load_dataset()
    metrics = trainer.train_one_target(target=target, fold=fold, save=True)

    assert metrics["train_rows"] > 0
    assert metrics["valid_rows"] > 0
    assert metrics["test_rows"] > 0
    assert "top_10_hit_rate" in metrics["metrics_valid"]
    assert "top_20_avg_target" in metrics["metrics_valid"]
    assert "top_30_uplift_vs_baseline" in metrics["metrics_test"]
    assert (output_dir / "dir_up_h" / "model.joblib").exists()
    assert (output_dir / "dir_up_h" / "metadata.json").exists()
    assert (output_dir / "dir_up_h" / "feature_importance.csv").exists()
    assert metrics["split_report"]["purge_gaps"]["train_valid_bars"] >= config.purge_bars
    assert metrics["split_report"]["purge_gaps"]["valid_test_bars"] >= config.purge_bars
    assert metrics["dataset_summary"]["candidate_row_count"] > 0
    assert "breakout" in metrics["dataset_summary"]["setup_type_counts"]
    assert "target_balance_by_setup" in metrics["dataset_summary"]


def test_walk_forward_keeps_last_model_per_target(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.parquet"
    output_dir = tmp_path / "wf_model"
    _make_training_frame().to_parquet(dataset_path, index=False)

    config = TrainerConfig(
        dataset_path=dataset_path,
        output_dir=output_dir,
        sample_ready_col="labels_ready",
        purge_bars=4,
        early_stopping_rounds=5,
        n_estimators=20,
    )
    trainer = LightGBMTrainerV2(config)
    trainer.load_dataset()

    targets = [
        TargetSpec(name="dir_up_h", task_type="classifier"),
        TargetSpec(name="mfe_h_atr", task_type="regressor"),
    ]

    trainer.dataset_["mfe_h_atr"] = trainer.dataset_["ret_1"].astype(float)

    folds = [
        FoldSpec(
            train_start="2024-01-01",
            train_end="2024-01-04",
            valid_start="2024-01-04",
            valid_end="2024-01-06",
            test_start="2024-01-06",
            test_end="2024-01-08",
        ),
        FoldSpec(
            train_start="2024-01-01",
            train_end="2024-01-06",
            valid_start="2024-01-06",
            valid_end="2024-01-08",
            test_start="2024-01-08",
            test_end="2024-01-10",
        ),
    ]

    summary = trainer.walk_forward_folds(targets=targets, folds=folds, save=False)

    assert set(trainer.models_.keys()) == {"dir_up_h", "mfe_h_atr"}
    assert len(summary["targets"]["dir_up_h"]["folds"]) == 2
    assert len(summary["targets"]["mfe_h_atr"]["folds"]) == 2
    assert "split_report" in summary["targets"]["dir_up_h"]["folds"][0]
    assert "top_10_hit_rate" in summary["targets"]["dir_up_h"]["aggregate_test"]
    assert "top_10_avg_target" in summary["targets"]["mfe_h_atr"]["aggregate_test"]


def test_trainer_can_train_long_ok_classifier(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.parquet"
    output_dir = tmp_path / "long_ok_model"
    _make_training_frame().to_parquet(dataset_path, index=False)

    config = TrainerConfig(
        dataset_path=dataset_path,
        output_dir=output_dir,
        sample_ready_col="labels_ready",
        early_stopping_rounds=10,
        n_estimators=50,
    )
    target = TargetSpec(name="long_ok", task_type="classifier")
    fold = FoldSpec(
        train_start="2024-01-01",
        train_end="2024-01-06",
        valid_start="2024-01-06",
        valid_end="2024-01-09",
        test_start="2024-01-09",
        test_end="2024-01-11",
    )

    trainer = LightGBMTrainerV2(config)
    trainer.load_dataset()
    metrics = trainer.train_one_target(target=target, fold=fold, save=True)

    assert metrics["metrics_valid"]["baseline_hit_rate"] >= 0.0
    assert "top_10_hit_rate" in metrics["metrics_test"]
    assert (output_dir / "long_ok" / "model.joblib").exists()


def test_split_by_fold_enforces_purge_gap_without_overlap(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.parquet"
    output_dir = tmp_path / "purge_model"
    _make_training_frame().to_parquet(dataset_path, index=False)

    config = TrainerConfig(
        dataset_path=dataset_path,
        output_dir=output_dir,
        sample_ready_col="labels_ready",
        purge_bars=8,
    )
    trainer = LightGBMTrainerV2(config)
    df = trainer.load_dataset()
    target_df = trainer._prepare_target_frame(df, "dir_up_h")

    fold = FoldSpec(
        train_start="2024-01-01",
        train_end="2024-01-04",
        valid_start="2024-01-04",
        valid_end="2024-01-06",
        test_start="2024-01-06",
        test_end="2024-01-08",
    )

    train_df, valid_df, test_df, split_report = trainer._split_by_fold_with_report(target_df, fold)

    assert train_df["timestamp"].max() < valid_df["timestamp"].min()
    assert valid_df["timestamp"].max() < test_df["timestamp"].min()
    assert split_report["purge_gaps"]["train_valid_bars"] >= 8
    assert split_report["purge_gaps"]["valid_test_bars"] >= 8
    assert split_report["has_timestamp_overlap"] is False


def test_trainer_can_filter_to_enabled_candidate_setups(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.parquet"
    output_dir = tmp_path / "candidate_model"
    _make_training_frame().to_parquet(dataset_path, index=False)

    config = TrainerConfig(
        dataset_path=dataset_path,
        output_dir=output_dir,
        sample_ready_col="labels_ready",
        train_on_candidates_only=True,
        enabled_setup_types=["breakout", "squeeze"],
        early_stopping_rounds=5,
        n_estimators=20,
    )

    trainer = LightGBMTrainerV2(config)
    filtered = trainer.load_dataset()

    assert not filtered.empty
    assert filtered["candidate_pullback"].sum() == 0
    assert filtered["is_candidate"].all()
    assert set(filtered["setup_type"].unique()) <= {"breakout", "squeeze"}
    assert trainer.dataset_summary_["candidate_share"] == pytest.approx(1.0)
    assert trainer.dataset_summary_["enabled_setup_types"] == ["breakout", "squeeze"]


def test_trainer_meta_labeling_uses_candidate_rows_and_trade_return_positive(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.parquet"
    output_dir = tmp_path / "meta_model"
    _make_training_frame().to_parquet(dataset_path, index=False)

    config = TrainerConfig(
        dataset_path=dataset_path,
        output_dir=output_dir,
        sample_ready_col="labels_ready",
        training_mode="meta_labeling",
        enabled_setup_types=["breakout", "pullback", "squeeze"],
        early_stopping_rounds=5,
        n_estimators=20,
    )
    target = TargetSpec(name="trade_return_positive", task_type="classifier")
    fold = FoldSpec(
        train_start="2024-01-01",
        train_end="2024-01-06",
        valid_start="2024-01-06",
        valid_end="2024-01-09",
        test_start="2024-01-09",
        test_end="2024-01-11",
    )

    trainer = LightGBMTrainerV2(config)
    loaded = trainer.load_dataset()
    metrics = trainer.train_one_target(target=target, fold=fold, save=False)

    assert loaded["is_candidate"].all()
    assert "trade_return_positive" in loaded.columns
    assert set(loaded["trade_return_positive"].dropna().unique()) <= {0.0, 1.0}
    assert metrics["dataset_summary"]["training_mode"] == "meta_labeling"
    assert 0.0 <= metrics["dataset_summary"]["candidate_positive_rate"] <= 1.0


def test_trainer_can_exclude_symbols_from_training_rows(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.parquet"
    output_dir = tmp_path / "excluded_symbol_model"
    _make_training_frame().to_parquet(dataset_path, index=False)

    config = TrainerConfig(
        dataset_path=dataset_path,
        output_dir=output_dir,
        sample_ready_col="labels_ready",
        excluded_symbols=["ETHUSDT"],
    )

    trainer = LightGBMTrainerV2(config)
    filtered = trainer.load_dataset()

    assert set(filtered["symbol"].astype(str).unique()) == {"SOLUSDT"}
    assert trainer.dataset_summary_["excluded_symbols"] == ["ETHUSDT"]


def test_run_ablation_study_produces_experiment_summary(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.parquet"
    output_dir = tmp_path / "ablation_model"
    _make_training_frame().to_parquet(dataset_path, index=False)

    trainer_config = TrainerConfig(
        dataset_path=dataset_path,
        output_dir=output_dir,
        sample_ready_col="labels_ready",
        early_stopping_rounds=5,
        n_estimators=20,
    )
    targets = [TargetSpec(name="dir_up_h", task_type="classifier")]
    fold = FoldSpec(
        train_start="2024-01-01",
        train_end="2024-01-06",
        valid_start="2024-01-06",
        valid_end="2024-01-09",
        test_start="2024-01-09",
        test_end="2024-01-11",
    )
    ablation_config = AblationConfig(
        enabled=True,
        mode="baseline_plus_one_block",
        candidate_groups=["market_features"],
    )

    summary = run_ablation_study(
        config_path=tmp_path / "train.yaml",
        trainer_config=trainer_config,
        targets=targets,
        fold=fold,
        folds=None,
        ablation_config=ablation_config,
    )

    experiment_names = [item["experiment_name"] for item in summary["experiments"]]

    assert experiment_names == ["baseline", "baseline_plus_market_features"]
    assert summary["summary_table"]
    assert (output_dir / "ablation" / "ablation_summary.json").exists()
    assert (output_dir / "ablation" / "ablation_summary.csv").exists()
