from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import yaml
from lightgbm import (
    LGBMClassifier,
    LGBMRegressor,
    early_stopping,
    log_evaluation,
)
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)

try:
    from src.features_builder import (
        get_feature_groups,
        get_cross_sectional_feature_columns,
        get_feature_columns,
        get_market_feature_columns,
        resolve_feature_columns_from_groups,
    )
except ModuleNotFoundError:  # pragma: no cover
    from features_builder import (
        get_feature_groups,
        get_cross_sectional_feature_columns,
        get_feature_columns,
        get_market_feature_columns,
        resolve_feature_columns_from_groups,
    )


TaskType = Literal["classifier", "regressor"]
AblationMode = Literal["baseline_only", "baseline_plus_one_block", "full_model"]
TrainingMode = Literal["all_rows", "candidate_only", "meta_labeling"]
LOGGER = logging.getLogger(__name__)
SETUP_TYPE_TO_COLUMN = {
    "breakout": "candidate_breakout",
    "pullback": "candidate_pullback",
    "squeeze": "candidate_squeeze",
}
META_LABEL_TARGETS = {"tp_hit_before_sl", "trade_return_positive"}
DEFAULT_BASELINE_GROUPS = [
    "base_price_features",
    "volume_features",
    "htf_features",
    "funding_features",
]
DEFAULT_ABLATION_BLOCKS = [
    "market_features",
    "cross_sectional_features",
]


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {value.__class__.__name__} is not JSON serializable")


@dataclass
class FoldSpec:
    train_start: str
    train_end: str
    valid_start: str
    valid_end: str
    test_start: str
    test_end: str


@dataclass
class WindowSplitSpec:
    start: str
    train_window: str
    valid_window: str
    test_window: str
    step_window: str
    purge_bars: int = 0
    n_folds: int = 1


@dataclass
class TargetSpec:
    name: str
    task_type: TaskType
    eval_metric: str | None = None
    class_weight: str | None = "balanced"


@dataclass
class AblationConfig:
    enabled: bool = False
    mode: AblationMode = "baseline_plus_one_block"
    baseline_groups: list[str] | None = None
    candidate_groups: list[str] | None = None
    run_backtest: bool = False
    backtest_config_path: str | Path | None = None


@dataclass
class TrainerConfig:
    dataset_path: str | Path
    output_dir: str | Path

    timestamp_col: str = "timestamp"
    symbol_col: str = "symbol"
    sample_ready_col: str = "labels_ready"

    include_symbol_id: bool = True
    feature_columns: list[str] | None = None
    enabled_feature_groups: list[str] | None = None
    exclude_feature_columns: list[str] | None = None
    dropna_target: bool = True
    purge_bars: int = 0
    training_mode: TrainingMode = "all_rows"
    train_on_candidates_only: bool = False
    enabled_setup_types: list[str] | None = None
    excluded_symbols: list[str] | None = None

    random_state: int = 42
    n_estimators: int = 2000
    learning_rate: float = 0.03
    num_leaves: int = 31
    max_depth: int = -1
    min_child_samples: int = 50
    subsample: float = 0.9
    colsample_bytree: float = 0.9
    reg_alpha: float = 0.0
    reg_lambda: float = 0.0

    early_stopping_rounds: int = 100

    def resolved_feature_columns(self) -> list[str]:
        if self.feature_columns is not None:
            feature_columns = self.feature_columns.copy()
        elif self.enabled_feature_groups is not None:
            feature_columns = resolve_feature_columns_from_groups(self.enabled_feature_groups)
        else:
            feature_columns = get_feature_columns()

        if self.exclude_feature_columns:
            excluded = set(self.exclude_feature_columns)
            feature_columns = [column for column in feature_columns if column not in excluded]

        return feature_columns


class LightGBMTrainerV2:
    """
    Time-series LightGBM trainer for pooled multi-symbol datasets.

    Main ideas:
    - strict chronological splits only
    - purge gap between adjacent evaluation splits
    - no shuffle
    - one fitted model per target
    - optional walk-forward training
    - optional symbol_id feature
    """

    def __init__(self, config: TrainerConfig):
        self.config = config
        self.dataset_path = Path(config.dataset_path)
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.dataset_: pd.DataFrame | None = None
        self.feature_columns_: list[str] = []
        self.symbol_mapping_: dict[str, int] = {}
        self.setup_type_mapping_: dict[str, int] = {}
        self.models_: dict[str, object] = {}
        self.registry_: dict = {}
        self.dataset_summary_: dict = {}

    def load_dataset(self) -> pd.DataFrame:
        df = pd.read_parquet(self.dataset_path)

        required = {self.config.timestamp_col, self.config.symbol_col}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Dataset missing required columns: {missing}")

        if self.config.sample_ready_col in df.columns:
            df = df.loc[df[self.config.sample_ready_col].astype(bool)].copy()

        df[self.config.timestamp_col] = pd.to_datetime(df[self.config.timestamp_col], utc=True)
        df = df.sort_values([self.config.timestamp_col, self.config.symbol_col]).reset_index(drop=True)
        df = self._filter_excluded_symbols(df)
        df = self._ensure_derived_training_targets(df)

        feature_cols = self.config.resolved_feature_columns()
        missing_features = set(feature_cols) - set(df.columns)
        if missing_features:
            raise ValueError(f"Dataset missing feature columns: {missing_features}")

        df = df.loc[df[feature_cols].notna().all(axis=1)].copy()
        if df.empty:
            raise ValueError("Dataset is empty after feature filtering")

        enabled_setup_types = self._resolved_setup_types()
        if self._resolved_training_mode() in {"candidate_only", "meta_labeling"}:
            df = self._filter_candidate_rows(df, enabled_setup_types)
            if df.empty:
                raise ValueError("Dataset is empty after candidate filtering")

        self.dataset_ = df
        self.feature_columns_ = feature_cols
        self.dataset_summary_ = self._build_dataset_summary(df)
        LOGGER.info(
            "Dataset summary | rows=%s | candidate_share=%.4f | setup_counts=%s",
            self.dataset_summary_["row_count"],
            self.dataset_summary_["candidate_share"],
            self.dataset_summary_["setup_type_counts"],
        )
        return df

    def train_one_target(
        self,
        target: TargetSpec,
        fold: FoldSpec,
        save: bool = True,
    ) -> dict:
        if self._resolved_training_mode() == "meta_labeling" and target.task_type != "classifier":
            raise ValueError("training_mode='meta_labeling' currently supports only classifier targets")
        df = self._require_dataset()
        target_df = self._prepare_target_frame(df, target.name)
        train_df, valid_df, test_df, split_report = self._split_by_fold_with_report(target_df, fold)

        X_train, y_train = self._make_xy(train_df, target.name, fit_symbol_mapping=True)
        X_valid, y_valid = self._make_xy(valid_df, target.name, fit_symbol_mapping=False)
        X_test, y_test = self._make_xy(test_df, target.name, fit_symbol_mapping=False)

        model = self._build_model(target)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_valid, y_valid)],
            eval_metric=self._resolved_eval_metric(target),
            callbacks=[
                early_stopping(self.config.early_stopping_rounds, verbose=False),
                log_evaluation(period=0),
            ],
        )

        metrics = {
            "target": target.name,
            "task_type": target.task_type,
            "train_rows": int(len(train_df)),
            "valid_rows": int(len(valid_df)),
            "test_rows": int(len(test_df)),
            "feature_count": int(X_train.shape[1]),
            "dataset_summary": self._build_dataset_summary(target_df, target_col=target.name),
            "split_report": split_report,
            "metrics_valid": self._evaluate(model, X_valid, y_valid, target),
            "metrics_test": self._evaluate(model, X_test, y_test, target),
            "best_iteration": int(getattr(model, "best_iteration_", 0) or 0),
        }

        self.models_[target.name] = model

        if save:
            self._save_single_target_artifacts(target, model, metrics)

        return metrics

    def train_many_targets(
        self,
        targets: list[TargetSpec],
        fold: FoldSpec,
        save: bool = True,
    ) -> dict:
        self._validate_targets_exist(targets)
        results = {}
        for target in targets:
            results[target.name] = self.train_one_target(target=target, fold=fold, save=save)

        summary = {
            "mode": "single_fold_multi_target",
            "targets": results,
            "feature_columns": self.feature_columns_,
            "symbol_mapping": self.symbol_mapping_,
            "dataset_summary": self.dataset_summary_,
        }

        if save:
            registry_path = self.output_dir / "registry_single_fold.json"
            registry_path.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False, default=_json_default),
                encoding="utf-8",
            )

        self.registry_["single_fold"] = summary
        return summary

    def walk_forward_folds(
        self,
        targets: list[TargetSpec],
        folds: list[FoldSpec],
        save: bool = True,
    ) -> dict:
        df = self._require_dataset()
        self._validate_targets_exist(targets, df=df)

        results: dict[str, list[dict]] = {t.name: [] for t in targets}
        last_models: dict[str, object] = {}

        for fold_idx, fold in enumerate(folds):
            for target in targets:
                if self._resolved_training_mode() == "meta_labeling" and target.task_type != "classifier":
                    raise ValueError(
                        "training_mode='meta_labeling' currently supports only classifier targets"
                    )
                target_df = self._prepare_target_frame(df, target.name)
                train_df, valid_df, test_df, split_report = self._split_by_fold_with_report(
                    target_df,
                    fold,
                )

                X_train, y_train = self._make_xy(
                    train_df,
                    target.name,
                    fit_symbol_mapping=True if (fold_idx == 0 and not self.symbol_mapping_) else False,
                )
                X_valid, y_valid = self._make_xy(valid_df, target.name, fit_symbol_mapping=False)
                X_test, y_test = self._make_xy(test_df, target.name, fit_symbol_mapping=False)

                model = self._build_model(target)
                model.fit(
                    X_train,
                    y_train,
                    eval_set=[(X_valid, y_valid)],
                    eval_metric=self._resolved_eval_metric(target),
                    callbacks=[
                        early_stopping(self.config.early_stopping_rounds, verbose=False),
                        log_evaluation(period=0),
                    ],
                )
                last_models[target.name] = model

                fold_metrics = {
                    "fold_index": fold_idx,
                    "fold": asdict(fold),
                    "split_report": split_report,
                    "best_iteration": int(getattr(model, "best_iteration_", 0) or 0),
                    "train_rows": int(len(train_df)),
                    "valid_rows": int(len(valid_df)),
                    "test_rows": int(len(test_df)),
                    "metrics_valid": self._evaluate(model, X_valid, y_valid, target),
                    "metrics_test": self._evaluate(model, X_test, y_test, target),
                }
                results[target.name].append(fold_metrics)

        self.models_.update(last_models)

        summary = {
            "mode": "walk_forward",
            "feature_columns": self.feature_columns_,
            "symbol_mapping": self.symbol_mapping_,
            "dataset_summary": self.dataset_summary_,
            "targets": {
                target_name: {
                    "folds": target_folds,
                    "aggregate_test": self._aggregate_fold_metrics(target_folds),
                }
                for target_name, target_folds in results.items()
            },
        }

        if save:
            registry_path = self.output_dir / "registry_walk_forward.json"
            registry_path.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False, default=_json_default),
                encoding="utf-8",
            )
            for target_name, target_folds in results.items():
                target_dir = self.output_dir / target_name
                target_dir.mkdir(parents=True, exist_ok=True)
                (target_dir / "fold_metrics.json").write_text(
                    json.dumps(target_folds, indent=2, ensure_ascii=False, default=_json_default),
                    encoding="utf-8",
                )

        self.registry_["walk_forward"] = summary
        return summary

    def predict_frame(
        self,
        df: pd.DataFrame,
        target_name: str,
        prediction_col: str | None = None,
    ) -> pd.DataFrame:
        if target_name not in self.models_:
            raise ValueError(f"Model for target '{target_name}' is not loaded/fitted")

        model = self.models_[target_name]
        X = self._prepare_inference_frame(df)

        out = df.copy()
        pred_col = prediction_col or f"pred_{target_name}"

        if hasattr(model, "predict_proba"):
            out[pred_col] = model.predict_proba(X)[:, 1]
        else:
            out[pred_col] = model.predict(X)

        return out

    def load_target(self, target_name: str) -> "LightGBMTrainerV2":
        target_dir = self.output_dir / target_name
        model_path = target_dir / "model.joblib"

        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        self.models_[target_name] = joblib.load(model_path)

        meta_path = target_dir / "metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.feature_columns_ = meta.get("feature_columns", self.feature_columns_)
            self.symbol_mapping_ = meta.get("symbol_mapping", self.symbol_mapping_)
            self.setup_type_mapping_ = meta.get("setup_type_mapping", self.setup_type_mapping_)
            meta_config = meta.get("config", {})
            self.config.training_mode = meta_config.get("training_mode", self.config.training_mode)
            self.config.train_on_candidates_only = meta_config.get(
                "train_on_candidates_only",
                self.config.train_on_candidates_only,
            )
            self.config.enabled_setup_types = meta_config.get(
                "enabled_setup_types",
                self.config.enabled_setup_types,
            )

        return self

    def filter_candidate_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._filter_candidate_rows(df, self._resolved_setup_types())

    def _require_dataset(self) -> pd.DataFrame:
        if self.dataset_ is None:
            return self.load_dataset()
        return self.dataset_

    def _prepare_target_frame(self, df: pd.DataFrame, target_col: str) -> pd.DataFrame:
        if self._resolved_training_mode() == "meta_labeling" and target_col not in META_LABEL_TARGETS:
            raise ValueError(
                "training_mode='meta_labeling' requires target.name to be one of "
                f"{sorted(META_LABEL_TARGETS)}"
            )
        if target_col not in df.columns:
            raise ValueError(f"Target column not found in dataset: {target_col}")

        out = df.copy()
        if self.config.dropna_target:
            out = out.loc[out[target_col].notna()].copy()

        if out.empty:
            raise ValueError(f"No rows left after dropping NaN target: {target_col}")

        return out

    def _validate_targets_exist(
        self,
        targets: list[TargetSpec],
        df: pd.DataFrame | None = None,
    ) -> None:
        dataset = df if df is not None else self._require_dataset()
        missing_targets = [target.name for target in targets if target.name not in dataset.columns]
        if not missing_targets:
            return

        raise ValueError(
            "Target columns not found in dataset: "
            f"{missing_targets}. "
            "Rebuild ETL with these labels or remove them from the training config."
        )

    def _split_by_fold(
        self,
        df: pd.DataFrame,
        fold: FoldSpec,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        train_df, valid_df, test_df, _ = self._split_by_fold_with_report(df, fold)
        return train_df, valid_df, test_df

    def _split_by_fold_with_report(
        self,
        df: pd.DataFrame,
        fold: FoldSpec,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
        train_df = self._slice_time(df, fold.train_start, fold.train_end)
        valid_df = self._slice_time(df, fold.valid_start, fold.valid_end)
        test_df = self._slice_time(df, fold.test_start, fold.test_end)

        train_df, valid_df, test_df = self._apply_purge_gap(
            df=df,
            train_df=train_df,
            valid_df=valid_df,
            test_df=test_df,
            fold=fold,
        )

        if train_df.empty:
            raise ValueError("Train split is empty")
        if valid_df.empty:
            raise ValueError("Validation split is empty")
        if test_df.empty:
            raise ValueError("Test split is empty")

        ts = self.config.timestamp_col
        unique_ts = pd.Index(pd.Index(df[ts].sort_values().unique()))
        train_valid_gap = self._gap_in_bars(unique_ts, train_df[ts].max(), valid_df[ts].min())
        valid_test_gap = self._gap_in_bars(unique_ts, valid_df[ts].max(), test_df[ts].min())

        if train_df[ts].max() >= valid_df[ts].min():
            raise ValueError("Train/valid overlap or invalid order")
        if valid_df[ts].max() >= test_df[ts].min():
            raise ValueError("Valid/test overlap or invalid order")
        if train_valid_gap < self.config.purge_bars:
            raise ValueError("Configured purge gap between train and valid is not satisfied")
        if valid_test_gap < self.config.purge_bars:
            raise ValueError("Configured purge gap between valid and test is not satisfied")

        split_report = {
            "configured_fold": asdict(fold),
            "purge_bars": int(self.config.purge_bars),
            "effective_ranges": {
                "train_start": train_df[ts].min().isoformat(),
                "train_end": train_df[ts].max().isoformat(),
                "valid_start": valid_df[ts].min().isoformat(),
                "valid_end": valid_df[ts].max().isoformat(),
                "test_start": test_df[ts].min().isoformat(),
                "test_end": test_df[ts].max().isoformat(),
            },
            "purge_gaps": {
                "train_valid_bars": int(train_valid_gap),
                "valid_test_bars": int(valid_test_gap),
            },
            "rows": {
                "train": int(len(train_df)),
                "valid": int(len(valid_df)),
                "test": int(len(test_df)),
            },
            "has_timestamp_overlap": False,
        }

        return train_df, valid_df, test_df, split_report

    def _slice_time(self, df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
        ts = self.config.timestamp_col
        start_ts = pd.Timestamp(start, tz="UTC")
        end_ts = pd.Timestamp(end, tz="UTC")
        return df.loc[(df[ts] >= start_ts) & (df[ts] < end_ts)].copy()

    def _resolved_setup_types(self) -> list[str]:
        raw_types = self.config.enabled_setup_types or list(SETUP_TYPE_TO_COLUMN.keys())
        normalized = [item.strip().lower() for item in raw_types if item.strip()]
        invalid = sorted(set(normalized) - set(SETUP_TYPE_TO_COLUMN))
        if invalid:
            raise ValueError(f"Unsupported setup types: {invalid}")
        if not normalized:
            raise ValueError("enabled_setup_types must not be empty")
        return normalized

    def _resolved_excluded_symbols(self) -> list[str]:
        raw_symbols = self.config.excluded_symbols or []
        normalized = sorted({item.strip().upper() for item in raw_symbols if item.strip()})
        return normalized

    def _resolved_training_mode(self) -> TrainingMode:
        if self.config.training_mode != "all_rows":
            return self.config.training_mode
        if self.config.train_on_candidates_only:
            return "candidate_only"
        return "all_rows"

    def _ensure_derived_training_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if "trade_return_positive" not in out.columns and "trade_return_net" in out.columns:
            out["trade_return_positive"] = (
                pd.to_numeric(out["trade_return_net"], errors="coerce") > 0.0
            ).astype(float)
            out.loc[pd.to_numeric(out["trade_return_net"], errors="coerce").isna(), "trade_return_positive"] = np.nan
        return out

    def _filter_excluded_symbols(self, df: pd.DataFrame) -> pd.DataFrame:
        excluded_symbols = self._resolved_excluded_symbols()
        if not excluded_symbols:
            return df

        mask = ~df[self.config.symbol_col].astype(str).str.upper().isin(excluded_symbols)
        filtered = df.loc[mask].copy()
        if filtered.empty:
            raise ValueError(
                "Dataset is empty after excluded_symbols filtering: "
                f"{excluded_symbols}"
            )
        return filtered

    def _filter_candidate_rows(
        self,
        df: pd.DataFrame,
        enabled_setup_types: list[str],
    ) -> pd.DataFrame:
        missing_columns = [
            SETUP_TYPE_TO_COLUMN[setup_type]
            for setup_type in enabled_setup_types
            if SETUP_TYPE_TO_COLUMN[setup_type] not in df.columns
        ]
        if missing_columns:
            raise ValueError(
                "Dataset is missing candidate setup columns: "
                f"{missing_columns}. Rebuild ETL with setup candidates enabled."
            )

        mask = pd.Series(False, index=df.index, dtype=bool)
        for setup_type in enabled_setup_types:
            mask = mask | df[SETUP_TYPE_TO_COLUMN[setup_type]].astype(bool)
        return df.loc[mask].copy()

    def _build_dataset_summary(
        self,
        df: pd.DataFrame,
        target_col: str | None = None,
    ) -> dict:
        summary = {
            "row_count": int(len(df)),
            "candidate_row_count": 0,
            "candidate_share": 0.0,
            "training_mode": self._resolved_training_mode(),
            "setup_type_counts": {},
            "enabled_setup_types": self._resolved_setup_types(),
            "excluded_symbols": self._resolved_excluded_symbols(),
            "market_feature_columns_present": [
                column for column in get_market_feature_columns() if column in df.columns
            ],
            "cross_sectional_feature_columns_present": [
                column for column in get_cross_sectional_feature_columns() if column in df.columns
            ],
        }

        if "is_candidate" not in df.columns or "setup_type" not in df.columns:
            return summary

        candidate_mask = df["is_candidate"].astype(bool)
        summary["candidate_row_count"] = int(candidate_mask.sum())
        summary["candidate_share"] = float(candidate_mask.mean()) if len(df) > 0 else 0.0
        summary["setup_type_counts"] = {
            str(key): int(value)
            for key, value in df["setup_type"].astype(str).value_counts(dropna=False).items()
        }

        if target_col is None or target_col not in df.columns:
            return summary

        candidate_target_values = df.loc[candidate_mask, target_col].dropna()
        if not candidate_target_values.empty:
            candidate_target_arr = candidate_target_values.to_numpy(dtype=float)
            if self._is_binary_target(candidate_target_arr):
                summary["candidate_positive_rate"] = float(np.mean(candidate_target_arr))
            else:
                summary["candidate_target_mean"] = float(np.mean(candidate_target_arr))

        setup_target_summary: dict[str, dict] = {}
        for setup_type, setup_df in df.groupby("setup_type", dropna=False):
            target_values = setup_df[target_col].dropna()
            if target_values.empty:
                setup_target_summary[str(setup_type)] = {"rows": int(len(setup_df))}
                continue

            target_arr = target_values.to_numpy(dtype=float)
            item = {"rows": int(len(setup_df))}
            if self._is_binary_target(target_arr):
                positive_rate = float(np.mean(target_arr))
                item["positive_rate"] = positive_rate
                item["negative_rate"] = 1.0 - positive_rate
            else:
                item["target_mean"] = float(np.mean(target_arr))
            setup_target_summary[str(setup_type)] = item

        summary["target_balance_by_setup"] = setup_target_summary
        return summary

    def _apply_purge_gap(
        self,
        *,
        df: pd.DataFrame,
        train_df: pd.DataFrame,
        valid_df: pd.DataFrame,
        test_df: pd.DataFrame,
        fold: FoldSpec,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        if self.config.purge_bars <= 0:
            return train_df, valid_df, test_df

        ts = self.config.timestamp_col
        unique_ts = pd.Index(pd.Index(df[ts].sort_values().unique()))
        valid_start_ts = pd.Timestamp(fold.valid_start, tz="UTC")
        test_start_ts = pd.Timestamp(fold.test_start, tz="UTC")

        train_df = self._trim_split_tail(
            split_df=train_df,
            unique_ts=unique_ts,
            next_split_start=valid_start_ts,
        )
        valid_df = self._trim_split_tail(
            split_df=valid_df,
            unique_ts=unique_ts,
            next_split_start=test_start_ts,
        )
        return train_df, valid_df, test_df

    def _trim_split_tail(
        self,
        *,
        split_df: pd.DataFrame,
        unique_ts: pd.Index,
        next_split_start: pd.Timestamp,
    ) -> pd.DataFrame:
        if split_df.empty or self.config.purge_bars <= 0:
            return split_df

        boundary_pos = int(unique_ts.searchsorted(next_split_start, side="left"))
        cutoff_pos = boundary_pos - self.config.purge_bars
        if cutoff_pos <= 0:
            return split_df.iloc[0:0].copy()

        cutoff_ts = unique_ts[cutoff_pos]
        ts = self.config.timestamp_col
        return split_df.loc[split_df[ts] < cutoff_ts].copy()

    def _gap_in_bars(
        self,
        unique_ts: pd.Index,
        earlier_end: pd.Timestamp,
        later_start: pd.Timestamp,
    ) -> int:
        earlier_pos = int(unique_ts.get_loc(earlier_end))
        later_pos = int(unique_ts.get_loc(later_start))
        return later_pos - earlier_pos - 1

    def _make_xy(
        self,
        df: pd.DataFrame,
        target_col: str,
        fit_symbol_mapping: bool,
    ) -> tuple[pd.DataFrame, pd.Series]:
        X = df[self.feature_columns_].copy()
        y = df[target_col].copy()

        if self.config.include_symbol_id:
            X = self._append_symbol_id(
                X=X,
                symbols=df[self.config.symbol_col],
                fit_symbol_mapping=fit_symbol_mapping,
            )

        if self._should_append_setup_type_feature(df):
            X = self._append_setup_type_id(
                X=X,
                setup_types=df["setup_type"],
                fit_setup_type_mapping=fit_symbol_mapping,
            )

        return X, y

    def _append_symbol_id(
        self,
        X: pd.DataFrame,
        symbols: pd.Series,
        fit_symbol_mapping: bool,
    ) -> pd.DataFrame:
        X = X.copy()
        symbols = symbols.astype(str)

        if fit_symbol_mapping:
            if not self.symbol_mapping_:
                unique_symbols = sorted(symbols.unique().tolist())
                self.symbol_mapping_ = {sym: idx for idx, sym in enumerate(unique_symbols)}

        if not self.symbol_mapping_:
            raise RuntimeError("symbol_mapping_ is empty")

        mapped = symbols.map(self.symbol_mapping_)
        if mapped.isna().any():
            unknown = sorted(symbols[mapped.isna()].unique().tolist())
            raise ValueError(f"Unknown symbols encountered: {unknown}")

        X["symbol_id"] = mapped.astype(int)
        return X

    def _append_setup_type_id(
        self,
        X: pd.DataFrame,
        setup_types: pd.Series,
        fit_setup_type_mapping: bool,
    ) -> pd.DataFrame:
        X = X.copy()
        setup_types = setup_types.astype(str)

        if fit_setup_type_mapping:
            if not self.setup_type_mapping_:
                unique_setup_types = sorted(setup_types.unique().tolist())
                self.setup_type_mapping_ = {
                    setup_type: idx for idx, setup_type in enumerate(unique_setup_types)
                }

        if not self.setup_type_mapping_:
            raise RuntimeError("setup_type_mapping_ is empty")

        mapped = setup_types.map(self.setup_type_mapping_)
        if mapped.isna().any():
            unknown = sorted(setup_types[mapped.isna()].unique().tolist())
            raise ValueError(f"Unknown setup types encountered: {unknown}")

        X["setup_type_id"] = mapped.astype(int)
        return X

    def _should_append_setup_type_feature(self, df: pd.DataFrame) -> bool:
        if "setup_type" not in df.columns:
            return False
        return bool(self.setup_type_mapping_) or self._resolved_training_mode() in {
            "candidate_only",
            "meta_labeling",
        }

    def _prepare_inference_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.feature_columns_) - set(df.columns)
        if missing:
            raise ValueError(f"Inference frame missing features: {missing}")

        X = df[self.feature_columns_].copy()

        if self.config.include_symbol_id:
            if self.config.symbol_col not in df.columns:
                raise ValueError(f"Missing symbol column for inference: {self.config.symbol_col}")
            X = self._append_symbol_id(
                X=X,
                symbols=df[self.config.symbol_col],
                fit_symbol_mapping=False,
            )

        if self._should_append_setup_type_feature(df):
            X = self._append_setup_type_id(
                X=X,
                setup_types=df["setup_type"],
                fit_setup_type_mapping=False,
            )

        if not X.notna().all(axis=1).all():
            raise ValueError("Inference frame contains NaN in required features")

        return X

    def _build_model(self, target: TargetSpec):
        common = dict(
            random_state=self.config.random_state,
            n_estimators=self.config.n_estimators,
            learning_rate=self.config.learning_rate,
            num_leaves=self.config.num_leaves,
            max_depth=self.config.max_depth,
            min_child_samples=self.config.min_child_samples,
            subsample=self.config.subsample,
            colsample_bytree=self.config.colsample_bytree,
            reg_alpha=self.config.reg_alpha,
            reg_lambda=self.config.reg_lambda,
        )

        if target.task_type == "classifier":
            return LGBMClassifier(
                objective="binary",
                class_weight=target.class_weight,
                **common,
            )

        if target.task_type == "regressor":
            return LGBMRegressor(
                objective="regression",
                **common,
            )

        raise ValueError(f"Unsupported task_type: {target.task_type}")

    def _resolved_eval_metric(self, target: TargetSpec) -> str:
        if target.eval_metric is not None:
            return target.eval_metric
        return "binary_logloss" if target.task_type == "classifier" else "l2"

    def _evaluate(
        self,
        model,
        X: pd.DataFrame,
        y: pd.Series,
        target: TargetSpec,
    ) -> dict:
        if target.task_type == "classifier":
            proba = model.predict_proba(X)[:, 1]
            pred = (proba >= 0.5).astype(int)

            try:
                auc = float(roc_auc_score(y, proba))
            except ValueError:
                auc = float("nan")

            try:
                ll = float(log_loss(y, proba))
            except ValueError:
                ll = float("nan")

            metrics = {
                "accuracy": float(accuracy_score(y, pred)),
                "roc_auc": auc,
                "log_loss": ll,
                "positive_rate": float(np.mean(y)),
                "prediction_mean": float(np.mean(proba)),
            }
            metrics.update(
                self._ranking_metrics(
                    y_true=np.asarray(y, dtype=float),
                    score=np.asarray(proba, dtype=float),
                )
            )
            return metrics

        pred = np.asarray(model.predict(X), dtype=float)
        y_arr = np.asarray(y, dtype=float)

        rmse = float(np.sqrt(mean_squared_error(y_arr, pred)))
        mae = float(mean_absolute_error(y_arr, pred))

        pred_std = float(np.std(pred))
        y_std = float(np.std(y_arr))

        if pred_std == 0.0 or y_std == 0.0:
            corr = np.nan
        else:
            corr = float(pd.Series(pred).corr(pd.Series(y_arr), method="spearman"))

        metrics = {
            "rmse": rmse,
            "mae": mae,
            "spearman_corr": corr,
            "pred_std": pred_std,
            "target_std": y_std,
            "target_mean": float(np.mean(y_arr)),
            "prediction_mean": float(np.mean(pred)),
        }
        metrics.update(self._ranking_metrics(y_true=y_arr, score=pred))
        return metrics

    def _ranking_metrics(
        self,
        y_true: np.ndarray,
        score: np.ndarray,
    ) -> dict:
        if len(y_true) == 0:
            return {}

        ranking = {}
        baseline_target_mean = float(np.mean(y_true))
        ranking["baseline_target_mean"] = baseline_target_mean

        is_binary_target = self._is_binary_target(y_true)
        if is_binary_target:
            ranking["baseline_hit_rate"] = baseline_target_mean

        order = np.argsort(score)[::-1]
        y_sorted = y_true[order]

        for pct in (10, 20, 30):
            top_n = max(1, int(np.ceil(len(y_sorted) * (pct / 100.0))))
            top_y = y_sorted[:top_n]
            top_avg = float(np.mean(top_y))

            ranking[f"top_{pct}_avg_target"] = top_avg
            ranking[f"top_{pct}_uplift_vs_baseline"] = self._relative_uplift(
                baseline=baseline_target_mean,
                improved=top_avg,
            )

            if is_binary_target:
                ranking[f"top_{pct}_hit_rate"] = top_avg

        return ranking

    def _is_binary_target(self, values: np.ndarray) -> bool:
        unique = np.unique(values[~np.isnan(values)])
        return len(unique) > 0 and set(unique.tolist()).issubset({0.0, 1.0})

    def _relative_uplift(self, baseline: float, improved: float) -> float:
        if np.isclose(baseline, 0.0):
            return float("nan")
        return float((improved / baseline) - 1.0)

    def _aggregate_fold_metrics(self, fold_metrics: list[dict]) -> dict:
        if not fold_metrics:
            return {}

        first_metrics = fold_metrics[0]["metrics_test"]
        agg = {}

        for metric_name in first_metrics.keys():
            vals = [
                fm["metrics_test"][metric_name]
                for fm in fold_metrics
                if metric_name in fm["metrics_test"]
                and pd.notna(fm["metrics_test"][metric_name])
            ]
            if not vals:
                agg[metric_name] = {"mean": None, "std": None}
            else:
                agg[metric_name] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                }

        return agg

    def _save_single_target_artifacts(
        self,
        target: TargetSpec,
        model,
        metrics: dict,
    ) -> None:
        target_dir = self.output_dir / target.name
        target_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(model, target_dir / "model.joblib")

        meta = {
            "target": asdict(target),
            "config": asdict(self.config),
            "feature_columns": self.feature_columns_,
            "symbol_mapping": self.symbol_mapping_,
            "setup_type_mapping": self.setup_type_mapping_,
            "metrics": metrics,
        }
        (target_dir / "metadata.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False, default=_json_default),
            encoding="utf-8",
        )

        fi = pd.DataFrame(
            {
                "feature": model.feature_name_,
                "importance_gain": model.booster_.feature_importance(importance_type="gain"),
                "importance_split": model.booster_.feature_importance(importance_type="split"),
            }
        ).sort_values("importance_gain", ascending=False)
        fi.to_csv(target_dir / "feature_importance.csv", index=False)


TrainConfig = TrainerConfig
LightGBMTrainer = LightGBMTrainerV2


def _generate_window_folds(split_spec: WindowSplitSpec) -> list[FoldSpec]:
    if split_spec.n_folds <= 0:
        raise ValueError("split.n_folds must be >= 1")

    start_ts = pd.Timestamp(split_spec.start, tz="UTC")
    train_window = pd.Timedelta(split_spec.train_window)
    valid_window = pd.Timedelta(split_spec.valid_window)
    test_window = pd.Timedelta(split_spec.test_window)
    step_window = pd.Timedelta(split_spec.step_window)

    folds: list[FoldSpec] = []
    for fold_index in range(split_spec.n_folds):
        fold_start = start_ts + (fold_index * step_window)
        train_end = fold_start + train_window
        valid_end = train_end + valid_window
        test_end = valid_end + test_window
        folds.append(
            FoldSpec(
                train_start=fold_start.isoformat(),
                train_end=train_end.isoformat(),
                valid_start=train_end.isoformat(),
                valid_end=valid_end.isoformat(),
                test_start=valid_end.isoformat(),
                test_end=test_end.isoformat(),
            )
        )

    return folds


def load_train_bundle(
    config_path: str | Path,
) -> tuple[TrainerConfig, list[TargetSpec], FoldSpec | None, list[FoldSpec] | None]:
    path = Path(config_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    trainer_keys = {
        "dataset_path",
        "output_dir",
        "timestamp_col",
        "symbol_col",
        "sample_ready_col",
        "include_symbol_id",
        "feature_columns",
        "enabled_feature_groups",
        "exclude_feature_columns",
        "dropna_target",
        "purge_bars",
        "training_mode",
        "train_on_candidates_only",
        "enabled_setup_types",
        "random_state",
        "n_estimators",
        "learning_rate",
        "num_leaves",
        "max_depth",
        "min_child_samples",
        "subsample",
        "colsample_bytree",
        "reg_alpha",
        "reg_lambda",
        "early_stopping_rounds",
    }

    trainer_raw = raw.get("trainer")
    if trainer_raw is None:
        trainer_raw = {key: value for key, value in raw.items() if key in trainer_keys}

    trainer_config = TrainerConfig(**trainer_raw)

    if "targets" in raw:
        targets = [TargetSpec(**item) for item in raw["targets"]]
    elif "target" in raw:
        targets = [TargetSpec(**raw["target"])]
    else:
        raise ValueError("Training config must contain either 'target' or 'targets'")

    fold = FoldSpec(**raw["fold"]) if "fold" in raw else None
    folds = [FoldSpec(**item) for item in raw["folds"]] if "folds" in raw else None

    if fold is None and folds is None and "split" in raw:
        split_spec = WindowSplitSpec(**raw["split"])
        if "purge_bars" not in trainer_raw:
            trainer_config.purge_bars = split_spec.purge_bars
        generated_folds = _generate_window_folds(split_spec)
        if len(generated_folds) == 1:
            fold = generated_folds[0]
        else:
            folds = generated_folds

    if fold is None and folds is None:
        raise ValueError("Training config must contain either 'fold', 'folds', or 'split'")

    return trainer_config, targets, fold, folds


def load_ablation_config(config_path: str | Path) -> AblationConfig:
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    ablation_raw = raw.get("ablation") or {}
    return AblationConfig(**ablation_raw)


def run_ablation_study(
    *,
    config_path: str | Path,
    trainer_config: TrainerConfig,
    targets: list[TargetSpec],
    fold: FoldSpec | None,
    folds: list[FoldSpec] | None,
    ablation_config: AblationConfig,
) -> dict:
    ablation_root = Path(trainer_config.output_dir) / "ablation"
    ablation_root.mkdir(parents=True, exist_ok=True)

    experiments = _build_ablation_experiments(trainer_config, ablation_config)
    experiment_summaries: list[dict] = []

    for experiment in experiments:
        experiment_dir = ablation_root / experiment["name"]
        experiment_trainer_config = replace(
            trainer_config,
            output_dir=experiment_dir,
            feature_columns=None,
            enabled_feature_groups=experiment["feature_groups"],
        )
        trainer = LightGBMTrainerV2(experiment_trainer_config)
        trainer.load_dataset()

        if folds is not None:
            result = trainer.walk_forward_folds(targets=targets, folds=folds, save=True)
        elif len(targets) == 1:
            result = trainer.train_one_target(target=targets[0], fold=fold, save=True)
        else:
            result = trainer.train_many_targets(targets=targets, fold=fold, save=True)

        summary = {
            "experiment_name": experiment["name"],
            "feature_groups": experiment["feature_groups"],
            "feature_columns": trainer.feature_columns_,
            "training": _extract_ablation_training_summary(result, targets),
        }
        if ablation_config.run_backtest and ablation_config.backtest_config_path is not None:
            summary["backtest"] = _run_ablation_backtest(
                backtest_config_path=ablation_config.backtest_config_path,
                model_dir=experiment_dir,
                feature_data_path=trainer_config.dataset_path,
                output_dir=experiment_dir / "backtest",
            )
        experiment_summaries.append(summary)

    baseline_summary = next(
        (item for item in experiment_summaries if item["experiment_name"] == "baseline"),
        experiment_summaries[0] if experiment_summaries else None,
    )
    _attach_ablation_deltas(experiment_summaries, baseline_summary)

    summary_table = _build_ablation_summary_table(experiment_summaries)
    (ablation_root / "ablation_summary.json").write_text(
        json.dumps(
            {
                "mode": ablation_config.mode,
                "baseline_groups": _resolved_baseline_groups(ablation_config),
                "candidate_groups": _resolved_ablation_candidate_groups(ablation_config),
                "experiments": experiment_summaries,
                "summary_table": summary_table,
            },
            indent=2,
            ensure_ascii=False,
            default=_json_default,
        ),
        encoding="utf-8",
    )
    pd.DataFrame(summary_table).to_csv(ablation_root / "ablation_summary.csv", index=False)

    return {
        "mode": ablation_config.mode,
        "baseline_groups": _resolved_baseline_groups(ablation_config),
        "candidate_groups": _resolved_ablation_candidate_groups(ablation_config),
        "experiments": experiment_summaries,
        "summary_table": summary_table,
    }


def _build_ablation_experiments(
    trainer_config: TrainerConfig,
    ablation_config: AblationConfig,
) -> list[dict]:
    all_groups = get_feature_groups()
    baseline_groups = _resolved_baseline_groups(ablation_config)
    candidate_groups = _resolved_ablation_candidate_groups(ablation_config)
    full_groups = trainer_config.enabled_feature_groups or list(all_groups.keys())

    for group_set in [baseline_groups, candidate_groups, full_groups]:
        invalid = sorted(set(group_set) - set(all_groups))
        if invalid:
            raise ValueError(f"Unsupported feature groups in ablation config: {invalid}")

    experiments = [{"name": "baseline", "feature_groups": baseline_groups}]
    if ablation_config.mode == "baseline_plus_one_block":
        for group_name in candidate_groups:
            experiments.append(
                {
                    "name": f"baseline_plus_{group_name}",
                    "feature_groups": baseline_groups + [group_name],
                }
            )
    elif ablation_config.mode == "full_model":
        experiments.append({"name": "full_model", "feature_groups": full_groups})

    deduped: list[dict] = []
    seen: set[tuple[str, ...]] = set()
    for experiment in experiments:
        key = tuple(experiment["feature_groups"])
        if key in seen:
            continue
        deduped.append(experiment)
        seen.add(key)
    return deduped


def _resolved_baseline_groups(ablation_config: AblationConfig) -> list[str]:
    return ablation_config.baseline_groups or DEFAULT_BASELINE_GROUPS.copy()


def _resolved_ablation_candidate_groups(ablation_config: AblationConfig) -> list[str]:
    return ablation_config.candidate_groups or DEFAULT_ABLATION_BLOCKS.copy()


def _extract_ablation_training_summary(result: dict, targets: list[TargetSpec]) -> dict:
    target_names = [target.name for target in targets]
    summary: dict[str, dict] = {}

    if result.get("mode") == "walk_forward":
        for target_name in target_names:
            target_result = result["targets"][target_name]
            summary[target_name] = {
                "metrics_by_fold": [
                    {
                        "fold_index": fold_metrics["fold_index"],
                        "metrics_test": fold_metrics["metrics_test"],
                        "metrics_valid": fold_metrics["metrics_valid"],
                    }
                    for fold_metrics in target_result["folds"]
                ],
                "aggregate_metrics": _flatten_aggregate_metrics(target_result["aggregate_test"]),
            }
        return summary

    if result.get("mode") == "single_fold_multi_target":
        for target_name in target_names:
            target_result = result["targets"][target_name]
            summary[target_name] = {
                "metrics_by_fold": [
                    {
                        "fold_index": 0,
                        "metrics_test": target_result["metrics_test"],
                        "metrics_valid": target_result["metrics_valid"],
                    }
                ],
                "aggregate_metrics": target_result["metrics_test"],
            }
        return summary

    target_name = target_names[0]
    summary[target_name] = {
        "metrics_by_fold": [
            {
                "fold_index": 0,
                "metrics_test": result["metrics_test"],
                "metrics_valid": result["metrics_valid"],
            }
        ],
        "aggregate_metrics": result["metrics_test"],
    }
    return summary


def _flatten_aggregate_metrics(metrics: dict) -> dict:
    flattened = {}
    for metric_name, metric_value in metrics.items():
        if isinstance(metric_value, dict) and "mean" in metric_value:
            flattened[metric_name] = metric_value["mean"]
        else:
            flattened[metric_name] = metric_value
    return flattened


def _attach_ablation_deltas(experiment_summaries: list[dict], baseline_summary: dict | None) -> None:
    if baseline_summary is None:
        return

    baseline_targets = baseline_summary["training"]
    baseline_backtest = baseline_summary.get("backtest", {})

    for experiment in experiment_summaries:
        training_delta: dict[str, dict] = {}
        for target_name, target_summary in experiment["training"].items():
            baseline_metrics = baseline_targets.get(target_name, {}).get("aggregate_metrics", {})
            current_metrics = target_summary.get("aggregate_metrics", {})
            metric_delta = {}
            for metric_name, metric_value in current_metrics.items():
                baseline_value = baseline_metrics.get(metric_name)
                if baseline_value is None or metric_value is None:
                    continue
                if isinstance(metric_value, (int, float)) and isinstance(baseline_value, (int, float)):
                    metric_delta[metric_name] = float(metric_value) - float(baseline_value)
            training_delta[target_name] = metric_delta
        experiment["delta_vs_baseline"] = {"training": training_delta}

        if "backtest" in experiment and baseline_backtest:
            backtest_delta = {}
            for metric_name in ("total_return_pct", "win_rate", "trade_count", "final_balance"):
                if metric_name in experiment["backtest"] and metric_name in baseline_backtest:
                    backtest_delta[metric_name] = (
                        float(experiment["backtest"][metric_name]) - float(baseline_backtest[metric_name])
                    )
            experiment["delta_vs_baseline"]["backtest"] = backtest_delta


def _build_ablation_summary_table(experiment_summaries: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for experiment in experiment_summaries:
        for target_name, target_summary in experiment["training"].items():
            aggregate_metrics = target_summary.get("aggregate_metrics", {})
            delta_metrics = experiment.get("delta_vs_baseline", {}).get("training", {}).get(target_name, {})
            for metric_name, metric_value in aggregate_metrics.items():
                rows.append(
                    {
                        "experiment": experiment["experiment_name"],
                        "target": target_name,
                        "metric": metric_name,
                        "value": metric_value,
                        "delta_vs_baseline": delta_metrics.get(metric_name),
                        "feature_groups": ",".join(experiment["feature_groups"]),
                    }
                )
        if "backtest" in experiment:
            for metric_name in ("total_return_pct", "win_rate", "trade_count", "final_balance"):
                if metric_name not in experiment["backtest"]:
                    continue
                rows.append(
                    {
                        "experiment": experiment["experiment_name"],
                        "target": "backtest",
                        "metric": metric_name,
                        "value": experiment["backtest"][metric_name],
                        "delta_vs_baseline": experiment.get("delta_vs_baseline", {})
                        .get("backtest", {})
                        .get(metric_name),
                        "feature_groups": ",".join(experiment["feature_groups"]),
                    }
                )
    return rows


def _run_ablation_backtest(
    *,
    backtest_config_path: str | Path,
    model_dir: Path,
    feature_data_path: str | Path,
    output_dir: Path,
) -> dict:
    from src.backtest import (
        _build_scored_frame,
        _build_selection_diagnostics,
        _simulate_backtest,
        _summarize_trades,
        load_config as load_backtest_config,
    )

    config = load_backtest_config(backtest_config_path)
    config.model_dir = Path(model_dir)
    config.feature_data_path = Path(feature_data_path)
    config.output_dir = Path(output_dir)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    scored = _build_scored_frame(config)
    diagnostics = _build_selection_diagnostics(scored, config)
    trades = _simulate_backtest(scored, config)
    summary = _summarize_trades(trades, config, selection_diagnostics=diagnostics)

    trades.to_csv(config.output_dir / "trades.csv", index=False)
    (config.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train LightGBM models from ETL parquet data.")
    parser.add_argument(
        "--config",
        default="config/train.yaml",
        help="Path to training YAML config.",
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

    trainer_config, targets, fold, folds = load_train_bundle(args.config)
    ablation_config = load_ablation_config(args.config)

    if ablation_config.enabled:
        result = run_ablation_study(
            config_path=args.config,
            trainer_config=trainer_config,
            targets=targets,
            fold=fold,
            folds=folds,
            ablation_config=ablation_config,
        )
    else:
        trainer = LightGBMTrainerV2(trainer_config)
        trainer.load_dataset()

        if folds is not None:
            result = trainer.walk_forward_folds(targets=targets, folds=folds, save=True)
        elif len(targets) == 1:
            result = trainer.train_one_target(target=targets[0], fold=fold, save=True)
        else:
            result = trainer.train_many_targets(targets=targets, fold=fold, save=True)

    LOGGER.info("Training completed. Artifacts written to %s", Path(trainer_config.output_dir))
    print(json.dumps(result, indent=2, ensure_ascii=False, default=_json_default))


if __name__ == "__main__":
    main()
