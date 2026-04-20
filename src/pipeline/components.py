"""
MLOps Hub - Pipeline Components
Reusable pipeline components: Data Validation, Training, Evaluation, and Registration.

© 2024 Sekouna KABA - DataSphere Innovation - https://datasphereinnovation.fr
"""

import json
import os
import pickle
import tempfile
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

# ──────────────────────────────────────────────
# Component Base
# ──────────────────────────────────────────────

class PipelineComponent:
    """Base class for all pipeline components."""

    component_name: str = "base_component"

    def execute(self, **kwargs) -> Dict[str, Any]:
        """Execute the pipeline component."""
        raise NotImplementedError

    def log(self, message: str, level: str = "info"):
        """Log a message with component context."""
        log_fn = getattr(logger, level, logger.info)
        log_fn(f"[{self.component_name}] {message}")


# ──────────────────────────────────────────────
# Data Validation Component
# ──────────────────────────────────────────────

class DataValidationComponent(PipelineComponent):
    """
    Validates input data quality using a rules engine.
    Implements checks inspired by Great Expectations.

    Checks include:
    - Schema validation (column presence, types)
    - Completeness (null checks, missing values)
    - Uniqueness (duplicate detection)
    - Range validation (min/max bounds)
    - Distribution checks (value distribution)
    - Referential integrity (foreign key validation)
    """

    component_name = "data_validation"

    # Built-in expectation types
    EXPECTATION_TYPES = [
        "expect_column_to_exist",
        "expect_column_values_to_not_be_null",
        "expect_column_values_to_be_unique",
        "expect_column_values_to_be_in_set",
        "expect_column_values_to_be_between",
        "expect_column_values_to_match_regex",
        "expect_table_row_count_to_be_between",
        "expect_table_columns_to_match_set",
        "expect_column_values_to_be_of_type",
        "expect_column_mean_to_be_between",
        "expect_column_median_to_be_between",
        "expect_column_stdev_to_be_between",
    ]

    def __init__(self, expectations: Optional[List[Dict[str, Any]]] = None):
        self.expectations = expectations or []
        self.results: List[Dict[str, Any]] = []

    def add_expectation(self, expectation_type: str, **kwargs):
        """Add a data quality expectation."""
        if expectation_type not in self.EXPECTATION_TYPES:
            raise ValueError(
                f"Unknown expectation type: {expectation_type}. "
                f"Available: {self.EXPECTATION_TYPES}"
            )
        self.expectations.append({
            "expectation_type": expectation_type,
            "kwargs": kwargs,
        })

    def execute(self, df: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """
        Execute all expectations against the provided DataFrame.

        Returns:
            Dictionary with validation results, statistics, and pass/fail summary
        """
        self.log(f"Validating {len(df)} rows with {len(self.expectations)} expectations")
        self.results = []

        passed = 0
        failed = 0
        warnings = 0

        for exp in self.expectations:
            exp_type = exp["expectation_type"]
            exp_kwargs = exp["kwargs"]

            try:
                result = self._evaluate_expectation(df, exp_type, exp_kwargs)
                self.results.append(result)

                if result["success"]:
                    passed += 1
                else:
                    if result.get("severity") == "warning":
                        warnings += 1
                    else:
                        failed += 1

            except Exception as e:
                self.results.append({
                    "expectation_type": exp_type,
                    "success": False,
                    "error": str(e),
                    "severity": "error",
                })
                failed += 1

        total = len(self.expectations)
        overall_success = failed == 0

        self.log(
            f"Validation complete: {passed}/{total} passed, "
            f"{failed} failed, {warnings} warnings"
        )

        return {
            "success": overall_success,
            "total_expectations": total,
            "passed": passed,
            "failed": failed,
            "warnings": warnings,
            "results": self.results,
            "statistics": self._compute_statistics(df),
            "evaluated_at": datetime.utcnow().isoformat(),
        }

    def _evaluate_expectation(
        self,
        df: pd.DataFrame,
        exp_type: str,
        kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Evaluate a single expectation against the DataFrame."""
        result = {
            "expectation_type": exp_type,
            "kwargs": kwargs,
            "success": True,
            "severity": "error",
        }

        if exp_type == "expect_column_to_exist":
            column = kwargs["column"]
            result["success"] = column in df.columns
            result["actual"] = list(df.columns)
            result["missing"] = column if not result["success"] else None

        elif exp_type == "expect_column_values_to_not_be_null":
            column = kwargs["column"]
            if column not in df.columns:
                result["success"] = False
                result["error"] = f"Column '{column}' does not exist"
            else:
                null_count = df[column].isnull().sum()
                null_pct = null_count / len(df) * 100
                result["success"] = null_count == 0
                result["null_count"] = int(null_count)
                result["null_percentage"] = round(null_pct, 2)
                if 0 < null_pct < 5:
                    result["severity"] = "warning"

        elif exp_type == "expect_column_values_to_be_unique":
            column = kwargs["column"]
            if column not in df.columns:
                result["success"] = False
            else:
                duplicate_count = df[column].duplicated().sum()
                result["success"] = duplicate_count == 0
                result["duplicate_count"] = int(duplicate_count)
                result["duplicate_percentage"] = round(duplicate_count / len(df) * 100, 2)

        elif exp_type == "expect_column_values_to_be_in_set":
            column = kwargs["column"]
            value_set = set(kwargs["value_set"])
            if column not in df.columns:
                result["success"] = False
            else:
                invalid = ~df[column].isin(value_set) & df[column].notna()
                result["success"] = invalid.sum() == 0
                result["invalid_count"] = int(invalid.sum())
                if invalid.sum() > 0:
                    result["invalid_values"] = df.loc[invalid, column].unique().tolist()[:10]

        elif exp_type == "expect_column_values_to_be_between":
            column = kwargs["column"]
            min_val = kwargs.get("min_value", -np.inf)
            max_val = kwargs.get("max_value", np.inf)
            if column not in df.columns:
                result["success"] = False
            else:
                out_of_range = (df[column] < min_val) | (df[column] > max_val)
                # Ignore NaN values
                out_of_range = out_of_range.fillna(False)
                result["success"] = out_of_range.sum() == 0
                result["out_of_range_count"] = int(out_of_range.sum())
                result["actual_min"] = float(df[column].min()) if not df[column].empty else None
                result["actual_max"] = float(df[column].max()) if not df[column].empty else None

        elif exp_type == "expect_table_row_count_to_be_between":
            min_rows = kwargs.get("min_value", 0)
            max_rows = kwargs.get("max_value", np.inf)
            row_count = len(df)
            result["success"] = min_rows <= row_count <= max_rows
            result["actual_row_count"] = row_count

        elif exp_type == "expect_column_mean_to_be_between":
            column = kwargs["column"]
            min_mean = kwargs.get("min_value", -np.inf)
            max_mean = kwargs.get("max_value", np.inf)
            if column not in df.columns:
                result["success"] = False
            else:
                actual_mean = df[column].mean()
                result["success"] = min_mean <= actual_mean <= max_mean
                result["actual_mean"] = float(actual_mean)

        elif exp_type == "expect_column_values_to_match_regex":
            column = kwargs["column"]
            pattern = kwargs["pattern"]
            if column not in df.columns:
                result["success"] = False
            else:
                non_matching = ~df[column].astype(str).str.match(pattern) & df[column].notna()
                result["success"] = non_matching.sum() == 0
                result["non_matching_count"] = int(non_matching.sum())

        else:
            result["success"] = False
            result["error"] = f"Expectation type '{exp_type}' not implemented"

        return result

    def _compute_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Compute summary statistics for the DataFrame."""
        stats = {
            "row_count": len(df),
            "column_count": len(df.columns),
            "columns": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "memory_usage_mb": round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2),
            "null_counts": {},
            "numeric_stats": {},
        }

        for col in df.columns:
            stats["null_counts"][col] = int(df[col].isnull().sum())

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            stats["numeric_stats"][col] = {
                "mean": float(df[col].mean()) if not df[col].empty else None,
                "std": float(df[col].std()) if not df[col].empty else None,
                "min": float(df[col].min()) if not df[col].empty else None,
                "max": float(df[col].max()) if not df[col].empty else None,
                "median": float(df[col].median()) if not df[col].empty else None,
                "q25": float(df[col].quantile(0.25)) if not df[col].empty else None,
                "q75": float(df[col].quantile(0.75)) if not df[col].empty else None,
            }

        return stats


# ──────────────────────────────────────────────
# Training Component
# ──────────────────────────────────────────────

class TrainingComponent(PipelineComponent):
    """
    Model training component supporting sklearn and XGBoost.
    Handles hyperparameter tuning, cross-validation, and model serialization.
    """

    component_name = "model_training"

    def __init__(
        self,
        model_type: str = "classifier",
        framework: str = "sklearn",
        hyperparameters: Optional[Dict[str, Any]] = None,
        cross_validation: bool = True,
        cv_folds: int = 5,
    ):
        self.model_type = model_type
        self.framework = framework
        self.hyperparameters = hyperparameters or {}
        self.cross_validation = cross_validation
        self.cv_folds = cv_folds
        self._model = None

    def execute(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Train the model on provided data.

        Returns:
            Dictionary with model, metrics, and training metadata
        """
        self.log(
            f"Training {self.framework} {self.model_type} "
            f"on {len(X_train)} samples"
        )

        # Select and configure model
        self._model = self._get_model()

        # Train
        self._model.fit(X_train, y_train)
        self.log("Model training complete")

        # Cross-validation
        cv_metrics = {}
        if self.cross_validation:
            cv_metrics = self._cross_validate(X_train, y_train)
            self.log(f"Cross-validation metrics: {cv_metrics}")

        # Validation metrics
        val_metrics = {}
        if X_val is not None and y_val is not None:
            val_metrics = self._evaluate(X_val, y_val)
            self.log(f"Validation metrics: {val_metrics}")

        # Serialize model
        model_bytes = self._serialize_model()

        return {
            "model_bytes": model_bytes,
            "framework": self.framework,
            "model_type": self.model_type,
            "hyperparameters": self.hyperparameters,
            "training_samples": len(X_train),
            "validation_samples": len(X_val) if X_val is not None else 0,
            "cv_metrics": cv_metrics,
            "validation_metrics": val_metrics,
            "feature_count": X_train.shape[1] if len(X_train.shape) > 1 else 1,
            "trained_at": datetime.utcnow().isoformat(),
        }

    def _get_model(self):
        """Instantiate the ML model based on framework and type."""
        if self.framework == "sklearn":
            return self._get_sklearn_model()
        elif self.framework == "xgboost":
            return self._get_xgboost_model()
        else:
            raise ValueError(f"Unsupported framework: {self.framework}")

    def _get_sklearn_model(self):
        """Create a sklearn model instance."""
        from sklearn.ensemble import (
            RandomForestClassifier,
            RandomForestRegressor,
            GradientBoostingClassifier,
            GradientBoostingRegressor,
        )
        from sklearn.linear_model import LogisticRegression, Ridge

        params = {
            "random_state": self.hyperparameters.get("random_state", 42),
            "n_jobs": self.hyperparameters.get("n_jobs", -1),
        }

        if self.model_type == "classifier":
            model_class = self.hyperparameters.get(
                "model_class", "random_forest"
            )
            if model_class == "random_forest":
                params.update({
                    "n_estimators": self.hyperparameters.get("n_estimators", 100),
                    "max_depth": self.hyperparameters.get("max_depth", 10),
                    "min_samples_split": self.hyperparameters.get("min_samples_split", 2),
                })
                return RandomForestClassifier(**params)
            elif model_class == "gradient_boosting":
                params.update({
                    "n_estimators": self.hyperparameters.get("n_estimators", 100),
                    "learning_rate": self.hyperparameters.get("learning_rate", 0.1),
                    "max_depth": self.hyperparameters.get("max_depth", 5),
                })
                return GradientBoostingClassifier(**params)
            else:
                return LogisticRegression(max_iter=1000, **params)
        else:
            model_class = self.hyperparameters.get("model_class", "random_forest")
            if model_class == "random_forest":
                params.update({
                    "n_estimators": self.hyperparameters.get("n_estimators", 100),
                    "max_depth": self.hyperparameters.get("max_depth", 10),
                })
                return RandomForestRegressor(**params)
            else:
                return Ridge(**params)

    def _get_xgboost_model(self):
        """Create an XGBoost model instance."""
        try:
            import xgboost as xgb

            if self.model_type == "classifier":
                return xgb.XGBClassifier(
                    n_estimators=self.hyperparameters.get("n_estimators", 100),
                    max_depth=self.hyperparameters.get("max_depth", 6),
                    learning_rate=self.hyperparameters.get("learning_rate", 0.1),
                    subsample=self.hyperparameters.get("subsample", 0.8),
                    colsample_bytree=self.hyperparameters.get("colsample_bytree", 0.8),
                    random_state=self.hyperparameters.get("random_state", 42),
                    use_label_encoder=False,
                    eval_metric="logloss",
                )
            else:
                return xgb.XGBRegressor(
                    n_estimators=self.hyperparameters.get("n_estimators", 100),
                    max_depth=self.hyperparameters.get("max_depth", 6),
                    learning_rate=self.hyperparameters.get("learning_rate", 0.1),
                    random_state=self.hyperparameters.get("random_state", 42),
                )
        except ImportError:
            self.log("XGBoost not available, falling back to sklearn", "warning")
            self.framework = "sklearn"
            return self._get_sklearn_model()

    def _cross_validate(
        self, X: np.ndarray, y: np.ndarray
    ) -> Dict[str, float]:
        """Perform k-fold cross-validation."""
        from sklearn.model_selection import cross_val_score

        scoring = "accuracy" if self.model_type == "classifier" else "neg_mean_squared_error"

        cv_scores = cross_val_score(
            self._get_model(), X, y,
            cv=self.cv_folds,
            scoring=scoring,
            n_jobs=-1,
        )

        if self.model_type != "classifier":
            cv_scores = -cv_scores  # Convert negative MSE to positive

        return {
            "cv_mean": float(cv_scores.mean()),
            "cv_std": float(cv_scores.std()),
            "cv_min": float(cv_scores.min()),
            "cv_max": float(cv_scores.max()),
            f"cv_{scoring}": float(cv_scores.mean()),
        }

    def _evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Evaluate the model on validation data."""
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            roc_auc_score, mean_squared_error, mean_absolute_error, r2_score,
        )

        y_pred = self._model.predict(X)
        metrics = {}

        if self.model_type == "classifier":
            metrics["accuracy"] = float(accuracy_score(y, y_pred))
            metrics["precision"] = float(precision_score(y, y_pred, average="weighted", zero_division=0))
            metrics["recall"] = float(recall_score(y, y_pred, average="weighted", zero_division=0))
            metrics["f1"] = float(f1_score(y, y_pred, average="weighted", zero_division=0))

            try:
                y_prob = self._model.predict_proba(X)
                if y_prob.shape[1] > 1:
                    metrics["roc_auc"] = float(roc_auc_score(y, y_prob[:, 1]))
            except Exception:
                pass
        else:
            metrics["mse"] = float(mean_squared_error(y, y_pred))
            metrics["rmse"] = float(np.sqrt(metrics["mse"]))
            metrics["mae"] = float(mean_absolute_error(y, y_pred))
            metrics["r2"] = float(r2_score(y, y_pred))

        return metrics

    def _serialize_model(self) -> bytes:
        """Serialize the trained model to bytes."""
        import pickle
        import io
        buffer = io.BytesIO()
        pickle.dump(self._model, buffer)
        return buffer.getvalue()


# ──────────────────────────────────────────────
# Evaluation Component
# ──────────────────────────────────────────────

class EvaluationComponent(PipelineComponent):
    """
    Model evaluation component with comprehensive metrics and analysis.
    Includes confusion matrix, classification report, and threshold optimization.
    """

    component_name = "model_evaluation"

    # Default thresholds for model quality gates
    DEFAULT_THRESHOLDS = {
        "classifier": {
            "min_accuracy": 0.80,
            "min_f1": 0.75,
            "min_precision": 0.75,
            "min_recall": 0.70,
            "min_roc_auc": 0.85,
        },
        "regressor": {
            "max_mse": 0.20,
            "max_rmse": 0.45,
            "min_r2": 0.75,
        },
    }

    def __init__(
        self,
        model_type: str = "classifier",
        thresholds: Optional[Dict[str, float]] = None,
        optimize_threshold: bool = False,
    ):
        self.model_type = model_type
        self.thresholds = thresholds or self.DEFAULT_THRESHOLDS.get(model_type, {})
        self.optimize_threshold = optimize_threshold

    def execute(
        self,
        model: Any,
        X_test: np.ndarray,
        y_test: np.ndarray,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Evaluate the model on test data.

        Returns:
            Dictionary with metrics, quality gate results, and recommendations
        """
        self.log(f"Evaluating {self.model_type} on {len(X_test)} test samples")

        # Compute predictions
        y_pred = model.predict(X_test)

        # Compute metrics
        if self.model_type == "classifier":
            metrics = self._classification_metrics(model, X_test, y_test, y_pred)
        else:
            metrics = self._regression_metrics(y_test, y_pred)

        self.log(f"Evaluation metrics: {metrics}")

        # Quality gate checks
        quality_gates = self._check_quality_gates(metrics)
        all_passed = all(g["passed"] for g in quality_gates.values())

        # Confusion matrix for classifiers
        confusion_matrix = None
        if self.model_type == "classifier":
            confusion_matrix = self._compute_confusion_matrix(y_test, y_pred)

        # Recommendation
        recommendation = "Model passes all quality gates" if all_passed else "Model does not meet quality thresholds"
        if all_passed:
            recommendation += ". Ready for staging deployment."

        return {
            "metrics": metrics,
            "quality_gates": quality_gates,
            "all_gates_passed": all_passed,
            "recommendation": recommendation,
            "confusion_matrix": confusion_matrix,
            "test_samples": len(X_test),
            "evaluated_at": datetime.utcnow().isoformat(),
        }

    def _classification_metrics(
        self, model, X_test, y_test, y_pred
    ) -> Dict[str, float]:
        """Compute classification metrics."""
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            roc_auc_score, log_loss, matthews_corrcoef,
            balanced_accuracy_score, cohen_kappa_score,
        )

        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
            "precision_macro": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
            "f1_weighted": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
            "matthews_corrcoef": float(matthews_corrcoef(y_test, y_pred)),
            "cohen_kappa": float(cohen_kappa_score(y_test, y_pred)),
        }

        try:
            y_prob = model.predict_proba(X_test)
            metrics["roc_auc"] = float(roc_auc_score(y_test, y_prob[:, 1]))
            metrics["log_loss"] = float(log_loss(y_test, y_prob))
        except Exception:
            pass

        return metrics

    def _regression_metrics(self, y_test, y_pred) -> Dict[str, float]:
        """Compute regression metrics."""
        from sklearn.metrics import (
            mean_squared_error, mean_absolute_error, r2_score,
            median_absolute_error, explained_variance_score,
            max_error,
        )

        residuals = y_test - y_pred

        return {
            "mse": float(mean_squared_error(y_test, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "mae": float(mean_absolute_error(y_test, y_pred)),
            "median_ae": float(median_absolute_error(y_test, y_pred)),
            "r2": float(r2_score(y_test, y_pred)),
            "explained_variance": float(explained_variance_score(y_test, y_pred)),
            "max_error": float(max_error(y_test, y_pred)),
            "residuals_mean": float(residuals.mean()),
            "residuals_std": float(residuals.std()),
        }

    def _check_quality_gates(self, metrics: Dict[str, float]) -> Dict[str, Dict]:
        """Check if model metrics meet quality thresholds."""
        gates = {}

        for gate_name, threshold in self.thresholds.items():
            if gate_name.startswith("min_"):
                metric_name = gate_name[4:]  # Remove "min_" prefix
                actual_value = metrics.get(metric_name, 0)
                passed = actual_value >= threshold
            elif gate_name.startswith("max_"):
                metric_name = gate_name[4:]  # Remove "max_" prefix
                actual_value = metrics.get(metric_name, float("inf"))
                passed = actual_value <= threshold
            else:
                continue

            gates[gate_name] = {
                "metric": metric_name,
                "threshold": threshold,
                "actual": actual_value,
                "passed": passed,
            }

        return gates

    def _compute_confusion_matrix(
        self, y_test: np.ndarray, y_pred: np.ndarray
    ) -> Dict[str, Any]:
        """Compute confusion matrix with detailed analysis."""
        from sklearn.metrics import confusion_matrix, classification_report

        cm = confusion_matrix(y_test, y_pred)

        report = classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        )

        return {
            "matrix": cm.tolist(),
            "shape": list(cm.shape),
            "classification_report": report,
        }


# ──────────────────────────────────────────────
# Registration Component
# ──────────────────────────────────────────────

class RegistrationComponent(PipelineComponent):
    """
    Model registration component that registers trained models in MLflow.
    Handles versioning, tagging, and automatic staging.
    """

    component_name = "model_registration"

    def __init__(
        self,
        model_name: str,
        auto_stage: bool = True,
        staging_threshold: float = 0.80,
    ):
        self.model_name = model_name
        self.auto_stage = auto_stage
        self.staging_threshold = staging_threshold

    def execute(
        self,
        model_bytes: bytes,
        metrics: Dict[str, float],
        framework: str = "sklearn",
        tags: Optional[Dict[str, str]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Register the model in MLflow Model Registry.

        Returns:
            Dictionary with registration details
        """
        self.log(f"Registering model: {self.model_name}")

        tags = tags or {}
        tags["registered_by"] = "mlops-hub"
        tags["framework"] = framework

        try:
            from src.model_registry.service import ModelRegistryService
            from src.core.config import settings

            # Save model artifact
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
                f.write(model_bytes)
                artifact_path = f.name

            # Register model
            service = ModelRegistryService()
            version_info = service.register_model(
                name=self.model_name,
                description=f"Auto-registered via pipeline at {datetime.utcnow().isoformat()}",
                framework=framework,
                artifact_uri=f"file://{artifact_path}",
                metrics=metrics,
                tags=tags,
            )

            # Auto-stage if enabled and metrics meet threshold
            staged = False
            if self.auto_stage:
                primary_metric = metrics.get("accuracy") or metrics.get("roc_auc") or metrics.get("f1") or 0
                if primary_metric >= self.staging_threshold:
                    service.promote_model(
                        model_name=self.model_name,
                        version=version_info.version,
                        target_stage="Staging",
                        comment=f"Auto-staged: {primary_metric:.4f} >= {self.staging_threshold}",
                    )
                    staged = True
                    self.log(f"Model auto-staged to Staging")

            # Cleanup
            os.unlink(artifact_path)

            return {
                "model_name": self.model_name,
                "version": version_info.version,
                "stage": "Staging" if staged else "None",
                "auto_staged": staged,
                "metrics": metrics,
                "artifact_uri": f"models:/{self.model_name}/{version_info.version}",
                "registered_at": datetime.utcnow().isoformat(),
            }

        except Exception as e:
            self.log(f"Registration failed: {e}", "error")
            return {
                "model_name": self.model_name,
                "version": "unknown",
                "stage": "None",
                "auto_staged": False,
                "error": str(e),
            }
