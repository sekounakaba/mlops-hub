"""
MLOps Hub - Model Performance Monitor
Real-time monitoring of model prediction quality, latency, throughput, and data distributions.

© 2024 Sekouna KABA - DataSphere Innovation - https://datasphereinnovation.fr
"""

import time
import threading
import statistics
from collections import defaultdict, deque
from datetime import datetime, timedelta
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
from loguru import logger
from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    Summary,
)

from src.api.schemas import ModelPerformanceMetrics


# ──────────────────────────────────────────────
# Prometheus Metrics
# ──────────────────────────────────────────────

PREDICTION_LATENCY = Histogram(
    "mlops_prediction_latency_seconds",
    "Prediction latency in seconds",
    ["model_name", "model_version"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
)

PREDICTION_THROUGHPUT = Counter(
    "mlops_predictions_total",
    "Total predictions made",
    ["model_name", "model_version", "status"],
)

PREDICTION_ERRORS = Counter(
    "mlops_prediction_errors_total",
    "Total prediction errors",
    ["model_name", "model_version", "error_type"],
)

MODEL_ACCURACY_GAUGE = Gauge(
    "mlops_model_accuracy",
    "Current model accuracy",
    ["model_name", "model_version"],
)

ACTIVE_MODELS_GAUGE = Gauge(
    "mlops_active_models",
    "Number of currently active models being monitored",
)


# ──────────────────────────────────────────────
# Prediction Record
# ──────────────────────────────────────────────

class PredictionRecord:
    """A single prediction record with metadata."""

    __slots__ = [
        "timestamp", "model_name", "model_version",
        "latency_ms", "success", "error_type",
        "prediction", "actual", "features_summary",
    ]

    def __init__(
        self,
        model_name: str,
        model_version: str,
        latency_ms: float,
        success: bool = True,
        error_type: Optional[str] = None,
        prediction: Optional[Any] = None,
        actual: Optional[Any] = None,
        features_summary: Optional[Dict[str, float]] = None,
    ):
        self.timestamp = datetime.utcnow()
        self.model_name = model_name
        self.model_version = model_version
        self.latency_ms = latency_ms
        self.success = success
        self.error_type = error_type
        self.prediction = prediction
        self.actual = actual
        self.features_summary = features_summary or {}


# ──────────────────────────────────────────────
# Model Performance Monitor
# ──────────────────────────────────────────────

class ModelMonitor:
    """
    Real-time model performance monitor.

    Tracks:
    - Prediction latency (p50, p95, p99, avg)
    - Throughput (predictions per second)
    - Error rates
    - Model accuracy (when ground truth is available)
    - Data distribution statistics

    Uses a sliding window approach for real-time metrics computation.
    """

    def __init__(
        self,
        window_size: int = 10000,
        aggregation_window_seconds: int = 60,
    ):
        self.window_size = window_size
        self.aggregation_window_seconds = aggregation_window_seconds

        # Per-model prediction buffers
        self._predictions: Dict[str, Deque[PredictionRecord]] = defaultdict(
            lambda: deque(maxlen=window_size)
        )

        # Per-model feature distribution tracking
        self._feature_distributions: Dict[str, Dict[str, Deque[float]]] = defaultdict(
            lambda: defaultdict(lambda: deque(maxlen=window_size))
        )

        # Background aggregation thread
        self._running = False
        self._lock = threading.RLock()

        logger.info(
            f"ModelMonitor initialized (window_size={window_size}, "
            f"aggregation_window={aggregation_window_seconds}s)"
        )

    def record_prediction(
        self,
        model_name: str,
        model_version: str,
        latency_ms: float,
        success: bool = True,
        error_type: Optional[str] = None,
        prediction: Optional[Any] = None,
        actual: Optional[Any] = None,
        features_summary: Optional[Dict[str, float]] = None,
    ) -> None:
        """
        Record a single prediction for monitoring.

        Args:
            model_name: Name of the model
            model_version: Version of the model
            latency_ms: Prediction latency in milliseconds
            success: Whether the prediction succeeded
            error_type: Type of error if prediction failed
            prediction: The prediction value
            actual: The actual value (for accuracy tracking)
            features_summary: Summary of input features for distribution tracking
        """
        record = PredictionRecord(
            model_name=model_name,
            model_version=model_version,
            latency_ms=latency_ms,
            success=success,
            error_type=error_type,
            prediction=prediction,
            actual=actual,
            features_summary=features_summary,
        )

        with self._lock:
            key = f"{model_name}:{model_version}"
            self._predictions[key].append(record)

            # Track feature distributions
            if features_summary:
                for feat_name, feat_value in features_summary.items():
                    if isinstance(feat_value, (int, float)):
                        self._feature_distributions[key][feat_name].append(feat_value)

        # Update Prometheus metrics
        PREDICTION_LATENCY.labels(
            model_name=model_name, model_version=model_version
        ).observe(latency_ms / 1000.0)

        status = "success" if success else "error"
        PREDICTION_THROUGHPUT.labels(
            model_name=model_name, model_version=model_version, status=status
        ).inc()

        if not success and error_type:
            PREDICTION_ERRORS.labels(
                model_name=model_name, model_version=model_version, error_type=error_type
            ).inc()

    def get_performance_metrics(
        self,
        model_name: str,
        model_version: Optional[str] = None,
        window_minutes: int = 60,
    ) -> ModelPerformanceMetrics:
        """
        Get performance metrics for a model.

        Args:
            model_name: Name of the model
            model_version: Specific version (default: latest)
            window_minutes: Time window for metrics computation

        Returns:
            ModelPerformanceMetrics with current metrics
        """
        cutoff_time = datetime.utcnow() - timedelta(minutes=window_minutes)

        with self._lock:
            # Find matching predictions
            matching_predictions = []
            if model_version:
                key = f"{model_name}:{model_version}"
                if key in self._predictions:
                    matching_predictions = [
                        p for p in self._predictions[key]
                        if p.timestamp >= cutoff_time
                    ]
            else:
                # Aggregate all versions
                for key, preds in self._predictions.items():
                    if key.startswith(f"{model_name}:"):
                        matching_predictions.extend(
                            p for p in preds if p.timestamp >= cutoff_time
                        )

        if not matching_predictions:
            return ModelPerformanceMetrics(
                model_name=model_name,
                model_version=model_version or "unknown",
                throughput_rps=0.0,
                total_predictions=0,
            )

        # Compute latency percentiles
        latencies = [p.latency_ms for p in matching_predictions]
        sorted_latencies = sorted(latencies)

        p50 = self._percentile(sorted_latencies, 50)
        p95 = self._percentile(sorted_latencies, 95)
        p99 = self._percentile(sorted_latencies, 99)
        avg = statistics.mean(latencies) if latencies else 0.0

        # Compute throughput (predictions per second)
        time_span = (
            max(p.timestamp for p in matching_predictions)
            - min(p.timestamp for p in matching_predictions)
        ).total_seconds()
        throughput = len(matching_predictions) / time_span if time_span > 0 else 0.0

        # Compute error rate
        successful = sum(1 for p in matching_predictions if p.success)
        error_rate = 1.0 - (successful / len(matching_predictions))

        # Compute accuracy (if ground truth available)
        accuracy = None
        predictions_with_actual = [
            p for p in matching_predictions
            if p.prediction is not None and p.actual is not None
        ]
        if predictions_with_actual:
            correct = sum(
                1 for p in predictions_with_actual
                if self._prediction_matches(p.prediction, p.actual)
            )
            accuracy = correct / len(predictions_with_actual)
            MODEL_ACCURACY_GAUGE.labels(
                model_name=model_name,
                model_version=model_version or "latest",
            ).set(accuracy)

        # Custom metrics
        custom_metrics = {}
        # Error type breakdown
        error_types = {}
        for p in matching_predictions:
            if not p.success and p.error_type:
                error_types[p.error_type] = error_types.get(p.error_type, 0) + 1
        if error_types:
            custom_metrics["error_types"] = error_types

        return ModelPerformanceMetrics(
            model_name=model_name,
            model_version=model_version or "latest",
            timestamp=datetime.utcnow(),
            prediction_latency_ms={
                "p50": round(p50, 3),
                "p95": round(p95, 3),
                "p99": round(p99, 3),
                "avg": round(avg, 3),
                "min": round(min(latencies), 3),
                "max": round(max(latencies), 3),
            },
            throughput_rps=round(throughput, 2),
            total_predictions=len(matching_predictions),
            error_rate=round(error_rate, 4),
            accuracy=round(accuracy, 4) if accuracy is not None else None,
            custom_metrics=custom_metrics if custom_metrics else None,
        )

    def get_feature_distribution(
        self,
        model_name: str,
        model_version: str,
        feature_name: str,
    ) -> Dict[str, Any]:
        """
        Get current distribution statistics for a specific feature.

        Returns:
            Dictionary with distribution statistics (mean, std, percentiles, etc.)
        """
        key = f"{model_name}:{model_version}"

        with self._lock:
            if key not in self._feature_distributions:
                return {"error": "Model not monitored"}
            if feature_name not in self._feature_distributions[key]:
                return {"error": f"Feature '{feature_name}' not tracked"}

            values = list(self._feature_distributions[key][feature_name])

        if not values:
            return {"error": "No data available"}

        sorted_values = sorted(values)
        arr = np.array(values)

        return {
            "feature_name": feature_name,
            "model_name": model_name,
            "model_version": model_version,
            "count": len(values),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "median": float(np.median(arr)),
            "p25": float(np.percentile(arr, 25)),
            "p75": float(np.percentile(arr, 75)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "skewness": float(float(np.mean((arr - np.mean(arr))**3) / (np.std(arr)**3 + 1e-8))),
            "kurtosis": float(float(np.mean((arr - np.mean(arr))**4) / (np.std(arr)**4 + 1e-8)) - 3),
            "sample_values": [float(v) for v in sorted_values[:10]],
        }

    def get_all_monitored_models(self) -> List[Dict[str, Any]]:
        """Get a summary of all currently monitored models."""
        with self._lock:
            models = {}
            for key, preds in self._predictions.items():
                if ":" in key:
                    model_name, model_version = key.split(":", 1)
                    if model_name not in models:
                        models[model_name] = {"versions": []}
                    models[model_name]["versions"].append({
                        "version": model_version,
                        "total_predictions": len(preds),
                        "latest_prediction": preds[-1].timestamp.isoformat() if preds else None,
                    })

            ACTIVE_MODELS_GAUGE.set(len(models))

            return [
                {"model_name": name, **info}
                for name, info in models.items()
            ]

    def reset_metrics(self, model_name: Optional[str] = None):
        """Reset metrics for a specific model or all models."""
        with self._lock:
            if model_name:
                keys_to_remove = [
                    k for k in self._predictions.keys()
                    if k.startswith(f"{model_name}:")
                ]
                for key in keys_to_remove:
                    self._predictions[key].clear()
                    if key in self._feature_distributions:
                        self._feature_distributions[key].clear()
                logger.info(f"Reset metrics for model: {model_name}")
            else:
                for key in self._predictions:
                    self._predictions[key].clear()
                for key in self._feature_distributions:
                    self._feature_distributions[key].clear()
                logger.info("Reset all metrics")

    def _percentile(self, sorted_data: List[float], percentile: int) -> float:
        """Calculate percentile from sorted data."""
        if not sorted_data:
            return 0.0
        k = (len(sorted_data) - 1) * percentile / 100.0
        f = int(k)
        c = f + 1 if f + 1 < len(sorted_data) else f
        return sorted_data[f] + (k - f) * (sorted_data[c] - sorted_data[f])

    @staticmethod
    def _prediction_matches(prediction: Any, actual: Any) -> bool:
        """Check if a prediction matches the actual value."""
        if isinstance(prediction, np.ndarray):
            prediction = prediction.tolist()
        if isinstance(actual, np.ndarray):
            actual = actual.tolist()

        if isinstance(prediction, (list, tuple)):
            if isinstance(actual, (list, tuple)):
                return prediction == actual
            return prediction[0] == actual
        return prediction == actual

    def start_background_monitoring(self, interval_seconds: int = 30):
        """Start background thread for periodic metric computation."""
        if self._running:
            logger.warning("Background monitoring already running")
            return

        self._running = True

        def _monitor_loop():
            while self._running:
                try:
                    models = self.get_all_monitored_models()
                    for model_info in models:
                        model_name = model_info["model_name"]
                        metrics = self.get_performance_metrics(model_name)
                        if metrics.error_rate > 0.1:
                            logger.warning(
                                f"High error rate for {model_name}: {metrics.error_rate:.2%}"
                            )
                except Exception as e:
                    logger.error(f"Background monitoring error: {e}")

                time.sleep(interval_seconds)

        thread = threading.Thread(target=_monitor_loop, daemon=True)
        thread.start()
        logger.info(f"Background monitoring started (interval={interval_seconds}s)")

    def stop_background_monitoring(self):
        """Stop the background monitoring thread."""
        self._running = False
        logger.info("Background monitoring stopped")
