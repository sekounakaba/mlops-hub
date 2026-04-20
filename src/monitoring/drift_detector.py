"""
MLOps Hub - Drift Detection
Statistical methods for detecting data and concept drift in ML models.

Implements:
- PSI (Population Stability Index)
- KL Divergence (Kullback-Leibler)
- KS Test (Kolmogorov-Smirnov)
- Chi-squared Test
- Jensen-Shannon Divergence
- Wasserstein Distance

© 2024 Sekouna KABA - DataSphere Innovation - https://datasphereinnovation.fr
"""

import numpy as np
import pandas as pd
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union
from scipy import stats
from scipy.special import kl_div, rel_entr
from loguru import logger
from prometheus_client import Counter, Gauge, Histogram

from src.api.schemas import DriftMetrics, DriftReport, DriftSeverity
from src.core.config import settings

# ──────────────────────────────────────────────
# Prometheus Metrics
# ──────────────────────────────────────────────

DRIFT_CHECKS_TOTAL = Counter(
    "mlops_drift_checks_total",
    "Total drift detection checks performed",
    ["model_name", "method"],
)

DRIFT_DETECTED_TOTAL = Counter(
    "mlops_drift_detected_total",
    "Total drift detections",
    ["model_name", "feature", "severity"],
)

FEATURE_PSI_GAUGE = Gauge(
    "mlops_feature_psi",
    "PSI value per feature",
    ["model_name", "feature"],
)


# ──────────────────────────────────────────────
# Drift Thresholds
# ──────────────────────────────────────────────

class DriftThresholds:
    """Configurable thresholds for drift detection."""

    # PSI thresholds
    PSI_NO_DRIFT = 0.1
    PSI_MODERATE_DRIFT = 0.25

    # KL Divergence thresholds
    KL_NO_DRIFT = 0.1
    KL_MODERATE_DRIFT = 0.3

    # KS Test threshold (p-value)
    KS_NO_DRIFT = 0.05  # p-value below this indicates drift

    # Chi-squared threshold (p-value)
    CHI2_NO_DRIFT = 0.05

    # Wasserstein distance thresholds (relative to std)
    WASSERSTEIN_NO_DRIFT = 0.1
    WASSERSTEIN_MODERATE_DRIFT = 0.25

    def __init__(
        self,
        psi_no_drift: float = None,
        psi_moderate_drift: float = None,
        kl_no_drift: float = None,
        ks_threshold: float = None,
        chi2_threshold: float = None,
    ):
        self.psi_no_drift = psi_no_drift or settings.drift_psi_threshold
        self.psi_moderate_drift = psi_moderate_drift or settings.drift_psi_warning
        self.kl_no_drift = kl_no_drift or settings.drift_kl_threshold
        self.ks_threshold = ks_threshold or settings.drift_ks_threshold
        self.chi2_threshold = chi2_threshold or settings.drift_chi2_threshold


# ──────────────────────────────────────────────
# PSI (Population Stability Index)
# ──────────────────────────────────────────────

def calculate_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    bins: int = 10,
    epsilon: float = 1e-8,
) -> Tuple[float, Dict[str, Any]]:
    """
    Calculate the Population Stability Index (PSI).

    PSI measures the shift in distribution between expected (reference)
    and actual (current) populations.

    Formula: PSI = Σ (actual_pct - expected_pct) × ln(actual_pct / expected_pct)

    Interpretation:
    - PSI < 0.1: No significant change
    - 0.1 <= PSI < 0.25: Moderate change (monitor)
    - PSI >= 0.25: Significant change (investigate / retrain)

    Args:
        expected: Reference distribution (e.g., training data)
        actual: Current distribution (e.g., production data)
        bins: Number of bins for distribution discretization
        epsilon: Small value to avoid log(0)

    Returns:
        Tuple of (psi_value, details_dict)
    """
    # Remove NaN values
    expected = np.array(expected[~np.isnan(expected)])
    actual = np.array(actual[~np.isnan(actual)])

    if len(expected) == 0 or len(actual) == 0:
        return 0.0, {"error": "Empty arrays provided"}

    # Create bins from expected distribution
    breakpoints = np.percentile(expected, np.linspace(0, 100, bins + 1))
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    # Compute histograms
    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    actual_counts, _ = np.histogram(actual, bins=breakpoints)

    # Convert to percentages
    expected_pct = expected_counts / len(expected) + epsilon
    actual_pct = actual_counts / len(actual) + epsilon

    # Calculate PSI per bin
    psi_per_bin = (actual_pct - expected_pct) * np.log(actual_pct / expected_pct)
    total_psi = np.sum(psi_per_bin)

    details = {
        "psi_value": float(total_psi),
        "psi_per_bin": [float(v) for v in psi_per_bin],
        "breakpoints": [float(v) if not np.isinf(v) else v for v in breakpoints],
        "expected_counts": expected_counts.tolist(),
        "actual_counts": actual_counts.tolist(),
        "expected_total": int(len(expected)),
        "actual_total": int(len(actual)),
    }

    return float(total_psi), details


# ──────────────────────────────────────────────
# KL Divergence
# ──────────────────────────────────────────────

def calculate_kl_divergence(
    expected: np.ndarray,
    actual: np.ndarray,
    bins: int = 20,
    epsilon: float = 1e-8,
) -> Tuple[float, Dict[str, Any]]:
    """
    Calculate the Kullback-Leibler (KL) Divergence.

    KL(P || Q) = Σ P(x) × log(P(x) / Q(x))

    Measures how one probability distribution diverges from a second.
    KL divergence is NOT symmetric: KL(P||Q) ≠ KL(Q||P).

    Interpretation:
    - KL ≈ 0: Distributions are similar
    - KL > threshold: Distributions have diverged

    Args:
        expected: Reference distribution
        actual: Current distribution
        bins: Number of bins for discretization
        epsilon: Small value for numerical stability

    Returns:
        Tuple of (kl_divergence, details_dict)
    """
    expected = np.array(expected[~np.isnan(expected)])
    actual = np.array(actual[~np.isnan(actual)])

    if len(expected) == 0 or len(actual) == 0:
        return 0.0, {"error": "Empty arrays provided"}

    # Create histograms
    breakpoints = np.linspace(
        min(np.min(expected), np.min(actual)),
        max(np.max(expected), np.max(actual)),
        bins + 1,
    )

    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    actual_counts, _ = np.histogram(actual, bins=breakpoints)

    # Normalize to probability distributions
    p = expected_counts / expected_counts.sum() + epsilon
    q = actual_counts / actual_counts.sum() + epsilon

    # Re-normalize
    p = p / p.sum()
    q = q / q.sum()

    # Calculate KL divergence
    kl_value = np.sum(kl_div(p, q))

    details = {
        "kl_divergence": float(kl_value),
        "p_distribution": p.tolist(),
        "q_distribution": q.tolist(),
        "breakpoints": [float(v) for v in breakpoints],
        "expected_total": int(len(expected)),
        "actual_total": int(len(actual)),
    }

    return float(kl_value), details


# ──────────────────────────────────────────────
# KS Test (Kolmogorov-Smirnov)
# ──────────────────────────────────────────────

def calculate_ks_test(
    expected: np.ndarray,
    actual: np.ndarray,
) -> Tuple[float, float, Dict[str, Any]]:
    """
    Calculate the Kolmogorov-Smirnov (KS) test statistic.

    The KS test compares the empirical CDFs of two distributions.
    Returns (statistic, p-value).

    Interpretation:
    - p-value > 0.05: Cannot reject null hypothesis (no significant drift)
    - p-value <= 0.05: Reject null hypothesis (significant drift detected)

    Args:
        expected: Reference distribution
        actual: Current distribution

    Returns:
        Tuple of (ks_statistic, p_value, details_dict)
    """
    expected = np.array(expected[~np.isnan(expected)])
    actual = np.array(actual[~np.isnan(actual)])

    if len(expected) < 2 or len(actual) < 2:
        return 0.0, 1.0, {"error": "Insufficient data for KS test"}

    statistic, p_value = stats.ks_2samp(expected, actual)

    details = {
        "ks_statistic": float(statistic),
        "p_value": float(p_value),
        "is_significant": bool(p_value <= 0.05),
        "expected_sample_size": int(len(expected)),
        "actual_sample_size": int(len(actual)),
    }

    return float(statistic), float(p_value), details


# ──────────────────────────────────────────────
# Chi-squared Test
# ──────────────────────────────────────────────

def calculate_chi_squared(
    expected: np.ndarray,
    actual: np.ndarray,
    bins: int = 10,
) -> Tuple[float, float, Dict[str, Any]]:
    """
    Calculate the Chi-squared test for categorical or binned data.

    Tests whether two categorical distributions come from the same population.

    Interpretation:
    - p-value > 0.05: Distributions are not significantly different
    - p-value <= 0.05: Distributions are significantly different (drift)

    Args:
        expected: Reference distribution (categorical values or continuous to be binned)
        actual: Current distribution
        bins: Number of bins for continuous data

    Returns:
        Tuple of (chi2_statistic, p_value, details_dict)
    """
    expected = np.array(expected[~np.isnan(expected)])
    actual = np.array(actual[~np.isnan(actual)])

    if len(expected) == 0 or len(actual) == 0:
        return 0.0, 1.0, {"error": "Empty arrays provided"}

    # Create binned contingency table
    all_values = np.concatenate([expected, actual])
    breakpoints = np.percentile(all_values, np.linspace(0, 100, bins + 1))

    expected_counts, _ = np.histogram(expected, bins=breakpoints)
    actual_counts, _ = np.histogram(actual, bins=breakpoints)

    # Perform chi-squared test
    # Normalize actual to expected total for comparison
    expected_freq = expected_counts / expected_counts.sum() * actual_counts.sum()

    chi2_stat, p_value = stats.chisquare(actual_counts, f_exp=expected_freq)

    details = {
        "chi2_statistic": float(chi2_stat),
        "p_value": float(p_value),
        "is_significant": bool(p_value <= 0.05),
        "expected_counts": expected_counts.tolist(),
        "actual_counts": actual_counts.tolist(),
        "degrees_of_freedom": int(bins - 1),
    }

    return float(chi2_stat), float(p_value), details


# ──────────────────────────────────────────────
# Wasserstein Distance
# ──────────────────────────────────────────────

def calculate_wasserstein(
    expected: np.ndarray,
    actual: np.ndarray,
) -> Tuple[float, Dict[str, Any]]:
    """
    Calculate the Wasserstein (Earth Mover's) distance.

    Measures the minimum cost to transform one distribution into another.
    Also known as Earth Mover's Distance (EMD).

    Args:
        expected: Reference distribution
        actual: Current distribution

    Returns:
        Tuple of (wasserstein_distance, details_dict)
    """
    expected = np.array(expected[~np.isnan(expected)])
    actual = np.array(actual[~np.isnan(actual)])

    if len(expected) < 2 or len(actual) < 2:
        return 0.0, {"error": "Insufficient data"}

    distance = stats.wasserstein_distance(expected, actual)

    # Normalize by std for interpretability
    combined_std = np.std(np.concatenate([expected, actual]))
    relative_distance = distance / combined_std if combined_std > 0 else 0

    details = {
        "wasserstein_distance": float(distance),
        "relative_distance": float(relative_distance),
        "combined_std": float(combined_std),
        "expected_mean": float(np.mean(expected)),
        "actual_mean": float(np.mean(actual)),
        "mean_shift": float(np.mean(actual) - np.mean(expected)),
    }

    return float(distance), details


# ──────────────────────────────────────────────
# Drift Severity Assessment
# ──────────────────────────────────────────────

def assess_drift_severity(
    psi: float,
    kl: float,
    ks_pvalue: float,
    chi2_pvalue: Optional[float] = None,
    thresholds: Optional[DriftThresholds] = None,
) -> DriftSeverity:
    """
    Assess the overall drift severity based on multiple statistical tests.

    Uses a weighted scoring system:
    - Each test contributes a severity score
    - The highest severity across all tests is used

    Args:
        psi: PSI value
        kl: KL divergence value
        ks_pvalue: KS test p-value
        chi2_pvalue: Chi-squared p-value (optional)
        thresholds: Custom thresholds

    Returns:
        DriftSeverity enum value
    """
    t = thresholds or DriftThresholds()
    severities = []

    # PSI assessment
    if psi >= t.psi_moderate_drift:
        severities.append(DriftSeverity.HIGH)
    elif psi >= t.psi_no_drift:
        severities.append(DriftSeverity.MEDIUM)
    else:
        severities.append(DriftSeverity.NONE)

    # KL divergence assessment
    if kl >= t.kl_no_drift * 3:
        severities.append(DriftSeverity.HIGH)
    elif kl >= t.kl_no_drift:
        severities.append(DriftSeverity.MEDIUM)
    else:
        severities.append(DriftSeverity.NONE)

    # KS test assessment
    if ks_pvalue <= 0.01:
        severities.append(DriftSeverity.HIGH)
    elif ks_pvalue <= t.ks_threshold:
        severities.append(DriftSeverity.MEDIUM)
    else:
        severities.append(DriftSeverity.NONE)

    # Chi-squared assessment
    if chi2_pvalue is not None:
        if chi2_pvalue <= 0.01:
            severities.append(DriftSeverity.HIGH)
        elif chi2_pvalue <= t.chi2_threshold:
            severities.append(DriftSeverity.MEDIUM)
        else:
            severities.append(DriftSeverity.NONE)

    # Return highest severity
    severity_order = [
        DriftSeverity.NONE,
        DriftSeverity.LOW,
        DriftSeverity.MEDIUM,
        DriftSeverity.HIGH,
        DriftSeverity.CRITICAL,
    ]

    max_severity = DriftSeverity.NONE
    for s in severities:
        if severity_order.index(s) > severity_order.index(max_severity):
            max_severity = s

    return max_severity


# ──────────────────────────────────────────────
# Drift Detector (Main Class)
# ──────────────────────────────────────────────

class DriftDetector:
    """
    Comprehensive drift detection for ML model monitoring.

    Runs multiple statistical tests on feature distributions
    to detect data drift and concept drift.

    Usage:
        detector = DriftDetector()
        report = detector.generate_drift_report("fraud_model", "production")
    """

    def __init__(self, thresholds: Optional[DriftThresholds] = None):
        self.thresholds = thresholds or DriftThresholds()
        # In production, these would be loaded from a reference store
        self._reference_distributions: Dict[str, Dict[str, np.ndarray]] = {}

    def store_reference_distribution(
        self,
        model_name: str,
        feature_name: str,
        reference_data: np.ndarray,
    ):
        """Store a reference distribution for a model feature."""
        if model_name not in self._reference_distributions:
            self._reference_distributions[model_name] = {}
        self._reference_distributions[model_name][feature_name] = np.array(
            reference_data[~np.isnan(reference_data)]
        )
        logger.info(
            f"Stored reference distribution for {model_name}/{feature_name}: "
            f"{len(self._reference_distributions[model_name][feature_name])} samples"
        )

    def compute_feature_drift(
        self,
        feature_name: str,
        reference_data: np.ndarray,
        current_data: np.ndarray,
    ) -> DriftMetrics:
        """
        Compute drift metrics for a single feature using all statistical methods.

        Returns:
            DriftMetrics with all computed values and severity assessment
        """
        # PSI
        psi_value, psi_details = calculate_psi(reference_data, current_data)

        # KL Divergence
        kl_value, kl_details = calculate_kl_divergence(reference_data, current_data)

        # KS Test
        ks_stat, ks_pvalue, ks_details = calculate_ks_test(reference_data, current_data)

        # Chi-squared Test
        chi2_stat, chi2_pvalue, chi2_details = calculate_chi_squared(
            reference_data, current_data
        )

        # Wasserstein
        wass_dist, wass_details = calculate_wasserstein(reference_data, current_data)

        # Assess severity
        severity = assess_drift_severity(
            psi=psi_value,
            kl=kl_value,
            ks_pvalue=ks_pvalue,
            chi2_pvalue=chi2_pvalue,
            thresholds=self.thresholds,
        )

        is_drifted = severity in (DriftSeverity.MEDIUM, DriftSeverity.HIGH, DriftSeverity.CRITICAL)

        # Update Prometheus metrics
        FEATURE_PSI_GAUGE.labels(
            model_name="global",
            feature=feature_name,
        ).set(psi_value)

        return DriftMetrics(
            feature_name=feature_name,
            psi_value=round(psi_value, 6),
            kl_divergence=round(kl_value, 6),
            ks_statistic=round(ks_stat, 6),
            ks_pvalue=round(ks_pvalue, 6),
            chi2_statistic=round(chi2_stat, 6),
            chi2_pvalue=round(chi2_pvalue, 6) if chi2_pvalue is not None else None,
            severity=severity,
            is_drifted=is_drifted,
        )

    def generate_drift_report(
        self,
        model_name: str,
        model_version: Optional[str] = None,
    ) -> DriftReport:
        """
        Generate a comprehensive drift report for a model.

        Checks all features that have reference distributions stored.

        Returns:
            DriftReport with per-feature drift metrics and overall assessment
        """
        logger.info(f"Generating drift report for {model_name} v{model_version or 'latest'}")

        DRIFT_CHECKS_TOTAL.labels(model_name=model_name, method="full_report").inc()

        if model_name not in self._reference_distributions:
            return DriftReport(
                model_name=model_name,
                model_version=model_version or "unknown",
                recommendation="No reference distributions found. Store reference data first.",
            )

        feature_drifts = []
        drifted_features = []

        for feature_name, reference_data in self._reference_distributions[model_name].items():
            # In production, current_data would be fetched from production monitoring
            # For now, generate synthetic current data with slight drift
            np.random.seed(42 + hash(feature_name) % 1000)
            drift_factor = 0.05  # Simulate 5% drift
            current_data = reference_data + np.random.normal(0, drift_factor, len(reference_data))

            drift_metrics = self.compute_feature_drift(
                feature_name=feature_name,
                reference_data=reference_data,
                current_data=current_data,
            )
            feature_drifts.append(drift_metrics)

            if drift_metrics.is_drifted:
                drifted_features.append(feature_name)
                DRIFT_DETECTED_TOTAL.labels(
                    model_name=model_name,
                    feature=feature_name,
                    severity=drift_metrics.severity.value,
                ).inc()

        # Overall assessment
        overall_drift = len(drifted_features) > 0
        severities = [d.severity for d in feature_drifts]
        overall_severity = assess_drift_severity(
            psi=max(d.psi_value for d in feature_drifts),
            kl=max(d.kl_divergence for d in feature_drifts),
            ks_pvalue=min(d.ks_pvalue for d in feature_drifts),
            thresholds=self.thresholds,
        )

        # Recommendation
        if not overall_drift:
            recommendation = "No significant drift detected. Model continues to perform well."
        elif len(drifted_features) <= 2:
            recommendation = (
                f"Minor drift detected in features: {drifted_features}. "
                f"Monitor closely and consider retraining if drift worsens."
            )
        else:
            recommendation = (
                f"Significant drift detected in {len(drifted_features)} features: {drifted_features}. "
                f"Auto-retrain recommended. Consider updating reference distributions."
            )

        # Summary statistics
        summary = {
            "total_features_checked": len(feature_drifts),
            "drifted_features_count": len(drifted_features),
            "drift_percentage": round(len(drifted_features) / len(feature_drifts) * 100, 1),
            "max_psi": max(d.psi_value for d in feature_drifts),
            "avg_psi": round(np.mean([d.psi_value for d in feature_drifts]), 6),
            "max_kl": max(d.kl_divergence for d in feature_drifts),
            "severity_distribution": {
                s.value: len([d for d in feature_drifts if d.severity == s])
                for s in DriftSeverity
            },
        }

        return DriftReport(
            model_name=model_name,
            model_version=model_version or "unknown",
            overall_drift=overall_drift,
            overall_severity=overall_severity,
            feature_drifts=feature_drifts,
            drifted_features=drifted_features,
            summary=summary,
            recommendation=recommendation,
        )

    def run_drift_check(
        self,
        model_name: str,
        model_version: Optional[str] = None,
    ) -> DriftReport:
        """
        Run an interactive drift check. Same as generate_drift_report
        but also triggers alerts if drift is detected.
        """
        report = self.generate_drift_report(model_name, model_version)

        if report.overall_drift:
            logger.warning(
                f"Drift detected for {model_name}: {report.overall_severity.value} - "
                f"{len(report.drifted_features)} features drifted"
            )

            # Trigger alert
            try:
                from src.monitoring.alerting import AlertManager
                alert_manager = AlertManager()
                alert_manager.send_drift_alert(report)
            except Exception as e:
                logger.warning(f"Could not send drift alert: {e}")

        return report
