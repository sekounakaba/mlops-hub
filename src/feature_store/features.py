"""
MLOps Hub - Feature Definitions
Comprehensive feature definitions with transformations for all entities.

© 2024 Sekouna KABA - DataSphere Innovation - https://datasphereinnovation.fr
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any, Callable
from loguru import logger


# ──────────────────────────────────────────────
# Feature Transformation Functions
# ──────────────────────────────────────────────

def log_transform(series: pd.Series, eps: float = 1e-8) -> pd.Series:
    """Apply log1p transformation to a series for numerical stability."""
    return np.log1p(series.clip(lower=eps))


def z_score_normalize(series: pd.Series) -> pd.Series:
    """Z-score normalization (zero mean, unit variance)."""
    mean = series.mean()
    std = series.std()
    if std < 1e-8:
        return pd.Series(0, index=series.index, dtype=float)
    return (series - mean) / std


def min_max_normalize(series: pd.Series, min_val: float = 0.0, max_val: float = 1.0) -> pd.Series:
    """Min-max normalization to a specified range."""
    s_min = series.min()
    s_max = series.max()
    if s_max - s_min < 1e-8:
        return pd.Series(min_val, index=series.index, dtype=float)
    return (series - s_min) / (s_max - s_min) * (max_val - min_val) + min_val


def bucketize(series: pd.Series, bins: List[float], labels: Optional[List[str]] = None) -> pd.Series:
    """Discretize a continuous variable into bins."""
    return pd.cut(series, bins=bins, labels=labels, include_lowest=True)


def time_since(series: pd.Series, reference_time: Optional[datetime] = None) -> pd.Series:
    """Calculate time difference from a reference time in hours."""
    ref = reference_time or datetime.utcnow()
    return (ref - series).dt.total_seconds() / 3600


def one_hot_encode(series: pd.Series, categories: List[str]) -> pd.DataFrame:
    """One-hot encode a categorical series."""
    dummies = pd.get_dummies(series, prefix=series.name)
    for cat in categories:
        col = f"{series.name}_{cat}"
        if col not in dummies.columns:
            dummies[col] = 0
    return dummies


def cyclical_encode(series: pd.Series, max_val: int) -> pd.DataFrame:
    """Encode cyclical features (e.g., hour of day, day of week) using sin/cos."""
    angle = 2 * np.pi * series / max_val
    return pd.DataFrame({
        f"{series.name}_sin": np.sin(angle),
        f"{series.name}_cos": np.cos(angle),
    })


def rolling_aggregate(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
    windows: List[int],
    aggregations: List[str],
    date_col: str = "event_timestamp",
) -> pd.DataFrame:
    """Compute rolling aggregations for multiple windows."""
    df = df.sort_values([group_col, date_col])
    result = pd.DataFrame()
    for window in windows:
        for agg in aggregations:
            col_name = f"{value_col}_{agg}_{window}d"
            shifted = df.groupby(group_col)[value_col].transform(
                lambda x: x.rolling(f"{window}D", min_periods=1).agg(agg)
            )
            result[col_name] = shifted
    return result


def exponential_decay_weight(
    series: pd.Series,
    decay_rate: float = 0.1,
    date_col: str = "event_timestamp",
    reference_time: Optional[datetime] = None,
) -> pd.Series:
    """Apply exponential decay weighting based on time recency."""
    ref = reference_time or datetime.utcnow()
    age_hours = (ref - series).dt.total_seconds() / 3600
    return np.exp(-decay_rate * age_hours)


# ──────────────────────────────────────────────
# User Feature Transformations
# ──────────────────────────────────────────────

class UserFeatureTransformer:
    """Transforms for user entity features."""

    @staticmethod
    def compute_rfm_features(
        transactions_df: pd.DataFrame,
        reference_date: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Compute RFM (Recency, Frequency, Monetary) features.
        RFM is a classic segmentation technique for customer analysis.
        """
        ref_date = reference_date or datetime.utcnow()

        rfm = transactions_df.groupby("user_id").agg(
            recency_days=("event_timestamp", lambda x: (ref_date - x.max()).days),
            frequency=("transaction_id", "count"),
            monetary=("amount", "sum"),
            avg_transaction_value=("amount", "mean"),
            max_transaction_value=("amount", "max"),
            min_transaction_value=("amount", "min"),
            std_transaction_value=("amount", "std"),
            total_items=("item_count", "sum"),
        ).reset_index()

        # Normalize RFM scores (1-5 scale)
        for col in ["recency_days", "frequency", "monetary"]:
            rfm[f"{col}_score"] = pd.qcut(
                rfm[col],
                q=5,
                labels=[1, 2, 3, 4, 5],
                duplicates="drop",
            ).astype(int)

        rfm["rfm_total_score"] = (
            rfm["frequency_score"] + rfm["monetary_score"] - rfm["recency_days_score"]
        )

        return rfm

    @staticmethod
    def compute_behavioral_features(
        sessions_df: pd.DataFrame,
        reference_date: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Compute behavioral features from user sessions.
        """
        ref_date = reference_date or datetime.utcnow()

        features = sessions_df.groupby("user_id").agg(
            total_sessions_7d=("session_id", lambda x: x[
                (ref_date - timedelta(days=7)) <= sessions_df.loc[x.index, "event_timestamp"]
            ].count()),
            avg_session_duration_sec=("duration_seconds", "mean"),
            total_page_views_7d=("page_views", lambda x: x.sum()),
            avg_page_views_per_session=("page_views", "mean"),
            unique_pages_visited_7d=("page_url", lambda x: x.nunique()),
            bounce_rate=("bounce", "mean"),
            mobile_session_ratio=("device_type", lambda x: (x == "mobile").mean()),
        ).reset_index()

        return features

    @staticmethod
    def compute_engagement_score(
        recency_days: float,
        frequency: float,
        monetary: float,
        weights: Tuple[float, float, float] = (0.3, 0.3, 0.4),
    ) -> float:
        """
        Compute a composite engagement score from RFM values.
        Higher score indicates more engaged customer.
        """
        w_recency, w_freq, w_monetary = weights
        # Lower recency = higher engagement
        recency_score = max(0, 1.0 - recency_days / 365.0)
        freq_score = min(1.0, frequency / 100.0)
        monetary_score = min(1.0, monetary / 10000.0)

        return (
            w_recency * recency_score
            + w_freq * freq_score
            + w_monetary * monetary_score
        )


# ──────────────────────────────────────────────
# Product Feature Transformations
# ──────────────────────────────────────────────

class ProductFeatureTransformer:
    """Transforms for product entity features."""

    @staticmethod
    def compute_popularity_features(
        sales_df: pd.DataFrame,
        reference_date: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Compute product popularity and trend features."""
        ref_date = reference_date or datetime.utcnow()

        features = sales_df.groupby("product_id").agg(
            total_sales_30d=("quantity", lambda x: x[
                (ref_date - timedelta(days=30)) <= sales_df.loc[x.index, "event_timestamp"]
            ].sum()),
            total_revenue_30d=("revenue", lambda x: x[
                (ref_date - timedelta(days=30)) <= sales_df.loc[x.index, "event_timestamp"]
            ].sum()),
            unique_buyers_30d=("user_id", lambda x: x[
                (ref_date - timedelta(days=30)) <= sales_df.loc[x.index, "event_timestamp"]
            ].nunique()),
            avg_daily_sales_7d=("quantity", lambda x: x[
                (ref_date - timedelta(days=7)) <= sales_df.loc[x.index, "event_timestamp"]
            ].mean()),
            sales_velocity=("event_timestamp", lambda x: (
                x[(ref_date - timedelta(days=7)) <= x].count() / 7.0
                - x[(ref_date - timedelta(days=30)) <= x].count() / 30.0
            ) if len(x) > 0 else 0),
        ).reset_index()

        # Trend indicator: positive means increasing popularity
        features["trend_indicator"] = np.sign(features["sales_velocity"])

        return features

    @staticmethod
    def compute_competitiveness_score(
        price: float,
        avg_category_price: float,
        avg_rating: float,
        stock_quantity: int,
    ) -> float:
        """
        Compute a product competitiveness score.
        Considers pricing advantage, quality rating, and availability.
        """
        price_advantage = max(0, 1.0 - (price / avg_category_price))
        quality_score = min(1.0, avg_rating / 5.0)
        availability_score = min(1.0, stock_quantity / 100.0)

        return 0.4 * price_advantage + 0.4 * quality_score + 0.2 * availability_score


# ──────────────────────────────────────────────
# Transaction Feature Transformations
# ──────────────────────────────────────────────

class TransactionFeatureTransformer:
    """Transforms for transaction entity features."""

    @staticmethod
    def compute_transaction_risk_features(
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Compute risk-related features for fraud detection.
        """
        # Time-based features
        df["hour_of_day"] = df["event_timestamp"].dt.hour
        df["day_of_week"] = df["event_timestamp"].dt.dayofweek
        df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
        df["is_night"] = ((df["hour_of_day"] >= 22) | (df["hour_of_day"] <= 5)).astype(int)

        # Cyclical encoding for hour
        hour_cyc = cyclical_encode(df["hour_of_day"], max_val=24)
        df["hour_sin"] = hour_cyc["hour_of_day_sin"]
        df["hour_cos"] = hour_cyc["hour_of_day_cos"]

        # Amount-based features
        if "amount" in df.columns:
            df["log_amount"] = log_transform(df["amount"])
            df["amount_zscore"] = z_score_normalize(df["amount"])

        # User velocity features
        user_stats = df.groupby("user_id").agg(
            user_avg_amount=("amount", "mean"),
            user_std_amount=("amount", "std"),
            user_transaction_count=("transaction_id", "count"),
        ).reset_index()

        df = df.merge(user_stats, on="user_id", how="left")
        df["amount_vs_user_avg_ratio"] = df["amount"] / (df["user_avg_amount"] + 1e-8)
        df["amount_zscore_vs_user"] = (
            (df["amount"] - df["user_avg_amount"]) / (df["user_std_amount"] + 1e-8)
        )

        return df

    @staticmethod
    def compute_anomaly_scores(df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute basic anomaly scores for transactions.
        Uses statistical methods (z-score based) for quick anomaly detection.
        """
        if "amount" in df.columns:
            global_mean = df["amount"].mean()
            global_std = df["amount"].std()
            df["global_zscore"] = (
                (df["amount"] - global_mean) / (global_std + 1e-8)
            )
            df["is_amount_anomaly"] = (df["global_zscore"].abs() > 3).astype(int)

        return df


# ──────────────────────────────────────────────
# Feature Registry
# ──────────────────────────────────────────────

FEATURE_REGISTRY: Dict[str, Dict[str, Any]] = {
    "user": {
        "entity": "user_id",
        "feature_views": ["user_demographics", "user_behavior", "user_activity"],
        "transformer": UserFeatureTransformer,
        "features": {
            "demographics": [
                "age", "gender", "country", "city",
                "signup_days_ago", "account_tier",
            ],
            "behavioral": [
                "total_transactions_30d", "total_spend_30d",
                "avg_transaction_value_30d", "days_since_last_transaction",
                "favorite_category", "avg_basket_size", "return_rate_30d",
                "click_through_rate_7d", "session_count_7d",
            ],
            "realtime": [
                "current_page_views", "session_duration_seconds",
                "cart_items_count",
            ],
        },
    },
    "product": {
        "entity": "product_id",
        "feature_views": ["product_features"],
        "transformer": ProductFeatureTransformer,
        "features": {
            "catalog": [
                "category", "subcategory", "brand", "price",
                "discount_percentage", "stock_quantity",
            ],
            "quality": [
                "avg_rating", "review_count", "return_rate",
            ],
            "popularity": [
                "sales_rank", "is_new_product",
            ],
        },
    },
    "transaction": {
        "entity": "transaction_id",
        "feature_views": ["transaction_features"],
        "transformer": TransactionFeatureTransformer,
        "features": {
            "transactional": [
                "amount", "currency", "payment_method", "item_count",
                "hour_of_day", "day_of_week", "is_weekend",
                "device_type", "ip_country_match",
            ],
        },
    },
}


def get_feature_registry() -> Dict[str, Dict[str, Any]]:
    """Get the complete feature registry."""
    return FEATURE_REGISTRY


def get_features_for_entity(entity_name: str) -> Dict[str, Any]:
    """Get feature configuration for a specific entity."""
    if entity_name not in FEATURE_REGISTRY:
        raise ValueError(
            f"Unknown entity '{entity_name}'. "
            f"Available entities: {list(FEATURE_REGISTRY.keys())}"
        )
    return FEATURE_REGISTRY[entity_name]


def get_all_feature_names(entity_name: str) -> List[str]:
    """Get all feature names for an entity."""
    entity_config = get_features_for_entity(entity_name)
    all_features = []
    for category_features in entity_config["features"].values():
        all_features.extend(category_features)
    return all_features
