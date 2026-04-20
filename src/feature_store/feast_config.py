"""
MLOps Hub - Feast Feature Store Configuration
Defines feature store configuration, entities, data sources, and feature views.

© 2024 Sekouna KABA - DataSphere Innovation - https://datasphereinnovation.fr
"""

from datetime import timedelta
from typing import Optional

from feast import (
    Entity,
    FeatureService,
    FeatureView,
    Field,
    FileSource,
    KafkaSource,
    RequestSource,
    ValueType,
)
from feast.types import (
    Float32,
    Float64,
    Int32,
    Int64,
    String,
    Bool,
)
from feast.infra.online_stores.redis import RedisOnlineStore
from feast.infra.offline_stores.file_source import FileOfflineStore
from feast.data_source import PushSource
from loguru import logger

from src.core.config import settings

# ──────────────────────────────────────────────
# Feature Store Singleton
# ──────────────────────────────────────────────

_feature_store = None


def get_feature_store():
    """Get or create the Feast feature store instance."""
    global _feature_store
    if _feature_store is None:
        from feast import FeatureStore
        _feature_store = FeatureStore(
            project="mlops_hub",
            config={
                "project": "mlops_hub",
                "online_store": {
                    "type": "redis",
                    "connection_string": (
                        f"{settings.feast_online_store_host}:"
                        f"{settings.feast_online_store_port}"
                    ),
                },
                "offline_store": {
                    "type": "file",
                    "location": settings.feast_offline_store_uri,
                },
                "registry": {
                    "path": settings.feast_offline_store_uri + "/feature_store/registry.db",
                },
            },
        )
        logger.info("Feast Feature Store initialized")
    return _feature_store


# ──────────────────────────────────────────────
# Entities
# ──────────────────────────────────────────────

user_entity = Entity(
    name="user_id",
    value_type=ValueType.INT64,
    description="Unique identifier for a user",
    join_keys=["user_id"],
)

product_entity = Entity(
    name="product_id",
    value_type=ValueType.INT64,
    description="Unique identifier for a product",
    join_keys=["product_id"],
)

transaction_entity = Entity(
    name="transaction_id",
    value_type=ValueType.STRING,
    description="Unique identifier for a transaction",
    join_keys=["transaction_id"],
)

merchant_entity = Entity(
    name="merchant_id",
    value_type=ValueType.INT64,
    description="Unique identifier for a merchant",
    join_keys=["merchant_id"],
)


# ──────────────────────────────────────────────
# Data Sources
# ──────────────────────────────────────────────

# User data source (batch)
user_data_source = FileSource(
    name="user_data_source",
    path=settings.feast_offline_store_uri + "/feature_data/user_features.parquet",
    event_timestamp_column="event_timestamp",
    created_timestamp_column="created_timestamp",
    description="User demographic and behavioral features (batch source)",
)

# Product data source (batch)
product_data_source = FileSource(
    name="product_data_source",
    path=settings.feast_offline_store_uri + "/feature_data/product_features.parquet",
    event_timestamp_column="event_timestamp",
    created_timestamp_column="created_timestamp",
    description="Product catalog features (batch source)",
)

# Transaction data source (batch)
transaction_data_source = FileSource(
    name="transaction_data_source",
    path=settings.feast_offline_store_uri + "/feature_data/transaction_features.parquet",
    event_timestamp_column="event_timestamp",
    created_timestamp_column="created_timestamp",
    description="Transaction-level aggregated features (batch source)",
)

# Real-time user activity (streaming)
user_activity_source = RequestSource(
    name="user_activity_request",
    schema=[
        Field(name="user_id", dtype=Int64),
        Field(name="current_page_views", dtype=Int32),
        Field(name="session_duration_seconds", dtype=Float32),
        Field(name="cart_items_count", dtype=Int32),
    ],
)


# ──────────────────────────────────────────────
# Feature Views
# ──────────────────────────────────────────────

# User Demographics Feature View
user_demographics_fv = FeatureView(
    name="user_demographics",
    entities=[user_entity],
    ttl=timedelta(days=30),
    schema=[
        Field(name="age", dtype=Int32, description="User age"),
        Field(name="gender", dtype=String, description="User gender"),
        Field(name="country", dtype=String, description="User country code"),
        Field(name="city", dtype=String, description="User city"),
        Field(name="signup_days_ago", dtype=Int32, description="Days since signup"),
        Field(name="account_tier", dtype=String, description="Account tier (free, premium, enterprise)"),
    ],
    source=user_data_source,
    description="User demographic features",
)

# User Behavioral Feature View
user_behavior_fv = FeatureView(
    name="user_behavior",
    entities=[user_entity],
    ttl=timedelta(hours=6),
    schema=[
        Field(name="total_transactions_30d", dtype=Int32, description="Total transactions in last 30 days"),
        Field(name="total_spend_30d", dtype=Float64, description="Total spend in last 30 days"),
        Field(name="avg_transaction_value_30d", dtype=Float64, description="Avg transaction value in last 30 days"),
        Field(name="total_transactions_7d", dtype=Int32, description="Total transactions in last 7 days"),
        Field(name="days_since_last_transaction", dtype=Int32, description="Days since last transaction"),
        Field(name="favorite_category", dtype=String, description="Most purchased category"),
        Field(name="avg_basket_size", dtype=Float32, description="Average items per basket"),
        Field(name="return_rate_30d", dtype=Float32, description="Return rate in last 30 days"),
        Field(name="click_through_rate_7d", dtype=Float32, description="CTR in last 7 days"),
        Field(name="session_count_7d", dtype=Int32, description="Number of sessions in last 7 days"),
    ],
    source=user_data_source,
    description="User behavioral features aggregated from transactions",
)

# User Activity Feature View (on-demand / request-time)
user_activity_fv = FeatureView(
    name="user_activity",
    entities=[user_entity],
    ttl=timedelta(minutes=30),
    schema=[
        Field(name="current_page_views", dtype=Int32, description="Current session page views"),
        Field(name="session_duration_seconds", dtype=Float32, description="Current session duration"),
        Field(name="cart_items_count", dtype=Int32, description="Items in current cart"),
    ],
    source=user_activity_source,
    description="Real-time user activity features computed at request time",
)

# Product Features Feature View
product_features_fv = FeatureView(
    name="product_features",
    entities=[product_entity],
    ttl=timedelta(days=7),
    schema=[
        Field(name="category", dtype=String, description="Product category"),
        Field(name="subcategory", dtype=String, description="Product subcategory"),
        Field(name="brand", dtype=String, description="Product brand"),
        Field(name="price", dtype=Float64, description="Product price"),
        Field(name="discount_percentage", dtype=Float32, description="Current discount %"),
        Field(name="stock_quantity", dtype=Int32, description="Current stock level"),
        Field(name="avg_rating", dtype=Float32, description="Average customer rating"),
        Field(name="review_count", dtype=Int32, description="Number of reviews"),
        Field(name="sales_rank", dtype=Int32, description="Sales ranking"),
        Field(name="is_new_product", dtype=Bool, description="Whether product is new (< 30 days)"),
        Field(name="return_rate", dtype=Float32, description="Historical return rate"),
    ],
    source=product_data_source,
    description="Product catalog and sales features",
)

# Transaction Features Feature View
transaction_features_fv = FeatureView(
    name="transaction_features",
    entities=[transaction_entity, user_entity],
    ttl=timedelta(days=90),
    schema=[
        Field(name="amount", dtype=Float64, description="Transaction amount"),
        Field(name="currency", dtype=String, description="Transaction currency"),
        Field(name="payment_method", dtype=String, description="Payment method used"),
        Field(name="item_count", dtype=Int32, description="Number of items"),
        Field(name="is_fraud", dtype=Bool, description="Fraud label"),
        Field(name="hour_of_day", dtype=Int32, description="Hour of transaction"),
        Field(name="day_of_week", dtype=Int32, description="Day of week (0=Monday)"),
        Field(name="is_weekend", dtype=Bool, description="Whether transaction was on weekend"),
        Field(name="device_type", dtype=String, description="Device used for transaction"),
        Field(name="ip_country_match", dtype=Bool, description="Whether IP country matches billing country"),
    ],
    source=transaction_data_source,
    description="Transaction-level features for fraud detection",
)


# ──────────────────────────────────────────────
# Feature Services
# ──────────────────────────────────────────────

# Fraud detection feature service
fraud_detection_fs = FeatureService(
    name="fraud_detection_service",
    features=[
        user_demographics_fv[["age", "country", "signup_days_ago", "account_tier"]],
        user_behavior_fv[[
            "total_transactions_30d", "total_spend_30d",
            "avg_transaction_value_30d", "days_since_last_transaction",
            "return_rate_30d",
        ]],
        user_activity_fv[["current_page_views", "session_duration_seconds", "cart_items_count"]],
        transaction_features_fv[[
            "amount", "payment_method", "item_count",
            "hour_of_day", "day_of_week", "is_weekend",
            "device_type", "ip_country_match",
        ]],
    ],
    description="Feature service for fraud detection model",
)

# Recommendation feature service
recommendation_fs = FeatureService(
    name="recommendation_service",
    features=[
        user_demographics_fv[["age", "country", "account_tier"]],
        user_behavior_fv[[
            "favorite_category", "avg_basket_size",
            "total_transactions_30d", "click_through_rate_7d",
        ]],
        product_features_fv[[
            "category", "price", "avg_rating", "sales_rank",
            "is_new_product", "stock_quantity",
        ]],
    ],
    description="Feature service for product recommendation model",
)

# Churn prediction feature service
churn_prediction_fs = FeatureService(
    name="churn_prediction_service",
    features=[
        user_demographics_fv[["age", "country", "signup_days_ago", "account_tier"]],
        user_behavior_fv[[
            "total_transactions_30d", "total_transactions_7d",
            "days_since_last_transaction", "avg_transaction_value_30d",
            "session_count_7d", "return_rate_30d",
        ]],
    ],
    description="Feature service for customer churn prediction model",
)


# ──────────────────────────────────────────────
# Registry Definition
# ──────────────────────────────────────────────

ENTITIES = [
    user_entity,
    product_entity,
    transaction_entity,
    merchant_entity,
]

FEATURE_VIEWS = [
    user_demographics_fv,
    user_behavior_fv,
    user_activity_fv,
    product_features_fv,
    transaction_features_fv,
]

FEATURE_SERVICES = [
    fraud_detection_fs,
    recommendation_fs,
    churn_prediction_fs,
]

DATA_SOURCES = [
    user_data_source,
    product_data_source,
    transaction_data_source,
    user_activity_source,
]
