"""
MLOps Hub - Feature Retrieval Service
Handles online and offline feature retrieval with point-in-time correctness.

© 2024 Sekouna KABA - DataSphere Innovation - https://datasphereinnovation.fr
"""

import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Union

import pandas as pd
import numpy as np
from loguru import logger
from prometheus_client import Counter, Histogram

from src.api.schemas import FeatureResponse
from src.feature_store.feast_config import get_feature_store
from src.feature_store.features import get_features_for_entity, get_all_feature_names

# ──────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────

FEATURE_RETRIEVAL_COUNTER = Counter(
    "mlops_feature_retrievals_total",
    "Total feature retrieval operations",
    ["store_type", "entity", "status"],
)

FEATURE_RETRIEVAL_LATENCY = Histogram(
    "mlops_feature_retrieval_duration_seconds",
    "Feature retrieval duration in seconds",
    ["store_type", "entity"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)

FEATURE_COUNT_HISTOGRAM = Histogram(
    "mlops_features_retrieved_count",
    "Number of features retrieved per request",
    buckets=[1, 5, 10, 20, 50, 100],
)


# ──────────────────────────────────────────────
# Feature Service
# ──────────────────────────────────────────────

class FeatureService:
    """
    Unified feature retrieval service supporting both online and offline stores.
    Provides point-in-time correct feature retrieval for training data.
    """

    def __init__(self):
        self._store = None
        self._entity_config_cache: Dict[str, Dict] = {}

    @property
    def store(self):
        """Lazy-load the feature store."""
        if self._store is None:
            self._store = get_feature_store()
        return self._store

    def _get_entity_config(self, entity_name: str) -> Dict:
        """Get cached entity configuration."""
        if entity_name not in self._entity_config_cache:
            self._entity_config_cache[entity_name] = get_features_for_entity(entity_name)
        return self._entity_config_cache[entity_name]

    def retrieve_features(
        self,
        entity_name: str,
        entity_keys: List[Union[str, int]],
        feature_names: Optional[List[str]] = None,
        store_type: str = "online",
    ) -> FeatureResponse:
        """
        Retrieve features from the online or offline store.

        Args:
            entity_name: Name of the entity (e.g., 'user', 'product')
            entity_keys: List of entity keys to retrieve features for
            feature_names: Specific features to retrieve (None = all entity features)
            store_type: 'online' or 'offline'

        Returns:
            FeatureResponse with retrieved features
        """
        start_time = time.time()
        status = "success"

        try:
            entity_config = self._get_entity_config(entity_name)
            entity_type = entity_config["entity"]

            # Build entity rows for retrieval
            entity_rows = [{entity_type: key} for key in entity_keys]

            logger.info(
                f"Retrieving features for {len(entity_keys)} {entity_name}(s) "
                f"from {store_type} store"
            )

            if store_type == "online":
                features = self._retrieve_online(
                    entity_name=entity_name,
                    entity_type=entity_type,
                    entity_rows=entity_rows,
                    feature_names=feature_names,
                )
            else:
                features = self._retrieve_offline(
                    entity_name=entity_name,
                    entity_type=entity_type,
                    entity_rows=entity_rows,
                    feature_names=feature_names,
                )

            duration = time.time() - start_time
            FEATURE_RETRIEVAL_LATENCY.labels(
                store_type=store_type, entity=entity_name
            ).observe(duration)
            FEATURE_RETRIEVAL_COUNTER.labels(
                store_type=store_type, entity=entity_name, status=status
            ).inc()

            return FeatureResponse(
                entity_name=entity_name,
                entity_keys=entity_keys,
                features=features,
                retrieved_at=datetime.utcnow(),
                count=len(features),
            )

        except Exception as e:
            status = "error"
            duration = time.time() - start_time
            FEATURE_RETRIEVAL_LATENCY.labels(
                store_type=store_type, entity=entity_name
            ).observe(duration)
            FEATURE_RETRIEVAL_COUNTER.labels(
                store_type=store_type, entity=entity_name, status=status
            ).inc()
            logger.error(f"Feature retrieval error: {e}")
            raise

    def _retrieve_online(
        self,
        entity_name: str,
        entity_type: str,
        entity_rows: List[Dict],
        feature_names: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve features from the online store (Redis).
        Low-latency retrieval for real-time predictions.
        """
        from feast import FeatureService
        from src.feature_store.feast_config import FEATURE_SERVICES

        # Find matching feature service or build entity features
        feature_service = None
        for fs in FEATURE_SERVICES:
            if entity_name in fs.name:
                feature_service = fs
                break

        if feature_service:
            result = self.store.get_online_features(
                features=feature_service,
                entity_rows=entity_rows,
            )
        else:
            # Direct feature view retrieval
            entity_config = self._get_entity_config(entity_name)
            all_features = get_all_feature_names(entity_name)
            features_to_get = feature_names if feature_names else all_features

            result = self.store.get_online_features(
                features=features_to_get,
                entity_rows=entity_rows,
            )

        # Convert to list of dicts
        df = result.to_df()
        # Remove internal feast columns
        internal_cols = [
            "event_timestamp", "created_timestamp", "__feast_entity_row",
        ]
        df = df.drop(columns=[c for c in internal_cols if c in df.columns], errors="ignore")

        # Handle NaN values
        df = df.replace({np.nan: None})

        return df.to_dict(orient="records")

    def _retrieve_offline(
        self,
        entity_name: str,
        entity_type: str,
        entity_rows: List[Dict],
        feature_names: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve features from the offline store.
        Used for batch training data preparation.
        """
        entity_config = self._get_entity_config(entity_name)
        all_features = get_all_feature_names(entity_name)
        features_to_get = feature_names if feature_names else all_features

        # Create entity DataFrame
        entity_df = pd.DataFrame(entity_rows)

        # Get historical features with point-in-time correctness
        entity_df["event_timestamp"] = datetime.utcnow()
        entity_df["created_timestamp"] = datetime.utcnow()

        result_df = self.store.get_historical_features(
            entity_df=entity_df,
            features=features_to_get,
        ).to_df()

        # Clean up internal columns
        internal_cols = ["event_timestamp", "created_timestamp"]
        result_df = result_df.drop(columns=[c for c in internal_cols if c in result_df.columns], errors="ignore")
        result_df = result_df.replace({np.nan: None})

        return result_df.to_dict(orient="records")

    def batch_retrieve_features(
        self,
        entity_name: str,
        entity_table: str,
        feature_names: Optional[List[str]] = None,
        timestamp_column: str = "event_timestamp",
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> FeatureResponse:
        """
        Batch retrieve features from the offline store with point-in-time correctness.

        Args:
            entity_name: Name of the entity
            entity_table: Path to the entity table (CSV or Parquet)
            feature_names: Specific features to retrieve
            timestamp_column: Column containing event timestamps
            start_date: Optional start of time range filter
            end_date: Optional end of time range filter

        Returns:
            FeatureResponse with batch-retrieved features
        """
        start_time = time.time()
        status = "success"

        try:
            # Load entity table
            if entity_table.endswith(".parquet"):
                entity_df = pd.read_parquet(entity_table)
            elif entity_table.endswith(".csv"):
                entity_df = pd.read_csv(entity_table)
            else:
                raise ValueError(f"Unsupported file format: {entity_table}")

            # Apply time range filters
            if timestamp_column in entity_df.columns:
                entity_df[timestamp_column] = pd.to_datetime(entity_df[timestamp_column])
                if start_date:
                    entity_df = entity_df[entity_df[timestamp_column] >= start_date]
                if end_date:
                    entity_df = entity_df[entity_df[timestamp_column] <= end_date]

            # Ensure required columns exist
            entity_config = self._get_entity_config(entity_name)
            entity_type = entity_config["entity"]

            if entity_type not in entity_df.columns:
                raise ValueError(
                    f"Entity column '{entity_type}' not found in table. "
                    f"Available columns: {list(entity_df.columns)}"
                )

            # Get all feature names if not specified
            all_features = get_all_feature_names(entity_name)
            features_to_get = feature_names if feature_names else all_features

            # Historical feature retrieval (point-in-time correct)
            if timestamp_column not in entity_df.columns:
                entity_df[timestamp_column] = datetime.utcnow()

            entity_df["created_timestamp"] = datetime.utcnow()

            logger.info(
                f"Batch retrieving features for {len(entity_df)} rows "
                f"from {entity_name} entity"
            )

            result_df = self.store.get_historical_features(
                entity_df=entity_df,
                features=features_to_get,
            ).to_df()

            # Clean up internal columns
            internal_cols = [timestamp_column, "created_timestamp"]
            result_df = result_df.drop(columns=[c for c in internal_cols if c in result_df.columns], errors="ignore")
            result_df = result_df.replace({np.nan: None})

            duration = time.time() - start_time
            FEATURE_RETRIEVAL_LATENCY.labels(
                store_type="offline", entity=entity_name
            ).observe(duration)
            FEATURE_RETRIEVAL_COUNTER.labels(
                store_type="offline", entity=entity_name, status=status
            ).inc()
            FEATURE_COUNT_HISTOGRAM.observe(len(features_to_get))

            return FeatureResponse(
                entity_name=entity_name,
                entity_keys=entity_df[entity_type].tolist(),
                features=result_df.to_dict(orient="records"),
                retrieved_at=datetime.utcnow(),
                count=len(result_df),
            )

        except Exception as e:
            status = "error"
            FEATURE_RETRIEVAL_COUNTER.labels(
                store_type="offline", entity=entity_name, status=status
            ).inc()
            logger.error(f"Batch feature retrieval error: {e}")
            raise

    def get_feature_statistics(
        self,
        entity_name: str,
        feature_view_name: str,
    ) -> Dict[str, Any]:
        """
        Get statistics for a feature view from the offline store.

        Returns:
            Dictionary with feature statistics (mean, std, min, max, null count)
        """
        try:
            all_features = get_all_feature_names(entity_name)

            result_df = self.store.get_historical_features(
                entity_df=pd.DataFrame({entity_name: [0]}),
                features=all_features,
            ).to_df()

            stats = {}
            for col in result_df.columns:
                if result_df[col].dtype in [np.float64, np.float32, np.int64, np.int32]:
                    stats[col] = {
                        "mean": float(result_df[col].mean()),
                        "std": float(result_df[col].std()),
                        "min": float(result_df[col].min()),
                        "max": float(result_df[col].max()),
                        "null_count": int(result_df[col].isnull().sum()),
                        "null_percentage": float(result_df[col].isnull().mean() * 100),
                    }
                else:
                    stats[col] = {
                        "unique_count": int(result_df[col].nunique()),
                        "top_value": str(result_df[col].mode().iloc[0]) if len(result_df[col].mode()) > 0 else None,
                        "null_count": int(result_df[col].isnull().sum()),
                        "null_percentage": float(result_df[col].isnull().mean() * 100),
                    }

            return stats

        except Exception as e:
            logger.error(f"Failed to get feature statistics: {e}")
            raise

    def materialize_features(
        self,
        start_date: datetime,
        end_date: datetime,
        feature_view_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Materialize features from the offline store to the online store.

        Args:
            start_date: Start of the time range to materialize
            end_date: End of the time range to materialize
            feature_view_names: Specific feature views (None = all)

        Returns:
            Materialization result with counts and duration
        """
        start_time = time.time()

        try:
            logger.info(
                f"Materializing features from {start_date} to {end_date}"
            )

            if feature_view_names:
                feature_views = [self.store.get_feature_view(name) for name in feature_view_names]
            else:
                feature_views = self.store.list_feature_views().values()

            results = {}
            for fv in feature_views:
                logger.info(f"  Materializing feature view: {fv.name}")
                try:
                    self.store.materialize(
                        feature_views=[fv],
                        start_date=start_date,
                        end_date=end_date,
                    )
                    results[fv.name] = {"status": "success"}
                except Exception as e:
                    results[fv.name] = {"status": "error", "message": str(e)}
                    logger.error(f"  Failed to materialize {fv.name}: {e}")

            duration = time.time() - start_time
            logger.info(f"Materialization completed in {duration:.2f}s")

            return {
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "duration_seconds": duration,
                "results": results,
            }

        except Exception as e:
            logger.error(f"Feature materialization failed: {e}")
            raise
