"""
MLOps Hub - Model Registry Service
Manages model registration, versioning, staging, and promotion via MLflow.

© 2024 Sekouna KABA - DataSphere Innovation - https://datasphereinnovation.fr
"""

import os
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import mlflow
from mlflow import MlflowClient
from mlflow.entities import ViewType
from mlflow.exceptions import MlflowException
from loguru import logger
from prometheus_client import Counter, Gauge

from src.api.schemas import (
    ModelComparison,
    ModelInfo,
    ModelStage,
    ModelVersionInfo,
)
from src.core.config import settings

# ──────────────────────────────────────────────
# Prometheus Metrics
# ──────────────────────────────────────────────

MODELS_REGISTERED_TOTAL = Gauge(
    "mlops_models_registered_total",
    "Total number of registered models",
)

MODEL_VERSIONS_TOTAL = Counter(
    "mlops_model_versions_total",
    "Total model version registrations",
    ["model_name"],
)

MODEL_PROMOTIONS_TOTAL = Counter(
    "mlops_model_promotions_total",
    "Total model promotions",
    ["model_name", "target_stage"],
)


# ──────────────────────────────────────────────
# Stage Transition Rules
# ──────────────────────────────────────────────

VALID_TRANSITIONS: Dict[ModelStage, List[ModelStage]] = {
    ModelStage.NONE: [ModelStage.STAGING],
    ModelStage.STAGING: [ModelStage.PRODUCTION, ModelStage.ARCHIVED],
    ModelStage.PRODUCTION: [ModelStage.ARCHIVED, ModelStage.STAGING],
    ModelStage.ARCHIVED: [ModelStage.STAGING],
}


# ──────────────────────────────────────────────
# Model Registry Service
# ──────────────────────────────────────────────

class ModelRegistryService:
    """
    Service for managing ML models through their lifecycle.
    Handles registration, versioning, staging, and promotion.

    Staging Lifecycle:
        None → Staging → Production → Archived
            ↑_________________________↓
    """

    def __init__(self, tracking_uri: Optional[str] = None):
        self._tracking_uri = tracking_uri or settings.mlflow_tracking_uri
        self._client: Optional[MlflowClient] = None

    @property
    def client(self) -> MlflowClient:
        """Lazy-initialize the MLflow client."""
        if self._client is None:
            mlflow.set_tracking_uri(self._tracking_uri)
            self._client = MlflowClient(tracking_uri=self._tracking_uri)
            logger.info(f"MLflow client connected to {self._tracking_uri}")
        return self._client

    def register_model(
        self,
        name: str,
        version: Optional[str] = None,
        description: Optional[str] = None,
        framework: str = "sklearn",
        artifact_uri: Optional[str] = None,
        metrics: Optional[Dict[str, float]] = None,
        tags: Optional[Dict[str, str]] = None,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> ModelVersionInfo:
        """
        Register a new model version in the registry.

        Args:
            name: Model name
            version: Optional version string (auto-generated if None)
            description: Model description
            framework: ML framework used (sklearn, xgboost, etc.)
            artifact_uri: URI to model artifacts
            metrics: Evaluation metrics dictionary
            tags: Model tags
            parameters: Hyperparameters

        Returns:
            ModelVersionInfo with registration details
        """
        try:
            # Create or get registered model
            try:
                self.client.create_registered_model(name)
                logger.info(f"Created new registered model: {name}")
            except MlflowException as e:
                if "already exists" not in str(e):
                    raise

            # Create model version
            tags = tags or {}
            if description:
                tags["description"] = description
            if framework:
                tags["framework"] = framework

            if artifact_uri:
                model_version = self.client.create_model_version(
                    name=name,
                    source=artifact_uri,
                    run_id=tags.get("run_id"),
                    tags=tags,
                    description=description,
                )
            else:
                # Create a placeholder version without artifacts
                import tempfile
                temp_dir = tempfile.mkdtemp()
                placeholder_path = os.path.join(temp_dir, "model.placeholder")
                with open(placeholder_path, "w") as f:
                    f.write(f"Model: {name}\nVersion: {version}\nFramework: {framework}\n")

                model_version = self.client.create_model_version(
                    name=name,
                    source=f"file://{temp_dir}",
                    tags=tags,
                    description=description,
                )

            # Log metrics and parameters if provided
            if metrics:
                for key, value in metrics.items():
                    try:
                        self.client.log_model_version_metric(
                            name=name,
                            version=model_version.version,
                            key=key,
                            value=value,
                        )
                    except Exception:
                        logger.warning(f"Could not log metric {key} for {name}")

            if parameters:
                for key, value in parameters.items():
                    tags[f"param.{key}"] = str(value)

            # Update metrics count
            MODELS_REGISTERED_TOTAL.inc()
            MODEL_VERSIONS_TOTAL.labels(model_name=name).inc()

            logger.info(
                f"Model registered: {name} v{model_version.version} "
                f"(framework={framework})"
            )

            return ModelVersionInfo(
                version=model_version.version,
                stage=ModelStage.NONE,
                description=description,
                metrics=metrics,
                created_at=datetime.utcnow(),
                artifact_uri=artifact_uri,
                status="READY",
                run_id=tags.get("run_id"),
            )

        except Exception as e:
            logger.error(f"Failed to register model '{name}': {e}")
            raise

    def get_model(self, model_name: str) -> Optional[ModelInfo]:
        """Get detailed information about a registered model."""
        try:
            registered_model = self.client.get_registered_model(model_name)

            # Get latest versions
            versions = self.client.search_model_versions(
                f"name='{model_name}'"
            )

            # Get production and staging versions
            production_version = None
            staging_version = None
            all_versions = []

            for v in sorted(versions, key=lambda x: int(x.version), reverse=True):
                version_info = ModelVersionInfo(
                    version=v.version,
                    stage=ModelStage(v.current_stage) if v.current_stage else ModelStage.NONE,
                    description=v.description,
                    created_at=datetime.fromtimestamp(v.creation_timestamp / 1000) if v.creation_timestamp else None,
                    artifact_uri=v.source,
                    status=v.status,
                    run_id=v.run_id,
                )
                all_versions.append(version_info)

                if v.current_stage == "Production":
                    production_version = version_info
                elif v.current_stage == "Staging":
                    staging_version = version_info

            # Determine current stage
            current_stage = ModelStage.NONE
            if production_version:
                current_stage = ModelStage.PRODUCTION
            elif staging_version:
                current_stage = ModelStage.STAGING

            return ModelInfo(
                name=model_name,
                version=all_versions[0].version if all_versions else "0",
                stage=current_stage,
                description=registered_model.description,
                tags=registered_model.tags,
                created_at=datetime.fromtimestamp(registered_model.creation_timestamp / 1000) if registered_model.creation_timestamp else None,
            )

        except MlflowException as e:
            logger.error(f"Model '{model_name}' not found: {e}")
            return None
        except Exception as e:
            logger.error(f"Failed to get model '{model_name}': {e}")
            raise

    def promote_model(
        self,
        model_name: str,
        version: str,
        target_stage: ModelStage,
        comment: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Promote a model version to the target stage.

        Valid transitions:
            None → Staging
            Staging → Production
            Staging → Archived
            Production → Archived
            Production → Staging (rollback)
            Archived → Staging (restore)

        Args:
            model_name: Name of the model
            version: Version to promote
            target_stage: Target stage
            comment: Optional comment for the transition

        Returns:
            Dictionary with promotion result

        Raises:
            ValueError: If the transition is not valid
        """
        try:
            # Get current version info
            mv = self.client.get_model_version(model_name, version)
            current_stage = ModelStage(mv.current_stage) if mv.current_stage else ModelStage.NONE

            # Validate transition
            if target_stage not in VALID_TRANSITIONS.get(current_stage, []):
                valid_targets = [s.value for s in VALID_TRANSITIONS.get(current_stage, [])]
                raise ValueError(
                    f"Invalid transition: {current_stage.value} → {target_stage.value}. "
                    f"Valid targets from {current_stage.value}: {valid_targets}"
                )

            # Handle Production stage (archive previous production version)
            if target_stage == ModelStage.PRODUCTION:
                # Archive existing production version
                existing_prod = self.client.get_latest_versions(
                    model_name,
                    stages=["Production"],
                )
                for ep in existing_prod:
                    if ep.version != version:
                        logger.info(
                            f"Archiving previous production version: "
                            f"{model_name} v{ep.version}"
                        )
                        self.client.transition_model_version_stage(
                            name=model_name,
                            version=ep.version,
                            stage="Archived",
                            archive_existing_versions=False,
                        )

            # Perform the transition
            self.client.transition_model_version_stage(
                name=model_name,
                version=version,
                stage=target_stage.value,
                archive_existing_versions=True,
            )

            # Update metrics
            MODEL_PROMOTIONS_TOTAL.labels(
                model_name=model_name, target_stage=target_stage.value
            ).inc()

            result = {
                "model_name": model_name,
                "version": version,
                "previous_stage": current_stage.value,
                "new_stage": target_stage.value,
                "promoted_at": datetime.utcnow().isoformat(),
                "comment": comment,
            }

            logger.info(
                f"Model promoted: {model_name} v{version} "
                f"{current_stage.value} → {target_stage.value}"
            )

            # Trigger monitoring for newly promoted production model
            if target_stage == ModelStage.PRODUCTION:
                logger.info(f"Production model deployed: {model_name} v{version}")
                # The monitoring service will pick this up automatically

            return result

        except MlflowException as e:
            logger.error(f"Promotion failed: {e}")
            raise
        except ValueError:
            raise

    def list_models(
        self,
        stage: Optional[str] = None,
        search: Optional[str] = None,
    ) -> List[ModelInfo]:
        """
        List registered models, optionally filtered by stage and search term.
        """
        try:
            if search:
                models = self.client.search_registered_models(f"name LIKE '%{search}%'")
            else:
                models = self.client.search_registered_models()

            result = []
            for rm in models:
                model_info = self.get_model(rm.name)
                if model_info:
                    if stage and model_info.stage.value != stage:
                        continue
                    result.append(model_info)

            # Update metrics
            MODELS_REGISTERED_TOTAL.set(len(result))

            return result

        except Exception as e:
            logger.error(f"Failed to list models: {e}")
            raise

    def list_versions(self, model_name: str) -> List[ModelVersionInfo]:
        """List all versions of a specific model."""
        try:
            versions = self.client.search_model_versions(f"name='{model_name}'")
            result = []

            for v in sorted(versions, key=lambda x: int(x.version), reverse=True):
                # Get metrics for this version
                metrics = {}
                try:
                    mv = self.client.get_model_version(model_name, v.version)
                    if hasattr(mv, "metrics") and mv.metrics:
                        metrics = mv.metrics
                except Exception:
                    pass

                result.append(ModelVersionInfo(
                    version=v.version,
                    stage=ModelStage(v.current_stage) if v.current_stage else ModelStage.NONE,
                    description=v.description,
                    metrics=metrics if metrics else None,
                    created_at=datetime.fromtimestamp(v.creation_timestamp / 1000) if v.creation_timestamp else None,
                    artifact_uri=v.source,
                    status=v.status,
                    run_id=v.run_id,
                ))

            return result

        except Exception as e:
            logger.error(f"Failed to list versions for '{model_name}': {e}")
            raise

    def compare_versions(
        self,
        model_name: str,
        version_a: str,
        version_b: str,
    ) -> ModelComparison:
        """
        Compare two versions of a model based on their metrics.
        Provides a recommendation on which version performs better.
        """
        try:
            # Get version A metrics
            metrics_a = self._get_version_metrics(model_name, version_a)
            metrics_b = self._get_version_metrics(model_name, version_b)

            # Compare metrics
            comparison = {}
            all_metric_keys = set(list(metrics_a.keys()) + list(metrics_b.keys()))

            improvements = 0
            regressions = 0

            for key in sorted(all_metric_keys):
                val_a = metrics_a.get(key, 0)
                val_b = metrics_b.get(key, 0)

                # Determine if higher or lower is better
                higher_is_better = key in [
                    "accuracy", "f1", "precision", "recall", "roc_auc",
                    "r2", "explained_variance", "min_reciprocal_rank",
                ]

                diff = val_b - val_a
                if higher_is_better:
                    improved = diff > 0
                    pct_change = ((val_b - val_a) / (abs(val_a) + 1e-8)) * 100
                else:
                    improved = diff < 0
                    pct_change = ((val_a - val_b) / (abs(val_a) + 1e-8)) * 100

                if abs(diff) > 1e-8:
                    if improved:
                        improvements += 1
                    else:
                        regressions += 1

                comparison[key] = {
                    "version_a": val_a,
                    "version_b": val_b,
                    "difference": diff,
                    "percent_change": round(pct_change, 4),
                    "improved": improved,
                }

            # Recommendation
            if improvements > regressions:
                recommendation = f"Version {version_b} is recommended (better in {improvements} metrics)"
            elif regressions > improvements:
                recommendation = f"Version {version_a} is recommended (better in {regressions} metrics)"
            else:
                recommendation = "Both versions perform similarly"

            return ModelComparison(
                model_name=model_name,
                version_a=version_a,
                version_b=version_b,
                metrics_comparison=comparison,
                recommendation=recommendation,
            )

        except Exception as e:
            logger.error(f"Failed to compare versions: {e}")
            raise

    def _get_version_metrics(self, model_name: str, version: str) -> Dict[str, float]:
        """Get metrics for a specific model version."""
        metrics = {}
        try:
            mv = self.client.get_model_version(model_name, version)
            # Try to get logged metrics from the associated run
            if mv.run_id:
                run = self.client.get_run(mv.run_id)
                metrics = {k: v for k, v in run.data.metrics.items()}
        except Exception as e:
            logger.warning(f"Could not get metrics for {model_name} v{version}: {e}")

        return metrics

    def get_production_model(self, model_name: str) -> Optional[Dict[str, Any]]:
        """Get the current production version of a model."""
        try:
            versions = self.client.get_latest_versions(model_name, stages=["Production"])
            if not versions:
                return None

            v = versions[0]
            return {
                "name": model_name,
                "version": v.version,
                "stage": "Production",
                "artifact_uri": v.source,
                "run_id": v.run_id,
            }
        except Exception as e:
            logger.error(f"Failed to get production model: {e}")
            return None

    def delete_model(self, model_name: str) -> bool:
        """Delete a registered model and all its versions."""
        try:
            self.client.delete_registered_model(model_name)
            logger.info(f"Model deleted: {model_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete model '{model_name}': {e}")
            raise
