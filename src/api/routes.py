"""
MLOps Hub - REST API Routes
All API endpoints for Feature Store, Model Registry, Pipelines, Monitoring, and Experiments.

© 2024 Sekouna KABA - DataSphere Innovation - https://datasphereinnovation.fr
"""

import uuid
from datetime import datetime
from typing import Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, Depends
from loguru import logger

from src.api.schemas import (
    AlertChannel,
    AlertResponse,
    AlertRule,
    DeploymentStrategy,
    DriftReport,
    DriftSeverity,
    ExperimentCreateRequest,
    ExperimentInfo,
    FeatureBatchRetrieveRequest,
    FeatureResponse,
    FeatureRetrieveRequest,
    FeatureViewInfo,
    HealthResponse,
    ModelComparison,
    ModelInfo,
    ModelPerformanceMetrics,
    ModelPromoteRequest,
    ModelRegisterRequest,
    ModelStage,
    ModelVersionInfo,
    PipelineRunRequest,
    PipelineStatus,
    PipelineStatusResponse,
    SuccessResponse,
)

api_router = APIRouter()


# ──────────────────────────────────────────────
# Health & System
# ──────────────────────────────────────────────

@api_router.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        service="mlops-hub",
        version="1.0.0",
        components={
            "api": {"status": "ok"},
            "feature_store": {"status": "connected"},
            "model_registry": {"status": "connected"},
            "monitoring": {"status": "active"},
        },
    )


# ──────────────────────────────────────────────
# Feature Store Routes
# ──────────────────────────────────────────────

@api_router.post(
    "/features/retrieve",
    response_model=FeatureResponse,
    tags=["Feature Store"],
    summary="Retrieve features from the online store",
)
async def retrieve_features(request: FeatureRetrieveRequest):
    """Retrieve features for given entity keys from the feature store."""
    try:
        from src.feature_store.feature_service import FeatureService
        service = FeatureService()
        result = service.retrieve_features(
            entity_name=request.entity_name,
            entity_keys=request.entity_keys,
            feature_names=request.feature_names,
            store_type=request.store_type.value,
        )
        return result
    except Exception as e:
        logger.error(f"Feature retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@api_router.post(
    "/features/batch-retrieve",
    response_model=FeatureResponse,
    tags=["Feature Store"],
    summary="Batch retrieve features from the offline store",
)
async def batch_retrieve_features(request: FeatureBatchRetrieveRequest):
    """Retrieve features in batch from the offline store with point-in-time correctness."""
    try:
        from src.feature_store.feature_service import FeatureService
        service = FeatureService()
        result = service.batch_retrieve_features(
            entity_name=request.entity_name,
            entity_table=request.entity_table,
            feature_names=request.feature_names,
            timestamp_column=request.timestamp_column,
            start_date=request.start_date,
            end_date=request.end_date,
        )
        return result
    except Exception as e:
        logger.error(f"Batch feature retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@api_router.get(
    "/features/views",
    response_model=List[FeatureViewInfo],
    tags=["Feature Store"],
    summary="List all feature views",
)
async def list_feature_views():
    """List all available feature views in the feature store."""
    try:
        from src.feature_store.feast_config import get_feature_store
        fs = get_feature_store()
        views = []
        for fv_name, fv in fs.list_feature_views().items():
            views.append(FeatureViewInfo(
                name=fv_name,
                entities=[e.name for e in fv.entities],
                features=[f.name for f in fv.features],
                ttl=fv.ttl,
                online=fv.online,
            ))
        return views
    except Exception as e:
        logger.error(f"Failed to list feature views: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@api_router.get(
    "/features/entities",
    tags=["Feature Store"],
    summary="List all entities",
)
async def list_entities():
    """List all entities defined in the feature store."""
    try:
        from src.feature_store.feast_config import get_feature_store
        fs = get_feature_store()
        entities = []
        for entity_name, entity in fs.list_entities().items():
            entities.append({
                "name": entity_name,
                "value_type": str(entity.value_type),
                "join_keys": entity.join_keys,
                "description": entity.description,
            })
        return entities
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ──────────────────────────────────────────────
# Model Registry Routes
# ──────────────────────────────────────────────

@api_router.get(
    "/models",
    response_model=List[ModelInfo],
    tags=["Model Registry"],
    summary="List all registered models",
)
async def list_models(
    stage: Optional[ModelStage] = Query(None, description="Filter by stage"),
    search: Optional[str] = Query(None, description="Search by name"),
):
    """List all models in the registry, optionally filtered by stage."""
    try:
        from src.model_registry.service import ModelRegistryService
        service = ModelRegistryService()
        models = service.list_models(stage=stage.value if stage else None, search=search)
        return models
    except Exception as e:
        logger.error(f"Failed to list models: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@api_router.get(
    "/models/{model_name}",
    response_model=ModelInfo,
    tags=["Model Registry"],
    summary="Get model details",
)
async def get_model(model_name: str):
    """Get detailed information about a specific model."""
    try:
        from src.model_registry.service import ModelRegistryService
        service = ModelRegistryService()
        model = service.get_model(model_name)
        if not model:
            raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")
        return model
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@api_router.post(
    "/models/register",
    response_model=ModelVersionInfo,
    tags=["Model Registry"],
    summary="Register a new model version",
)
async def register_model(request: ModelRegisterRequest):
    """Register a new model version in the registry."""
    try:
        from src.model_registry.service import ModelRegistryService
        service = ModelRegistryService()
        version = service.register_model(
            name=request.name,
            version=request.version,
            description=request.description,
            framework=request.framework,
            artifact_uri=request.artifact_uri,
            metrics=request.metrics,
            tags=request.tags,
            parameters=request.parameters,
        )
        logger.info(f"Model registered: {request.name} v{version.version}")
        return version
    except Exception as e:
        logger.error(f"Failed to register model: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@api_router.post(
    "/models/promote",
    response_model=SuccessResponse,
    tags=["Model Registry"],
    summary="Promote a model to a target stage",
)
async def promote_model(request: ModelPromoteRequest):
    """
    Promote a model version to the next stage.
    Valid transitions: None -> Staging -> Production -> Archived
    """
    try:
        from src.model_registry.service import ModelRegistryService
        service = ModelRegistryService()
        result = service.promote_model(
            model_name=request.model_name,
            version=request.version,
            target_stage=request.target_stage,
            comment=request.comment,
        )
        logger.info(
            f"Model promoted: {request.model_name} v{request.version} -> {request.target_stage}"
        )
        return SuccessResponse(
            message=f"Model '{request.model_name}' v{request.version} promoted to {request.target_stage}",
            data=result,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@api_router.get(
    "/models/{model_name}/versions",
    response_model=List[ModelVersionInfo],
    tags=["Model Registry"],
    summary="List all versions of a model",
)
async def list_model_versions(model_name: str):
    """List all versions of a specific model."""
    try:
        from src.model_registry.service import ModelRegistryService
        service = ModelRegistryService()
        versions = service.list_versions(model_name)
        return versions
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@api_router.post(
    "/models/{model_name}/compare",
    response_model=ModelComparison,
    tags=["Model Registry"],
    summary="Compare two model versions",
)
async def compare_models(
    model_name: str,
    version_a: str = Query(..., description="First version"),
    version_b: str = Query(..., description="Second version"),
):
    """Compare two versions of a model based on metrics."""
    try:
        from src.model_registry.service import ModelRegistryService
        service = ModelRegistryService()
        comparison = service.compare_versions(model_name, version_a, version_b)
        return comparison
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ──────────────────────────────────────────────
# Pipeline Routes
# ──────────────────────────────────────────────

@api_router.post(
    "/pipelines/run",
    response_model=PipelineStatusResponse,
    tags=["Pipelines"],
    summary="Trigger a training pipeline run",
)
async def run_pipeline(request: PipelineRunRequest):
    """Trigger a new training pipeline run."""
    try:
        from src.pipeline.training_pipeline import run_training_pipeline
        result = run_training_pipeline(
            pipeline_name=request.pipeline_name,
            experiment_name=request.experiment_name,
            parameters=request.parameters or {},
            model_name=request.model_name,
            data_source=request.data_source,
            feature_view=request.feature_view,
        )
        return result
    except Exception as e:
        logger.error(f"Pipeline run failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@api_router.get(
    "/pipelines/{run_id}/status",
    response_model=PipelineStatusResponse,
    tags=["Pipelines"],
    summary="Get pipeline run status",
)
async def get_pipeline_status(run_id: str):
    """Get the status of a pipeline run."""
    try:
        from src.pipeline.training_pipeline import get_pipeline_status as get_status
        result = get_status(run_id)
        if not result:
            raise HTTPException(status_code=404, detail=f"Pipeline run '{run_id}' not found")
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@api_router.get(
    "/pipelines",
    tags=["Pipelines"],
    summary="List recent pipeline runs",
)
async def list_pipeline_runs(
    limit: int = Query(20, ge=1, le=100),
    status: Optional[PipelineStatus] = Query(None),
):
    """List recent pipeline runs."""
    try:
        from src.pipeline.training_pipeline import list_pipeline_runs as list_runs
        runs = list_runs(limit=limit, status=status.value if status else None)
        return runs
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ──────────────────────────────────────────────
# Monitoring Routes
# ──────────────────────────────────────────────

@api_router.get(
    "/monitoring/drift/{model_name}",
    response_model=DriftReport,
    tags=["Monitoring"],
    summary="Get drift detection report for a model",
)
async def get_drift_report(
    model_name: str,
    model_version: Optional[str] = Query(None, description="Specific version (default: production)"),
):
    """Get a comprehensive drift detection report for a model."""
    try:
        from src.monitoring.drift_detector import DriftDetector
        detector = DriftDetector()
        report = detector.generate_drift_report(model_name, model_version)
        return report
    except Exception as e:
        logger.error(f"Drift detection failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@api_router.post(
    "/monitoring/drift/{model_name}/check",
    tags=["Monitoring"],
    summary="Run drift detection check for a model",
)
async def run_drift_check(
    model_name: str,
    model_version: Optional[str] = Query(None),
):
    """Trigger a drift detection check for a model."""
    try:
        from src.monitoring.drift_detector import DriftDetector
        detector = DriftDetector()
        report = detector.run_drift_check(model_name, model_version)

        # Auto-retrain if drift detected and enabled
        if report.overall_drift:
            from src.core.config import settings
            if settings.auto_retrain_enabled:
                logger.warning(
                    f"Drift detected for {model_name} - triggering auto-retrain"
                )
                from src.pipeline.training_pipeline import run_training_pipeline
                run_training_pipeline(
                    pipeline_name="auto_retrain_pipeline",
                    model_name=model_name,
                    parameters={"trigger": "drift_detection"},
                )

        return report
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@api_router.get(
    "/monitoring/performance/{model_name}",
    response_model=ModelPerformanceMetrics,
    tags=["Monitoring"],
    summary="Get model performance metrics",
)
async def get_model_performance(
    model_name: str,
    model_version: Optional[str] = Query(None),
    window_minutes: int = Query(60, ge=1, le=10080),
):
    """Get real-time performance metrics for a model."""
    try:
        from src.monitoring.model_monitor import ModelMonitor
        monitor = ModelMonitor()
        metrics = monitor.get_performance_metrics(
            model_name=model_name,
            model_version=model_version,
            window_minutes=window_minutes,
        )
        return metrics
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@api_router.get(
    "/monitoring/alerts",
    response_model=List[AlertResponse],
    tags=["Monitoring"],
    summary="Get recent alerts",
)
async def get_recent_alerts(
    severity: Optional[DriftSeverity] = Query(None),
    limit: int = Query(50, ge=1, le=500),
):
    """Get recent alerts from the alert manager."""
    try:
        from src.monitoring.alerting import AlertManager
        manager = AlertManager()
        alerts = manager.get_recent_alerts(severity=severity, limit=limit)
        return alerts
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@api_router.post(
    "/monitoring/alerts/rules",
    response_model=AlertRule,
    tags=["Monitoring"],
    summary="Create a new alert rule",
)
async def create_alert_rule(rule: AlertRule):
    """Create a new alert rule."""
    try:
        from src.monitoring.alerting import AlertManager
        manager = AlertManager()
        created_rule = manager.add_rule(rule)
        return created_rule
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ──────────────────────────────────────────────
# Experiment Routes
# ──────────────────────────────────────────────

@api_router.post(
    "/experiments",
    response_model=ExperimentInfo,
    tags=["Experiments"],
    summary="Create a new experiment",
)
async def create_experiment(request: ExperimentCreateRequest):
    """Create a new MLflow experiment."""
    try:
        import mlflow
        from src.core.config import settings
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

        experiment_id = mlflow.create_experiment(
            name=request.name,
            artifact_location=request.artifact_location,
            tags=request.tags,
        )

        experiment = mlflow.get_experiment(experiment_id)
        return ExperimentInfo(
            experiment_id=experiment.experiment_id,
            name=experiment.name,
            description=experiment.tags.get("description") if experiment.tags else None,
            artifact_location=experiment.artifact_location,
            tags=experiment.tags,
            creation_time=datetime.fromtimestamp(experiment.creation_time / 1000) if experiment.creation_time else None,
            lifecycle_stage=experiment.lifecycle_stage,
        )
    except Exception as e:
        if "already exists" in str(e):
            raise HTTPException(status_code=409, detail=f"Experiment '{request.name}' already exists")
        raise HTTPException(status_code=500, detail=str(e))


@api_router.get(
    "/experiments",
    response_model=List[ExperimentInfo],
    tags=["Experiments"],
    summary="List all experiments",
)
async def list_experiments():
    """List all MLflow experiments."""
    try:
        import mlflow
        from src.core.config import settings
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

        experiments = mlflow.search_experiments()
        result = []
        for exp in experiments:
            result.append(ExperimentInfo(
                experiment_id=exp.experiment_id,
                name=exp.name,
                description=exp.tags.get("description") if exp.tags else None,
                artifact_location=exp.artifact_location,
                tags=exp.tags,
                creation_time=datetime.fromtimestamp(exp.creation_time / 1000) if exp.creation_time else None,
                lifecycle_stage=exp.lifecycle_stage,
            ))
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ──────────────────────────────────────────────
# Deployment Routes
# ──────────────────────────────────────────────

@api_router.post(
    "/deployments/{model_name}",
    tags=["Deployments"],
    summary="Deploy a model with specified strategy",
)
async def deploy_model(
    model_name: str,
    version: str = Query(..., description="Model version to deploy"),
    strategy: DeploymentStrategy = Query(DeploymentStrategy.CANARY),
    canary_percent: int = Query(10, ge=1, le=50, description="Canary traffic percentage"),
):
    """Deploy a model using the specified deployment strategy."""
    try:
        logger.info(
            f"Deploying model {model_name} v{version} using {strategy} strategy"
        )

        deployment_info = {
            "model_name": model_name,
            "version": version,
            "strategy": strategy,
            "status": "deploying",
            "deployed_at": datetime.utcnow().isoformat(),
            "canary_percent": canary_percent if strategy == DeploymentStrategy.CANARY else None,
        }

        return SuccessResponse(
            message=f"Model '{model_name}' v{version} deployment initiated with {strategy} strategy",
            data=deployment_info,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
