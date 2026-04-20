"""
MLOps Hub - Pydantic Schemas
Data models for API request/response validation.

© 2024 Sekouna KABA - DataSphere Innovation - https://datasphereinnovation.fr
"""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field, field_validator
import numpy as np


# ──────────────────────────────────────────────
# Enums
# ──────────────────────────────────────────────

class ModelStage(str, Enum):
    NONE = "None"
    STAGING = "Staging"
    PRODUCTION = "Production"
    ARCHIVED = "Archived"


class PipelineStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


class DriftSeverity(str, Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class StoreType(str, Enum):
    ONLINE = "online"
    OFFLINE = "offline"


class AlertChannel(str, Enum):
    SLACK = "slack"
    EMAIL = "email"
    PAGERDUTY = "pagerduty"


class DeploymentStrategy(str, Enum):
    BLUE_GREEN = "blue_green"
    CANARY = "canary"
    A_B_TEST = "a_b_test"


# ──────────────────────────────────────────────
# Feature Store Schemas
# ──────────────────────────────────────────────

class FeatureRetrieveRequest(BaseModel):
    """Request to retrieve features from the online store."""
    entity_name: str = Field(..., description="Name of the entity (e.g., 'user', 'product')")
    entity_keys: List[Union[str, int]] = Field(..., description="Entity keys to retrieve features for")
    feature_names: Optional[List[str]] = Field(None, description="Specific features to retrieve (None = all)")
    store_type: StoreType = Field(StoreType.ONLINE, description="Online or offline store")

    @field_validator("entity_keys")
    @classmethod
    def validate_entity_keys(cls, v):
        if not v:
            raise ValueError("At least one entity key must be provided")
        return v


class FeatureBatchRetrieveRequest(BaseModel):
    """Request to retrieve features in batch from the offline store."""
    entity_name: str = Field(..., description="Name of the entity")
    entity_table: str = Field(..., description="Source table containing entity keys")
    feature_names: Optional[List[str]] = Field(None, description="Features to retrieve")
    timestamp_column: str = Field("event_timestamp", description="Timestamp column for point-in-time correctness")
    start_date: Optional[datetime] = Field(None, description="Start of time range")
    end_date: Optional[datetime] = Field(None, description="End of time range")


class FeatureResponse(BaseModel):
    """Response containing retrieved features."""
    entity_name: str
    entity_keys: List[Union[str, int]]
    features: List[Dict[str, Any]]
    retrieved_at: datetime = Field(default_factory=datetime.utcnow)
    count: int


class FeatureViewInfo(BaseModel):
    """Information about a feature view."""
    name: str
    entities: List[str]
    features: List[str]
    ttl: Optional[int] = None
    online: bool = True
    source: Optional[str] = None


# ──────────────────────────────────────────────
# Model Registry Schemas
# ──────────────────────────────────────────────

class ModelRegisterRequest(BaseModel):
    """Request to register a new model."""
    name: str = Field(..., description="Model name", min_length=1, max_length=128)
    version: Optional[str] = Field(None, description="Version string (auto-generated if None)")
    description: Optional[str] = Field(None, description="Model description")
    framework: str = Field("sklearn", description="ML framework used (sklearn, xgboost, lightgbm, pytorch)")
    artifact_uri: Optional[str] = Field(None, description="URI to model artifacts")
    metrics: Optional[Dict[str, float]] = Field(None, description="Evaluation metrics")
    tags: Optional[Dict[str, str]] = Field(None, description="Model tags")
    parameters: Optional[Dict[str, Any]] = Field(None, description="Hyperparameters")


class ModelPromoteRequest(BaseModel):
    """Request to promote a model to the next stage."""
    model_name: str
    version: str
    target_stage: ModelStage
    comment: Optional[str] = Field(None, description="Reason for promotion")


class ModelInfo(BaseModel):
    """Detailed model information."""
    name: str
    version: str
    stage: ModelStage
    description: Optional[str] = None
    framework: Optional[str] = None
    artifact_uri: Optional[str] = None
    metrics: Optional[Dict[str, float]] = None
    tags: Optional[Dict[str, str]] = None
    parameters: Optional[Dict[str, Any]] = None
    created_at: Optional[datetime] = None
    last_updated: Optional[datetime] = None


class ModelVersionInfo(BaseModel):
    """Information about a specific model version."""
    version: str
    stage: ModelStage
    description: Optional[str] = None
    metrics: Optional[Dict[str, float]] = None
    created_at: Optional[datetime] = None
    artifact_uri: Optional[str] = None
    status: Optional[str] = None
    run_id: Optional[str] = None


class ModelComparison(BaseModel):
    """Comparison between two model versions."""
    model_name: str
    version_a: str
    version_b: str
    metrics_comparison: Dict[str, Dict[str, Any]]
    recommendation: str


# ──────────────────────────────────────────────
# Pipeline Schemas
# ──────────────────────────────────────────────

class PipelineRunRequest(BaseModel):
    """Request to trigger a pipeline run."""
    pipeline_name: str = Field("training_pipeline", description="Name of the pipeline")
    experiment_name: Optional[str] = Field(None, description="MLflow experiment name")
    parameters: Optional[Dict[str, Any]] = Field(None, description="Pipeline parameters")
    model_name: Optional[str] = Field(None, description="Model name for registration")
    data_source: Optional[str] = Field(None, description="Data source URI")
    feature_view: Optional[str] = Field(None, description="Feature view to use")
    enable_auto_retrain: bool = Field(False, description="Enable auto-retrain on drift")


class PipelineStatusResponse(BaseModel):
    """Response with pipeline status."""
    run_id: str
    pipeline_name: str
    status: PipelineStatus
    created_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error: Optional[str] = None
    metrics: Optional[Dict[str, float]] = None
    registered_model: Optional[str] = None


# ──────────────────────────────────────────────
# Monitoring Schemas
# ──────────────────────────────────────────────

class DriftMetrics(BaseModel):
    """Drift detection metrics for a feature."""
    feature_name: str
    psi_value: float = Field(0.0, ge=0.0)
    kl_divergence: float = Field(0.0, ge=0.0)
    ks_statistic: float = Field(0.0, ge=0.0)
    ks_pvalue: float = Field(1.0, le=1.0)
    chi2_statistic: Optional[float] = None
    chi2_pvalue: Optional[float] = None
    severity: DriftSeverity = DriftSeverity.NONE
    is_drifted: bool = False
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class DriftReport(BaseModel):
    """Comprehensive drift report for a model."""
    model_name: str
    model_version: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    overall_drift: bool = False
    overall_severity: DriftSeverity = DriftSeverity.NONE
    feature_drifts: List[DriftMetrics] = []
    drifted_features: List[str] = []
    summary: Dict[str, Any] = {}
    recommendation: str = "No action required"


class ModelPerformanceMetrics(BaseModel):
    """Real-time model performance metrics."""
    model_name: str
    model_version: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    prediction_latency_ms: Dict[str, float] = Field(
        default_factory=lambda: {"p50": 0.0, "p95": 0.0, "p99": 0.0, "avg": 0.0}
    )
    throughput_rps: float = 0.0
    total_predictions: int = 0
    error_rate: float = 0.0
    accuracy: Optional[float] = None
    custom_metrics: Optional[Dict[str, float]] = None


# ──────────────────────────────────────────────
# Alerting Schemas
# ──────────────────────────────────────────────

class AlertRule(BaseModel):
    """Definition of an alert rule."""
    name: str
    description: str
    metric_name: str
    condition: str  # e.g., ">", "<", ">=", "<=", "=="
    threshold: float
    severity: DriftSeverity = DriftSeverity.MEDIUM
    channels: List[AlertChannel] = [AlertChannel.SLACK]
    enabled: bool = True
    cooldown_minutes: int = 30


class AlertResponse(BaseModel):
    """Response when an alert is triggered."""
    alert_id: str
    rule_name: str
    severity: DriftSeverity
    message: str
    channels: List[AlertChannel]
    sent_at: datetime = Field(default_factory=datetime.utcnow)
    acknowledged: bool = False


# ──────────────────────────────────────────────
# Experiment Schemas
# ──────────────────────────────────────────────

class ExperimentCreateRequest(BaseModel):
    """Request to create a new ML experiment."""
    name: str = Field(..., description="Experiment name", min_length=1)
    description: Optional[str] = Field(None, description="Experiment description")
    tags: Optional[Dict[str, str]] = Field(None, description="Experiment tags")
    artifact_location: Optional[str] = Field(None, description="Artifact storage location")


class ExperimentInfo(BaseModel):
    """Information about an experiment."""
    experiment_id: str
    name: str
    description: Optional[str] = None
    artifact_location: Optional[str] = None
    tags: Optional[Dict[str, str]] = None
    creation_time: Optional[datetime] = None
    lifecycle_stage: Optional[str] = None


# ──────────────────────────────────────────────
# Common Schemas
# ──────────────────────────────────────────────

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    service: str
    version: str
    components: Optional[Dict[str, Dict[str, str]]] = None


class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str
    detail: Optional[str] = None
    status_code: int = 400


class SuccessResponse(BaseModel):
    """Standard success response."""
    message: str
    data: Optional[Dict[str, Any]] = None
