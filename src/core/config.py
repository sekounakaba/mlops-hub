"""
MLOps Hub - Core Configuration
Manages application settings and environment variables.

© 2024 Sekouna KABA - DataSphere Innovation - https://datasphereinnovation.fr
"""

import json
from typing import List
from pydantic_settings import BaseSettings
from pydantic import field_validator


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Application
    app_name: str = "mlops-hub"
    app_env: str = "development"
    app_debug: bool = True
    api_port: int = 8000
    log_level: str = "INFO"

    # Database
    database_url: str = "postgresql://mlops:mlops_secret@localhost:5432/mlops_hub"
    postgres_user: str = "mlops"
    postgres_password: str = "mlops_secret"
    postgres_db: str = "mlops_hub"

    # Redis
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_password: str = ""
    redis_url: str = "redis://localhost:6379/0"

    # MLflow
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_artifact_root: str = "s3://mlflow-artifacts/"

    # MinIO / S3
    aws_access_key_id: str = "minioadmin"
    aws_secret_access_key: str = "minioadmin123"
    mlflow_s3_endpoint_url: str = "http://localhost:9000"

    # Feast
    feast_online_store_host: str = "localhost"
    feast_online_store_port: int = 6379
    feast_offline_store_uri: str = "."

    # Prometheus & Grafana
    prometheus_host: str = "localhost"
    prometheus_port: int = 9090
    grafana_url: str = "http://localhost:3000"

    # Drift Detection
    drift_psi_threshold: float = 0.1
    drift_psi_warning: float = 0.25
    drift_kl_threshold: float = 0.1
    drift_ks_threshold: float = 0.05
    drift_chi2_threshold: float = 0.05
    auto_retrain_enabled: bool = True

    # Alerting
    slack_webhook_url: str = ""
    slack_channel: str = "#mlops-alerts"
    pagerduty_routing_key: str = ""
    alert_email_to: str = ""
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""

    # Security
    jwt_secret_key: str = "change-me-in-production"
    jwt_algorithm: str = "HS256"
    jwt_expiration_minutes: int = 60
    cors_origins: str = '["http://localhost:3000","http://localhost:8000"]'

    # Kubernetes
    k8s_namespace: str = "mlops"

    @field_validator("cors_origins")
    @classmethod
    def parse_cors_origins(cls, v: str) -> List[str]:
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return [origin.strip() for origin in v.split(",")]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


settings = Settings()
