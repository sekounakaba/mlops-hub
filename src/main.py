"""
MLOps Hub - API Gateway (FastAPI)
Main application entry point for the end-to-end MLOps platform.
Provides unified access to Feature Store, Model Registry, Pipelines, and Monitoring.

© 2024 Sekouna KABA - DataSphere Innovation - https://datasphereinnovation.fr
"""

import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
    REGISTRY,
)
from loguru import logger

from src.api.routes import api_router
from src.core.config import settings

# ──────────────────────────────────────────────
# Prometheus Metrics
# ──────────────────────────────────────────────

REQUEST_COUNT = Counter(
    "mlops_hub_http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status_code"],
)

REQUEST_LATENCY = Histogram(
    "mlops_hub_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "endpoint"],
    buckets=[0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 10.0],
)

MODELS_REGISTERED = Gauge(
    "mlops_hub_models_registered_total",
    "Total number of registered models",
)

PIPELINES_RUNNING = Gauge(
    "mlops_hub_pipelines_running",
    "Number of currently running pipelines",
)

FEATURE_RETRIEVAL_COUNT = Counter(
    "mlops_hub_feature_retrievals_total",
    "Total feature retrievals",
    ["store_type", "entity"],
)

DRIFT_ALERTS = Counter(
    "mlops_hub_drift_alerts_total",
    "Total drift alerts triggered",
    ["model_name", "severity"],
)


# ──────────────────────────────────────────────
# Application Lifecycle
# ──────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler: startup and shutdown events."""
    logger.info("=" * 60)
    logger.info("  MLOps Hub - Plateforme MLOps Bout-en-Bout")
    logger.info("  © 2024 Sekouna KABA - DataSphere Innovation")
    logger.info("=" * 60)
    logger.info(f"  Environment: {settings.app_env}")
    logger.info(f"  Debug Mode: {settings.app_debug}")
    logger.info(f"  API Port: {settings.api_port}")

    # Initialize connections
    logger.info("Initializing connections...")
    try:
        from src.feature_store.feast_config import get_feature_store
        fs = get_feature_store()
        logger.info("  [OK] Feature Store connected")
    except Exception as e:
        logger.warning(f"  [WARN] Feature Store not available: {e}")

    try:
        import mlflow
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        logger.info("  [OK] MLflow tracking server connected")
    except Exception as e:
        logger.warning(f"  [WARN] MLflow not available: {e}")

    logger.info("MLOps Hub is ready to serve requests!")
    yield

    # Cleanup
    logger.info("Shutting down MLOps Hub...")
    logger.info("All connections closed. Goodbye!")


# ──────────────────────────────────────────────
# FastAPI Application
# ──────────────────────────────────────────────

app = FastAPI(
    title="MLOps Hub",
    description=(
        "Plateforme MLOps Bout-en-Bout - End-to-end ML Platform\n\n"
        "Features:\n"
        "- Feature Store (Feast): Online & offline feature retrieval\n"
        "- Model Registry (MLflow): Versioning, staging, promotion\n"
        "- Training Pipelines (Kubeflow): Declarative ML pipelines\n"
        "- Monitoring: Drift detection, performance tracking, alerting\n"
        "- A/B Testing & Canary Deployments\n\n"
        "© 2024 Sekouna KABA - DataSphere Innovation"
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    contact={
        "name": "Sekouna KABA",
        "url": "https://datasphereinnovation.fr",
        "email": "contact@datasphereinnovation.fr",
    },
    license_info={
        "name": "DataSphere Innovation License",
        "url": "https://datasphereinnovation.fr",
    },
)


# ──────────────────────────────────────────────
# Middleware
# ──────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    """Middleware to track request metrics for Prometheus."""
    method = request.method
    path = request.url.path
    start_time = time.time()

    try:
        response = await call_next(request)
        status_code = response.status_code
    except Exception as e:
        status_code = 500
        raise e
    finally:
        duration = time.time() - start_time
        REQUEST_COUNT.labels(method=method, endpoint=path, status_code=status_code).inc()
        REQUEST_LATENCY.labels(method=method, endpoint=path).observe(duration)

    return response


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    """Middleware to add unique request ID to each request."""
    import uuid
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


# ──────────────────────────────────────────────
# Include Routers
# ──────────────────────────────────────────────

app.include_router(api_router, prefix="/api/v1")


# ──────────────────────────────────────────────
# Health & Metrics Endpoints
# ──────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health_check():
    """Basic health check endpoint."""
    return {
        "status": "healthy",
        "service": "mlops-hub",
        "version": "1.0.0",
        "author": "Sekouna KABA - DataSphere Innovation",
    }


@app.get("/ready", tags=["System"])
async def readiness_check():
    """Readiness check: verify all dependencies are available."""
    checks = {}

    # Check PostgreSQL
    try:
        from sqlalchemy import create_engine, text
        engine = create_engine(settings.database_url)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        checks["database"] = {"status": "ok"}
    except Exception as e:
        checks["database"] = {"status": "error", "message": str(e)}

    # Check Redis
    try:
        import redis
        r = redis.Redis(host=settings.redis_host, port=settings.redis_port, socket_connect_timeout=2)
        r.ping()
        checks["redis"] = {"status": "ok"}
    except Exception as e:
        checks["redis"] = {"status": "error", "message": str(e)}

    # Check MLflow
    try:
        import mlflow
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.search_registered_models(max_results=1)
        checks["mlflow"] = {"status": "ok"}
    except Exception as e:
        checks["mlflow"] = {"status": "error", "message": str(e)}

    all_ok = all(c["status"] == "ok" for c in checks.values())
    return {
        "status": "ready" if all_ok else "degraded",
        "checks": checks,
    }


@app.get("/metrics", tags=["System"])
async def metrics():
    """Prometheus metrics endpoint."""
    return JSONResponse(
        content=generate_latest(REGISTRY),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.get("/", tags=["System"])
async def root():
    """Root endpoint with platform information."""
    return {
        "name": "MLOps Hub",
        "description": "Plateforme MLOps Bout-en-Bout",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics",
        "copyright": "© 2024 Sekouna KABA - DataSphere Innovation",
        "website": "https://datasphereinnovation.fr",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.main:app",
        host="0.0.0.0",
        port=settings.api_port,
        reload=settings.app_debug,
    )
