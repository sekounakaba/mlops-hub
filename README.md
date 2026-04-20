# MLOps Hub - Plateforme MLOps Bout-en-Bout

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-blue.svg" alt="Python" />
  <img src="https://img.shields.io/badge/Kubernetes-1.28+-326CE5.svg" alt="Kubernetes" />
  <img src="https://img.shields.io/badge/MLflow-2.9+-0A4FFF.svg" alt="MLflow" />
  <img src="https://img.shields.io/badge/Kubeflow-2.0+-00A1E4.svg" alt="Kubeflow" />
  <img src="https://img.shields.io/badge/Feast-0.35+-FF6B35.svg" alt="Feast" />
  <img src="https://img.shields.io/badge/Prometheus-E6522C.svg" alt="Prometheus" />
  <img src="https://img.shields.io/badge/License-DataSphere%20Innovation-green.svg" alt="License" />
</p>

---

## Table des matieres

- [Architecture](#architecture)
- [Fonctionnalites](#fonctionnalites)
- [Demarrage rapide](#demarrage-rapide)
- [Structure du projet](#structure-du-projet)
- [Configuration](#configuration)
- [API Reference](#api-reference)
- [Monitoring](#monitoring)
- [Deploiement Kubernetes](#deploiement-kubernetes)
- [Auteur](#auteur)

---

## Architecture

```
+-------------------+     +-------------------+     +-------------------+
|   Data Sources    | --> |   Feature Store   | --> |  Training Pipeline|
|                   |     |   (Feast)         |     |  (Kubeflow)       |
| - PostgreSQL      |     |                   |     |                   |
| - S3 / MinIO      |     | - Online Store    |     | - Data Validation |
| - Kafka           |     | - Offline Store   |     | - Model Training  |
| - Snowflake       |     | - Feature Views   |     | - Evaluation      |
| - BigQuery        |     | - Entities        |     | - Registration    |
+-------------------+     +-------------------+     +-------------------+
                                                              |
                                                              v
+-------------------+     +-------------------+     +-------------------+
|    Feedback       | <-- |    Monitoring     | <-- |  Model Registry   |
|    Loop           |     |                   |     |  (MLflow)         |
|                   |     | - Drift Detection |     |                   |
| - User feedback   |     | - Performance     |     | - Versioning      |
| - Labels          |     | - Alerting        |     | - Staging         |
| - Annotations     |     | - Dashboards      |     | - Promotion       |
+-------------------+     +-------------------+     +-------------------+
                                                              |
                                                              v
+-------------------+     +-------------------+     +-------------------+
|  Canary Deploy    | <-- |    Serving        | <-- |   A/B Testing     |
|                   |     |                   |     |                   |
| - Traffic Split   |     | - REST API        |     | - Traffic Routing |
| - Gradual Rollout |     | - gRPC            |     | - Metrics Compare |
| - Rollback        |     | - Batch Scoring   |     | - Statistical Sig |
+-------------------+     +-------------------+     +-------------------+
```

## Fonctionnalites

### Feature Store (Feast)
- **Online Store** (Redis) pour les predictions en temps reel
- **Offline Store** (S3/MinIO + Parquet) pour l'entrainement
- **Feature Views** avec transformations (agregations temporelles, encodages)
- **Point-in-time correct** retrieval pour eviter le data leakage
- **Entities**: user, product, transaction
- **Batch et Online retrieval** unifies

### Model Registry (MLflow)
- **Versioning** automatique des modeles
- **Staging** lifecycle: `None` → `Staging` → `Production` → `Archived`
- **Metadata** enrichis: metrics, datasets, hyperparameters
- **Comparaison** entre versions
- **Promotion** et rollback controlles

### Training Pipeline (Kubeflow)
- **Pipeline declaratif** avec composants reutilisables
- **Data Validation** (Great Expectations)
- **Training** avec sklearn, XGBoost, LightGBM
- **Evaluation** automatique (accuracy, F1, AUC, RMSE, etc.)
- **Registration** automatique en Model Registry
- **Auto-retrain** declenche par drift detection

### Monitoring & Observabilite
- **Drift Detection**: PSI, KL Divergence, KS Test, Chi-squared
- **Prediction Latency** tracking percentiles (p50, p95, p99)
- **Throughput** monitoring (requests/sec)
- **Accuracy Tracking** avec alertes automatiques
- **Data Distribution** monitoring en temps reel
- **Dashboards Grafana** pre-configures

### Deploy & Serving
- **A/B Testing** avec split de traffic
- **Canary Deployment** avec rollout progressif
- **Blue/Green Deployment**
- **Multi-cloud**: AWS, GCP, Azure, On-Premise
- **Kubernetes** natif avec Helm charts
- **Auto-scaling** base sur la charge

### Securite & Gouvernance
- **RBAC** (Role-Based Access Control)
- **Audit Trail** pour toutes les actions
- **Data Lineage** et provenance
- **Encryption** at-rest et in-transit
- **Secrets Management** (Vault integration)

---

## Demarrage rapide

### Prerequis

- Python 3.11+
- Docker & Docker Compose
- kubectl (pour le deploiement Kubernetes)
- Helm 3.0+

### Installation

```bash
# Cloner le repository
git clone https://github.com/datasphereinnovation/mlops-hub.git
cd mlops-hub

# Installer les dependances
pip install -r requirements.txt

# Copier la configuration
cp .env.example .env

# Lancer l'infrastructure
docker-compose up -d

# Appliquer les features Feast
feast apply

# Materialiser les features
feast materialize-incremental $(date -u +%Y-%m-%dT%H:%M:%S)

# Lancer l'API Gateway
uvicorn src.main:app --host 0.0.0.0 --port 8000
```

### Acces aux services

| Service         | URL                          |
|----------------|------------------------------|
| API Gateway     | http://localhost:8000         |
| MLflow UI       | http://localhost:5000         |
| Feast UI        | http://localhost:8080         |
| Grafana         | http://localhost:3000         |
| Prometheus      | http://localhost:9090         |
| MinIO Console   | http://localhost:9001         |

---

## Structure du projet

```
mlops-hub/
|-- README.md
|-- docker-compose.yml
|-- requirements.txt
|-- .env.example
|-- .gitignore
|-- LICENSE
|-- src/
|   |-- main.py                        # FastAPI gateway
|   |-- api/
|   |   |-- routes.py                  # REST API endpoints
|   |   |-- schemas.py                 # Pydantic models
|   |-- core/
|   |   |-- config.py                  # Configuration
|   |-- feature_store/
|   |   |-- feast_config.py            # Feast feature store config
|   |   |-- features.py                # Feature definitions
|   |   |-- feature_service.py         # Feature retrieval service
|   |-- model_registry/
|   |   |-- service.py                 # Model registry service
|   |-- pipeline/
|   |   |-- training_pipeline.py       # Kubeflow pipeline
|   |   |-- components.py              # Pipeline components
|   |-- monitoring/
|   |   |-- drift_detector.py          # Drift detection algorithms
|   |   |-- model_monitor.py           # Model performance monitor
|   |   |-- alerting.py                # Alert manager
|-- dashboards/
|   |-- model_performance.json         # Grafana dashboard
|-- helm/
    |-- chart/
        |-- Chart.yaml                 # Helm chart definition
        |-- values.yaml                # Helm chart values
```

---

## Configuration

La configuration se fait via le fichier `.env` (voir `.env.example` pour le template):

```bash
# Feature Store
FEAST_ONLINE_STORE_HOST=redis
FEAST_ONLINE_STORE_PORT=6379
FEAST_OFFLINE_STORE_URI=s3://mlops-hub/feast/

# Model Registry
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_S3_ENDPOINT_URL=http://minio:9000

# Database
DATABASE_URL=postgresql://mlops:mlops@postgres:5432/mlops_hub

# Monitoring
PROMETHEUS_HOST=prometheus
PROMETHEUS_PORT=9090
GRAFANA_URL=http://grafana:3000
DRIFT_DETECTION_CRON=*/30 * * * *

# Alerting
SLACK_WEBHOOK_URL=https://hooks.slack.com/services/xxx
PAGERDUTY_ROUTING_KEY=xxx
```

---

## API Reference

L'API Gateway expose les endpoints suivants:

| Methode | Endpoint                          | Description                    |
|---------|-----------------------------------|--------------------------------|
| GET     | /api/v1/health                    | Health check                   |
| POST    | /api/v1/features/retrieve         | Retrieve features (online)     |
| POST    | /api/v1/features/batch-retrieve   | Batch feature retrieval        |
| GET     | /api/v1/models                    | List registered models         |
| POST    | /api/v1/models/register           | Register a new model           |
| POST    | /api/v1/models/{id}/promote       | Promote model to next stage    |
| POST    | /api/v1/pipelines/run             | Trigger a training pipeline    |
| GET     | /api/v1/pipelines/{id}/status     | Get pipeline status            |
| GET     | /api/v1/monitoring/drift/{model}  | Get drift metrics              |
| GET     | /api/v1/monitoring/performance    | Get model performance metrics  |
| POST    | /api/v1/experiments/create        | Create a new experiment        |

Documentation interactive Swagger: `http://localhost:8000/docs`

---

## Monitoring

### Detection de Drift

Le systeme utilise quatre methodes statistiques pour detecter le drift:

1. **PSI (Population Stability Index)**: Pour les variables categorielles et continues
2. **KL Divergence**: Pour la divergence entre distributions
3. **KS Test (Kolmogorov-Smirnov)**: Pour les distributions continues
4. **Chi-squared Test**: Pour les variables categorielles

Les seuils sont configurables:
- `PSI < 0.1`: Pas de drift significatif
- `0.1 <= PSI < 0.25`: Drift modere (alerte)
- `PSI >= 0.25`: Drift severe (auto-retrain)

### Dashboards Grafana

Le dashboard `model_performance.json` fournit:
- Prediction latency (p50, p95, p99)
- Requests throughput (req/s)
- Drift metrics par feature
- Model accuracy trends
- Feature importance evolution

---

## Deploiement Kubernetes

```bash
# Installer le chart Helm
helm install mlops-hub helm/chart/ \
  --namespace mlops \
  --create-namespace \
  -f helm/chart/values.yaml

# Mettre a jour
helm upgrade mlops-hub helm/chart/ \
  --namespace mlops \
  -f helm/chart/values.yaml

# Supprimer
helm uninstall mlops-hub --namespace mlops
```

---

## Auteur

**Sekouna KABA**

DataSphere Innovation

Site web: [https://datasphereinnovation.fr](https://datasphereinnovation.fr)

---

&copy; 2024 Sekouna KABA - DataSphere Innovation - https://datasphereinnovation.fr

Tous droits reserves. Ce logiciel est la propriete intellectuelle de DataSphere Innovation.
L'utilisation, la modification et la distribution de ce logiciel sont soumises aux conditions
de la license incluse dans le fichier LICENSE.
