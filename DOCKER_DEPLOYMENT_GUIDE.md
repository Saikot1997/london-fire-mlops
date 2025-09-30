# London Fire Brigade ML Pipeline - Docker Deployment Guide

## Quick Start (From Scratch)

### Prerequisites
- Docker and Docker Compose installed
- Git (for cloning repository)
- 2GB+ available disk space

### Complete Deployment (4 steps)

1. **Clone Repository**
```bash
git clone <repository-url>
cd jul25_bmlops_london_fire
```

2. **Build and Start Services**
```bash
docker compose up --build -d
```

3. **Verify Deployment**
```bash
# Check all services are running
docker compose ps

# Test service health
curl http://localhost:8000/health  # FastAPI
curl http://localhost:8081         # Airflow
curl http://localhost:5001         # MLflow
```

4. **Access Web Interfaces**
- FastAPI Documentation: http://localhost:8000/docs
- Airflow Web UI: http://localhost:8081 (admin/admin)
- MLflow Tracking UI: http://localhost:5001

### Stop Services
```bash
docker compose down
```

### Troubleshooting
```bash
# View logs if services fail
docker compose logs fastapi
docker compose logs airflow-webserver
docker compose logs mlflow

# Clean restart
docker compose down
docker system prune -f
docker compose up --build -d
```

## Dockerization Status & Architecture

### Dockerized Services

| Service | Port | Purpose |
|---------|------|----------|
| **MLflow** | 5001 | Model registry and experiment tracking |
| **FastAPI** | 8000 | REST API for predictions |
| **Airflow** | 8081 | Workflow orchestration and scheduling |
| **PostgreSQL** | 5432 | Database backend for Airflow metadata |

---

### Non-Dockerized Components

**Development Tools** (run natively):
- Jupyter notebooks (`/notebooks/`) - Interactive development and exploration
- Data processing scripts (`src/data/`) - Large dataset processing (298K+ records) 
- Virtual environment (`venv_fire/`) - Development dependencies

**Note**: Model training can run both natively (for development) and dockerized (via Airflow orchestration)

**Why development tools not containerized**: Better performance for CPU/memory intensive tasks, direct file system access needed, development flexibility





---

### Development Workflow

1. **Data Processing**: Run natively with `python src/data/make_dataset.py`
2. **Model Training**: 
   - **Development**: Run natively with `python src/models/run_training.py`
   - **Production**: Automated via dockerized Airflow DAG `lfb_unified_pipeline`
3. **Production Serving**: Use containerized services via `docker compose up -d`
4. **Orchestration**: Airflow DAG manages the complete pipeline including training

---



---

### Architecture Summary

**Hybrid Approach**: Production services containerized, development tools native

**Benefits**:
- Production components (API, MLflow, Airflow) fully containerized
- CPU-intensive tasks (training, data processing) run natively for better performance
- Clear separation between development and production environments

---


