# London Fire Brigade ML Pipeline - Docker Deployment Guide

## 🐳 Dockerization Status & Architecture

### ✅ Successfully Dockerized Components

#### 1. **MLflow Tracking Server** (`Dockerfile.mlflow`)
**Purpose**: Model registry, experiment tracking, and artifact storage
**Port**: 5000
**Status**: ✅ Fully containerized and operational (200)

**What's Dockerized:**
- MLflow server with SQLite backend
- Model registry and versioning system
- Artifact storage for model files
- Web UI for experiment tracking
- Model serving capabilities

**Why Dockerized:**
- Centralized model management across team
- Version control for ML models
- Consistent artifact storage
- Easy deployment to production environments
- API access for model retrieval

---

#### 2. **FastAPI Prediction Service** (`Dockerfile.fastapi`)
**Purpose**: REST API for real-time predictions using production models
**Port**: 8000
**Status**: ✅ Fully containerized and operational (200)

**What's Dockerized:**
- FastAPI application server
- Model loading from MLflow registry
- Prediction endpoints (single & bulk)
- Health monitoring endpoints
- Database integration for logging

**Why Dockerized:**
- Consistent runtime environment
- Easy scaling and load balancing
- Production-ready API service
- Container orchestration support
- Simplified deployment pipeline

**Key Endpoints:**
- `GET /health` - Health check (200)
- `POST /predict/single` - Single prediction
- `POST /predict/bulk` - Batch predictions
- `GET /docs` - API documentation

---

#### 3. **Apache Airflow Orchestration** (`Dockerfile.airflow`)
**Purpose**: Workflow orchestration and pipeline automation
**Port**: 8081
**Status**: ✅ Containerized with webserver + scheduler (302 redirect working)

**What's Dockerized:**
- Airflow webserver (UI)
- Airflow scheduler (task execution)
- Airflow database initialization
- DAG files and workflow definitions
- Project dependencies integration

**Why Dockerized:**
- Isolated workflow execution environment
- Consistent scheduling across deployments
- Easy scaling of workflow processing
- Integration with container orchestration
- Production-grade workflow management

**Components:**
- **Webserver**: Web UI access at http://localhost:8081
- **Scheduler**: Background task scheduling and execution
- **Database**: PostgreSQL backend for metadata
- **Init Container**: One-time database setup and admin user creation

---

#### 4. **PostgreSQL Database** (Official postgres:13 image)
**Purpose**: Backend storage for Airflow metadata and application data
**Port**: 5432
**Status**: ✅ Fully operational

**What's Dockerized:**
- PostgreSQL 13 database server
- Persistent data volumes
- Airflow metadata storage
- Connection pooling and management

**Why Dockerized:**
- Consistent database environment
- Easy backup and restore
- Scalable database solutions
- Container-native persistence

---

### 🚫 Components NOT Dockerized

#### 1. **Jupyter Notebooks** (`/notebooks/`)
**What's NOT Dockerized:**
- `Data_engineering.ipynb` - Exploratory data analysis and feature engineering
- `Data_merge.ipynb` - Data merging and preprocessing experiments
- `lightGBM-modeling.ipynb` - Model experimentation and analysis

**Why NOT Dockerized:**
- **Interactive Development**: Notebooks are for exploration, not production
- **Local Development Focus**: Researchers need direct file system access
- **Resource Intensive**: Interactive notebooks consume significant memory
- **Dependency Conflicts**: Notebook environments often have conflicting requirements
- **Not Production Components**: These are development/research tools

**Alternative Approach:**
- Notebooks remain in development environment
- Production logic extracted to `src/` modules
- Key insights and code migrated to containerized services

---

#### 2. **Raw Data Processing Scripts** (Native execution)
**What's NOT Dockerized:**
- `src/data/make_dataset.py` - Large-scale data processing (298K+ records)
- `src/data/prep_data.py` - Training data preparation and splits
- `src/data/data_updater.py` - Data synchronization and updates

**Why NOT Dockerized:**
- **File System Dependencies**: Direct access to large data files in `/data/`
- **Memory Requirements**: Processing 298K+ records requires significant RAM
- **Storage Volume**: Raw datasets (multiple GB) are expensive to containerize
- **Development Flexibility**: Data scientists need direct file manipulation
- **Performance**: Native execution often faster for I/O heavy operations

**Execution Model:**
- Run natively in virtual environment (`venv_fire`)
- Produces processed data consumed by containerized services
- Integrated into Airflow workflows for orchestration

---

#### 3. **Model Training Pipeline** (Hybrid approach)
**What's NOT Dockerized:**
- `src/models/run_training.py` - XGBoost and ensemble training
- `src/models/train_model_xgb.py` - XGBoost model training
- `src/models/train_model_ensemble.py` - Ensemble model creation

**Why NOT Dockerized:**
- **GPU/CPU Intensive**: Training requires direct hardware access
- **Large Model Artifacts**: Model files can be several GB in size
- **Development Iteration**: Frequent model experimentation needs flexibility
- **Resource Management**: Native execution provides better resource control
- **MLflow Integration**: Models are registered in containerized MLflow after training

**Execution Model:**
- Training runs natively with full hardware access
- Trained models automatically registered to containerized MLflow
- Production serving handled by containerized FastAPI

---

#### 4. **Development and Testing Tools**
**What's NOT Dockerized:**
- Virtual environment (`venv_fire/`)
- Development requirements and dependencies
- Local testing scripts
- Git repository and version control

**Why NOT Dockerized:**
- **Development Workflow**: Developers need native tools and editors
- **Performance**: IDE integration works better with native environments
- **Flexibility**: Direct file system access for debugging and testing
- **Resource Efficiency**: No overhead for development tools

---

### 🏗️ Container Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Docker Environment                        │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐ │
│  │   MLflow    │  │   FastAPI   │  │      Airflow        │ │
│  │   :5000     │  │    :8000    │  │  Webserver :8081    │ │
│  │             │  │             │  │  Scheduler          │ │
│  └─────────────┘  └─────────────┘  └─────────────────────┘ │
│         │                │                     │           │
│         └────────────────┼─────────────────────┘           │
│                          │                                 │
│                  ┌─────────────┐                          │
│                  │ PostgreSQL  │                          │
│                  │    :5432    │                          │
│                  └─────────────┘                          │
│                                                             │
└─────────────────────────────────────────────────────────────┘
                             │
                             │ Volume Mounts & Data Exchange
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                   Native Environment                        │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐ │
│  │ Data Proc   │  │ ML Training │  │    Development      │ │
│  │ make_data   │  │ run_train   │  │   Notebooks &       │ │
│  │ prep_data   │  │ XGB/Ensem   │  │   Testing Tools     │ │
│  └─────────────┘  └─────────────┘  └─────────────────────┘ │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │           File System (/data/, /models/)            │   │
│  │           Virtual Environment (venv_fire)           │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

---

### 📋 Deployment Commands

#### Start All Services
```bash
# Build and start all containerized services
docker-compose up -d

# Verify service status
docker-compose ps
```

#### Service Health Checks
```bash
# MLflow (should return 200)
curl http://localhost:5000/

# FastAPI (should return 200)
curl http://localhost:8000/health

# Airflow (should return 302 redirect)
curl http://localhost:8081/
```

#### View Logs
```bash
# MLflow logs
docker logs lfb_mlflow

# FastAPI logs
docker logs lfb_fastapi

# Airflow webserver logs
docker logs lfb_airflow_webserver

# Airflow scheduler logs
docker logs lfb_airflow_scheduler
```

#### Access Services
- **MLflow UI**: http://localhost:5000
- **FastAPI Documentation**: http://localhost:8000/docs
- **Airflow Web UI**: http://localhost:8081 (admin/admin)

---

### 🔧 Development Workflow

#### 1. **Data Processing** (Native)
```bash
# Activate virtual environment
source venv_fire/bin/activate

# Process raw data (298K+ records)
python src/data/make_dataset.py

# Prepare training/test splits
python src/data/prep_data.py
```

#### 2. **Model Training** (Native → Container)
```bash
# Train models natively
python src/models/run_training.py

# Models automatically registered to containerized MLflow
# Production models available via FastAPI container
```

#### 3. **Production Serving** (Containerized)
```bash
# Start all services
docker-compose up -d

# Models served via FastAPI
curl -X POST http://localhost:8000/predict/single \
  -H "Content-Type: application/json" \
  -d '{"feature_data": {...}}'
```

#### 4. **Workflow Orchestration** (Containerized)
```bash
# Airflow manages the complete pipeline
# Access web UI: http://localhost:8081
# DAG: lfb_unified_pipeline.py
```

---

### 📊 Performance & Resource Allocation

#### Containerized Services
- **MLflow**: ~200MB RAM, <1% CPU (idle)
- **FastAPI**: ~150MB RAM, <5% CPU (serving)
- **Airflow**: ~500MB RAM, <3% CPU (scheduler)
- **PostgreSQL**: ~100MB RAM, <2% CPU

#### Native Processing
- **Data Processing**: 2-4GB RAM (peak during 298K record processing)
- **Model Training**: 1-8GB RAM (depending on ensemble complexity)
- **Development**: 500MB-1GB RAM (notebooks, IDEs)

---

### 🚀 Production Readiness

#### ✅ **Ready for Production**
1. **API Service**: FastAPI fully containerized with health checks
2. **Model Registry**: MLflow with persistent storage and versioning
3. **Orchestration**: Airflow with database backend and scheduling
4. **Database**: PostgreSQL with proper persistence
5. **Container Orchestration**: Full docker-compose configuration

#### 🔄 **Hybrid Architecture Benefits**
1. **Performance**: CPU/GPU intensive tasks run natively
2. **Flexibility**: Development tools remain in native environment
3. **Resource Efficiency**: Only production components containerized
4. **Scalability**: Containerized services can be easily scaled
5. **Maintainability**: Clear separation between dev and prod environments

---

### 📅 **Verification Status**
**Date**: September 27, 2025
**All Services Tested**: ✅
- MLflow: HTTP 200 ✅
- FastAPI: HTTP 200 ✅
- Airflow: HTTP 302 ✅ (redirect working correctly)
- PostgreSQL: Running ✅
- Complete pipeline tested with 298,199 records processed ✅

**Ready for project submission and production deployment** 🎯
