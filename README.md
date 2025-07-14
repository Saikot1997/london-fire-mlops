
![Popcorn Prophet Logo](docs/images/logo-popcorn-prophet-dark.png#gh-dark-mode-only)
![Popcorn Prophet Logo](docs/images/logo-popcorn-prophet-light.png#gh-light-mode-only)

# Popcorn Prophet: A MovieLens Recommendation System

<!-- Core Project Status -->
![CI](https://github.com/DataScientest-Studio/may25_bmlops_int_movie_reco/actions/workflows/ci.yaml/badge.svg)
![Release](https://github.com/DataScientest-Studio/may25_bmlops_int_movie_reco/actions/workflows/release.yaml/badge.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

<!-- Technology Stack -->
![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=flat&logo=fastapi)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-316192?style=flat&logo=postgresql&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=flat&logo=mlflow&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?style=flat&logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-F46800?style=flat&logo=grafana&logoColor=white)
![Alertmanager](https://img.shields.io/badge/Alertmanager-E6522C?style=flat&logo=prometheus&logoColor=white)
![pgAdmin](https://img.shields.io/badge/pgAdmin-316192?style=flat&logo=postgresql&logoColor=white)
![cAdvisor](https://img.shields.io/badge/cAdvisor-1F77B4?style=flat&logo=google&logoColor=white)
![Node Exporter](https://img.shields.io/badge/Node%20Exporter-E6522C?style=flat&logo=prometheus&logoColor=white)
![Postgres Exporter](https://img.shields.io/badge/Postgres%20Exporter-E6522C?style=flat&logo=prometheus&logoColor=white)

<!-- Deployment -->
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat&logo=docker&logoColor=white)
![Docker Compose](https://img.shields.io/badge/Docker%20Compose-2496ED?style=flat&logo=docker&logoColor=white)
![Docker Pulls (Frontend)](https://img.shields.io/docker/pulls/anatoliulmer/frontend?label=docker%20pulls%20(frontend))
![Docker Pulls (Backend)](https://img.shields.io/docker/pulls/anatoliulmer/backend?label=docker%20pulls%20(backend))

A complete movie recommendation system built with FastAPI, Streamlit, and PostgreSQL, featuring multiple recommendation algorithms (SVD, TF-IDF, Hybrid) with MLflow experiment tracking and Prometheus monitoring.

## :dart: Overview

This project implements a production-ready movie recommendation system with:
- **Multiple recommendation algorithms**: SVD (Collaborative Filtering), TF-IDF (Content-Based), and a Hybrid approach
- **User authentication**: JWT-based authentication system
- **Real-time recommendations**: RESTful API with FastAPI
- **Interactive web interface**: Streamlit-based user interface
- **Experiment tracking**: MLflow for model versioning and monitoring
- **Performance monitoring**: Prometheus + Grafana dashboards
- **Containerized deployment**: Docker Compose orchestration

## :clipboard: Table of Contents

- [:dart: Overview](#dart-overview)
- [:zap: Quick Start Summary](#zap-quick-start-summary)
- [:building_construction: Architecture](#building_construction-architecture)
- [:file_cabinet: Database Schema](#file_cabinet-database-schema)
- [:rocket: Features](#rocket-features)
- [:package: Installation](#package-installation)
- [:wrench: Configuration](#wrench-configuration)
- [:bar_chart: API Endpoints](#bar_chart-api-endpoints)
- [:microscope: Machine Learning Pipeline](#microscope-machine-learning-pipeline)
- [:chart_with_upwards_trend: Monitoring](#chart_with_upwards_trend-monitoring)
- [:test_tube: Testing](#test_tube-testing)
- [:repeat: Data Pipeline](#repeat-data-pipeline)
- [:memo: Project Structure](#memo-project-structure)
- [:handshake: Contributing](#handshake-contributing)
- [:page_facing_up: License](#page_facing_up-license)
- [:pray: Acknowledgments](#pray-acknowledgments)

## :zap: Quick Start Summary

```bash
# 1. Clone and setup
git clone https://github.com/DataScientest-Studio/may25_bmlops_int_movie_reco.git
cd may25_bmlops_int_movie_reco
cp .env.template .env

# 2. Edit .env file (add TMDB API key)
vim .env

# 3. Start with Docker (includes comprehensive monitoring stack)
docker-compose up -d

# 4. Access the app and monitoring dashboards
open http://localhost:8501  # Main application
open http://localhost:3000  # Grafana dashboards  
open http://localhost:8000/metrics  # Prometheus metrics
```

**New in dh-dev branch**: Enhanced monitoring with 30+ Prometheus metrics, 5 Grafana dashboards, comprehensive alerting, and modern FastAPI lifespan management.

## :building_construction: Architecture

![Architecture Graph](docs/images/pipelines_v1.5.svg)

## :file_cabinet: Database Schema

![Entity Relationship Diagram](docs/images/database-erd.svg)

The **PostgreSQL** database follows a normalized schema designed for efficient movie recommendation queries:

### Core Tables

#### **movies**
- **movieId** (SERIAL, PRIMARY KEY): Unique movie identifier
- **title** (TEXT, NOT NULL): Movie title
- **year** (INT): Release year

#### **users**
- **userId** (SERIAL, PRIMARY KEY): Auto-incrementing user identifier
- **username** (TEXT): User login name
- **password** (TEXT): Hashed password for authentication

#### **ratings**
- **userId** (INT, NOT NULL): User who rated the movie
- **movieId** (INT, NOT NULL): Movie being rated
- **rating** (REAL, NOT NULL): Rating value (0.5-5.0 scale)
- **timestamp** (BIGINT): Unix timestamp of rating
- **PRIMARY KEY**: Composite key (userId, movieId)

#### **genres**
- **genreId** (SERIAL, PRIMARY KEY): Auto-incrementing genre identifier
- **name** (TEXT, UNIQUE, NOT NULL): Genre name (e.g., "Action", "Comedy")

#### **movieGenres** (Junction Table)
- **movieId** (INT, NOT NULL): Reference to movie
- **genreId** (INT, NOT NULL): Reference to genre
- **PRIMARY KEY**: Composite key (movieId, genreId)

#### **tags**
- **userId** (INT): User who created the tag
- **movieId** (INT, NOT NULL): Movie being tagged
- **tag** (TEXT, NOT NULL): Tag content
- **timestamp** (BIGINT): Unix timestamp of tag creation

#### **links**
- **movieId** (INT, PRIMARY KEY): Reference to movie
- **imdbId** (TEXT): IMDb movie identifier
- **tmdbId** (INT): The Movie Database (TMDB) identifier

### Key Relationships

- **Users ↔ Ratings**: One-to-many (users can rate multiple movies)
- **Movies ↔ Ratings**: One-to-many (movies can be rated by multiple users)
- **Movies ↔ Genres**: Many-to-many (via movieGenres junction table)
- **Movies ↔ Links**: One-to-one (each movie has external identifiers)
- **Users ↔ Tags**: One-to-many (users can tag multiple movies)
- **Movies ↔ Tags**: One-to-many (movies can have multiple tags)

### Database Design Features

- **Normalized Structure**: Genres are stored in a separate table to avoid redundancy
- **Composite Primary Keys**: Ratings and movieGenres use composite keys for data integrity
- **Foreign Key Constraints**: Ensure referential integrity across tables
- **External Integration**: Links table enables integration with IMDb and TMDB APIs

## :rocket: Features

### Core Features
- **User Management**: Registration, login, and JWT authentication
- **Movie Rating**: Rate movies on a 1-5 scale
- **Personalized Recommendations**: Multiple algorithms for diverse recommendations
- **Movie Search**: Search movies by title
- **Rating History**: View all personal ratings

### Machine Learning Models
- **SVD (Singular Value Decomposition)**: Collaborative filtering using scikit-surprise
- **TF-IDF**: Content-based filtering using movie genres
- **Hybrid Model**: Combines SVD and TF-IDF for improved recommendations

### Monitoring & Observability
- **MLflow**: Experiment tracking, model versioning, and deployment
- **Prometheus**: Comprehensive metrics collection with custom ML model metrics
- **Grafana**: Visual dashboards for system health, performance, and ML model monitoring
- **Alertmanager**: Real-time alerting for system issues and model performance degradation
- **Custom ML Metrics**: Model quality tracking (Precision@10, MAP@10), training duration, performance drift detection
- **API Metrics**: Request latency, error rates, success rates, and user engagement tracking
- **Container Monitoring**: Docker container resource usage and health monitoring
- **Database Monitoring**: PostgreSQL performance metrics via Postgres Exporter (connection health, query performance, database statistics)

## :package: Installation

### Prerequisites
- Docker & Docker Compose
- Python 3.10+ (for local development)
- Git


### :rocket: Quick Start with Docker

1. **Clone the repository:**
```bash
git clone https://github.com/DataScientest-Studio/may25_bmlops_int_movie_reco.git
cd may25_bmlops_int_movie_reco
```

2. **Set up environment variables:**
```bash
# Copy the template to create your .env file
cp .env.template .env

# Edit .env with your actual values
vim .env
```

3. **Configure required values in `.env`:**
   - Replace `CHANGE_ME_YOUR_TMDB_API_KEY` with your actual TMDB API key
   - Replace `CHANGE_ME_SECURE_PASSWORD` with a secure database password
   - Replace `CHANGE_ME_MINIMUM_32_CHARACTERS_RANDOM_STRING` with a secure JWT secret

4. **Generate secure values (optional):**
```bash
# Generate a secure JWT secret key
python -c "import secrets; print('JWT_SECRET_KEY=' + secrets.token_urlsafe(32))"

# Generate a secure database password
python -c "import secrets; print('DB_PASSWORD=' + secrets.token_urlsafe(16))"
```

5. **Start the application:**

#### (a) Development Mode (All services accessible)
```bash
# Includes docker-compose.override.yml automatically
# Exposes all ports for debugging and development
docker-compose up -d
```

**Development services accessible at:**
- **Frontend**: http://localhost:8501
- **API Documentation**: http://localhost:8000/docs
- **Prometheus Metrics**: http://localhost:8000/metrics
- **MLflow**: http://localhost:8085
- **Grafana**: http://localhost:3000 (admin/admin)
- **Prometheus**: http://localhost:9090
- **Alertmanager**: http://localhost:9093
- **pgAdmin**: http://localhost:5050
- **cAdvisor**: http://localhost:8080
- **Node Exporter**: http://localhost:9110
- **Postgres Exporter**: http://localhost:9187 ([setup guide](https://github.com/prometheus-community/postgres_exporter#quick-start))
- **Database**: localhost:5432

> **Note**: Postgres Exporter requires database credentials to be configured. In development mode, it's automatically configured via Docker environment variables. For custom setups, see the [official documentation](https://github.com/prometheus-community/postgres_exporter) for connection string configuration.

#### (b) Production Mode (Only user-facing services exposed)
```bash
# Uses only docker-compose.yml (no override)
# Only exposes essential user-facing services
docker-compose -f docker-compose.yml up -d
```

**Production services accessible at:**
- **Frontend**: http://localhost:8501
- **API Documentation**: http://localhost:8000/docs
- **Prometheus Metrics**: http://localhost:8000/metrics
- **Grafana**: http://localhost:3000 (admin/admin)
- **pgAdmin**: http://localhost:5050

*Note: In production mode, internal services (MLflow, Prometheus, database, etc.) are not exposed to localhost for security reasons but are accessible within the Docker network.*

### Local Development Setup

1. **Install dependencies:**
```bash
# Using uv (recommended)
uv sync

# Or using pip
pip install -r requirements.txt
```

2. **Set up the database:**
```bash
docker-compose up -d db
python src/data/init_database.py
```

3. **Run services locally:**
```bash
# Backend
uvicorn src.api.backend_api:app --reload --port 8000

# Frontend
streamlit run src/app/app.py --server.port 8501

# MLflow
mlflow server --host 0.0.0.0 --port 8085
```

4. **Access services:**
   - Frontend: http://localhost:8501
   - API: http://localhost:8000/docs
   - MLflow: http://localhost:8085

## :wrench: Configuration

### Environment Variables

Create a `.env` file with the following variables:

```env
# Database
DB_HOST=localhost
DB_PORT=5432
DB_NAME=movielens
DB_USER=admin
DB_PASSWORD=your_secure_password

# JWT Authentication
JWT_SECRET_KEY=your_jwt_secret_key
JWT_ALGORITHM=HS256

# TMDB API (for movie posters)
TMDB_API_KEY=your_tmdb_api_key

# MLflow
MLFLOW_TRACKING_URI=http://localhost:8085

# pgAdmin
PGADMIN_DEFAULT_EMAIL=admin@example.com
PGADMIN_DEFAULT_PASSWORD=admin
PGADMIN_DEFAULT_PORT=5050
```

### Getting a TMDB API Key

The application uses The Movie Database (TMDB) API to fetch movie posters and additional metadata. To get your free API key:

1. **Create a TMDB Account:**
   - Go to [https://www.themoviedb.org/](https://www.themoviedb.org/)
   - Click "Sign Up" and create your account
   - Verify your email address

2. **Request API Access:**
   - Once logged in, go to your account settings
   - Click on "API" in the left sidebar
   - Click "Create" and select "Developer"
   - Fill out the application form:
     - **Application Type**: Personal
     - **Application Name**: Your project name (e.g., "Movie Recommendation System")
     - **Application Summary**: Brief description of your project
     - **Application URL**: You can use `http://localhost:8501` for development

3. **Get Your API Key:**
   - After approval (usually instant for personal use), you'll receive your API key
   - Copy the **API Key (v3 auth)** 
   - Add it to your `.env` file as `TMDB_API_KEY=your_actual_api_key`

4. **API Usage:**
   - The free tier includes 1,000 requests per day
   - Rate limit: 40 requests per 10 seconds
   - This is sufficient for most development and small production use cases

**Note:** The application will work without the TMDB API key, but movie posters won't be displayed in the frontend.

### Docker Networks

The application uses two Docker networks:
- **front-tier**: User-facing services (frontend, grafana)
- **back-tier**: Internal services (database, mlflow, monitoring)

## :bar_chart: API Endpoints

### Authentication
- `POST /auth/register` - Register new user
- `POST /auth/login` - User login

### Movies
- `GET /movies/list` - List movies
- `GET /movies/search` - Search movies by title
- `GET /movies/details` - Get movie details by IDs

### Ratings
- `POST /ratings/update` - Submit movie rating
- `GET /ratings/user` - Get user rating for specific movie
- `GET /ratings/user_all` - Get all user ratings

### Recommendations
- `GET /svd/recommend/{user_id}` - SVD recommendations
- `GET /tfidf/recommend/{user_id}` - TF-IDF recommendations
- `GET /hybrid/recommend/{user_id}` - Hybrid recommendations

### Model Training
- `POST /svd/train` - Train SVD model with performance tracking
- `POST /tfidf/train` - Train TF-IDF model with performance tracking
- `POST /hybrid/train` - Train hybrid model with performance tracking

### Model Quality & Monitoring
- `POST /models/evaluate/{model_type}` - Manually trigger model quality evaluation
- `GET /models/metrics` - Get current model quality metrics (Precision@10, MAP@10)
- `POST /models/evaluate_all` - Evaluate all trained models
- `GET /metrics` - Prometheus metrics endpoint for monitoring and alerting

## :microscope: Machine Learning Pipeline

### Model Training
The system includes automated hyperparameter tuning with MLflow tracking:

```bash
# Run SVD grid search
python src/models/experiment_svd_gridsearch.py

# Run TF-IDF grid search
python src/models/experiment_tfidf_gridsearch.py

# Daily pipeline (data update + model training)
python src/jobs/daily_pipeline.py
```

### Model Comparison
- **SVD**: Best for users with many ratings
- **TF-IDF**: Good for new users based on movie genres
- **Hybrid**: Combines both approaches for balanced recommendations

## :chart_with_upwards_trend: Monitoring

### Prometheus Metrics
The system exposes comprehensive metrics for monitoring:

#### ML Model Quality Metrics
- `model_precision_at_10` - Model Precision@10 metric for recommendation quality
- `model_map_at_10` - Model Mean Average Precision@10 metric
- `model_training_duration_seconds` - Time spent training recommendation models
- `model_training_total` - Total number of model training operations (success/failed)
- `model_evaluation_duration_seconds` - Time spent evaluating model performance

#### API Performance Metrics
- `movie_recommendation_requests_total` - Total recommendation requests by algorithm and status
- `movie_recommendation_duration_seconds` - Recommendation latency by algorithm
- `user_ratings_total` - Total user ratings submitted by rating value
- `http_request_duration_seconds` - HTTP request latency tracking
- `http_requests_total` - HTTP request counts by status code

#### System Metrics
- `up` - Service availability status
- `node_load1` - System load average
- `node_memory_*` - Memory usage statistics
- `node_cpu_*` - CPU usage metrics
- `container_*` - Docker container resource usage

### Grafana Dashboards
Pre-configured dashboards for comprehensive monitoring:
- **System Overview**: High-level system health and performance metrics
- **Backend Monitoring**: API performance, request rates, and response times
- **System Monitoring**: Detailed system resource utilization and Docker container metrics
- **PostgreSQL Monitoring**: Database performance and connection health
- **ML Model Monitoring**: Model quality metrics, training performance, and drift detection

### Alerting
Comprehensive alerting rules configured in Prometheus with Alertmanager:

#### Service Availability Alerts
- Service down detection for all components (API, database, MLflow, frontend)
- Container health monitoring and restart alerts

#### Performance Alerts  
- High CPU usage (>80% warning, >95% critical)
- High memory usage (>80% warning, >95% critical)
- High system load and disk space warnings
- API response time degradation (>2s warning, >5s critical)
- High error rates (>10% error rate)

#### ML Model Quality Alerts
- **Model Performance Degradation**: Precision@10 drops below 15% (warning) or 10% (critical)
- **Model Accuracy Drift**: Significant performance changes compared to historical baselines
- **Training Failures**: Immediate alerts on model training failures
- **Slow Training**: Alerts when model training takes longer than expected (>5 minutes)
- **Low MAP@10 Performance**: Alerts when Mean Average Precision drops below acceptable thresholds

All alerts are automatically routed to Alertmanager for notification management.

## :sparkles: Recent Enhancements (dh-dev branch)

### Advanced ML Model Monitoring
- **Model Quality Metrics**: Added comprehensive tracking of Precision@10 and MAP@10 for all recommendation models
- **Performance Drift Detection**: Automated detection of model performance degradation over time
- **Training Lock Management**: Thread-safe model training with concurrent request protection
- **Model Evaluation Pipeline**: Automated model quality assessment after each training cycle

### Enhanced Monitoring & Alerting
- **Comprehensive Prometheus Integration**: 30+ custom metrics covering ML models, API performance, and system health
- **Advanced Alerting Rules**: 20+ alert rules for proactive monitoring of model performance, system health, and service availability
- **ML-Specific Alerts**: Purpose-built alerts for model performance degradation, training failures, and accuracy drift
- **Grafana Dashboard Suite**: 5 pre-configured dashboards for different monitoring aspects

### API Improvements
- **FastAPI Lifespan Management**: Modernized from deprecated `@app.on_event` to lifespan context managers
- **Enhanced Error Handling**: Improved error tracking and metrics collection for all endpoints
- **Model Quality Endpoints**: New REST APIs for manual model evaluation and metrics retrieval
- **Prometheus Instrumentator**: Comprehensive API instrumentation with request tracking and performance metrics

### Infrastructure Enhancements
- **Docker Compose Override**: Development-friendly configuration with exposed ports for debugging
- **Container Monitoring**: Integrated cAdvisor and node-exporter for container and system monitoring
- **Alertmanager Integration**: Complete alerting pipeline with notification routing
- **Service Discovery**: Enhanced Prometheus configuration with automatic service discovery

### Testing & Validation
- **Metrics Testing Framework**: Automated testing of Prometheus metrics configuration
- **Load Testing Improvements**: Enhanced load testing scripts with better monitoring integration
- **Database Testing**: Improved test isolation with dedicated database setup/teardown procedures

## :test_tube: Testing

### Load Testing
Use the included load testing script with enhanced monitoring:

```bash
# Basic load test
python scripts/fire_requests.py --rate 10 --duration 60

# Advanced load test with different patterns
python scripts/fire_requests.py --rate 20 --duration 120 --endpoint-pattern "random"
```

### Unit Tests
```bash
# Run all tests
pytest tests/

# Run specific test categories
pytest tests/test_auth.py           # Authentication tests
pytest tests/test_model_api.py      # Model API tests
pytest tests/test_app.py           # Frontend tests
```

### Monitoring & Metrics Tests
```bash
# Test Prometheus metrics configuration
python tests/test_backend_metrics.py

# Validate all model quality metrics are properly configured
python -c "from tests.test_backend_metrics import test_model_metrics; test_model_metrics()"
```

### Database Tests
```bash
# Test database operations
pytest tests/test_make_dataset.py

# Test database initialization and cleanup
python src/data/init_database.py --test-mode
```

## :repeat: Data Pipeline

### Daily Pipeline
The system includes an automated daily pipeline that:
1. Updates the database with new MovieLens data
2. Runs hyperparameter tuning experiments
3. Registers best-performing models

### Data Sources
- **MovieLens Dataset**: User ratings and movie metadata
- **TMDB API**: Movie posters and additional metadata

## :memo: Project Structure

```
├── LICENSE                            # Project license
├── README.md                          # This file
├── .env                               # Environment variables (NOT in git)
├── .env.template                      # Environment template (safe to commit)
├── .gitignore                         # Git ignore rules
├── docker-compose.yaml                # Production Docker configuration
├── docker-compose.override.yml        # Development Docker overrides
├── requirements.txt                   # Python dependencies (legacy)
├── pyproject.toml                     # Modern Python project configuration
├── uv.lock                            # Locked dependency versions
│
├── src/                               # Source code
│   ├── api/                           # FastAPI backend
│   │   ├── Dockerfile                 # Backend container config
│   │   ├── backend_api.py             # Main API application
│   │   └── requirements.txt           # Backend dependencies
│   ├── app/                           # Streamlit frontend
│   │   ├── Dockerfile                 # Frontend container config
│   │   ├── app.py                     # Main Streamlit app
│   │   └── assets/                    # Static assets (images, etc.)
│   ├── data/                          # Data processing utilities
│   │   ├── db_utils.py                # Database connection utilities
│   │   ├── download_raw_data.py       # Data download scripts
│   │   ├── init_database.py           # Database initialization
│   │   └── update_database.py         # Database update pipeline
│   ├── jobs/                          # Scheduled jobs and pipelines
│   │   ├── Dockerfile                 # Jobs container config
│   │   ├── daily_pipeline.py          # Daily data/model pipeline
│   │   └── crontab                    # Cron job configuration
│   └── models/                        # ML models and training
│       ├── experiment_svd_gridsearch.py    # SVD hyperparameter tuning
│       ├── experiment_tfidf_gridsearch.py  # TF-IDF hyperparameter tuning
│       ├── train_*.py                 # Individual model training
│       └── recommend_*.py             # Model inference scripts
│
├── data/                              # Data storage (ignored by git)
│
├── monitoring/                        # Monitoring configuration
│   ├── prometheus/                    # Prometheus config
│   │   ├── prometheus.yml             # Main Prometheus config with service discovery
│   │   └── alert.rules                # Comprehensive alerting rules (30+ alerts)
│   ├── grafana/                       # Grafana config
│   │   ├── dashboards/                # Pre-built dashboards (5 dashboards)
│   │   └── provisioning/              # Grafana provisioning with datasources
│   ├── alertmanager/                  # Alertmanager config
│   │   └── config.yml                 # Alert routing and notification config
│   └── bak/                           # Backup monitoring configurations
│
├── scripts/                           # Utility scripts
│   ├── fire_requests.py               # Load testing script
│   ├── dump_db.sh                     # Database backup script
│   └── run_*.sh                       # Service startup scripts
│
├── tests/                             # Test files
│   ├── test_app.py                    # Frontend tests
│   ├── test_auth.py                   # Authentication tests
│   ├── test_model_api.py              # Model API tests
│   ├── test_backend_metrics.py        # Monitoring metrics validation tests
│   └── test_*.py                      # Other test modules
│
├── notebooks/                         # Jupyter notebooks (ignored by git)
│
├── logs/                              # Application logs (ignored by git)
│
├── models/                            # Trained model artifacts (ignored by git)
│
└── mlruns/                            # MLflow experiment tracking (ignored by git)
    ├── experiments/                   # Experiment metadata
    └── models/                        # Model registry

```

## :handshake: Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## :page_facing_up: License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## :pray: Acknowledgments

- [MovieLens](https://grouplens.org/datasets/movielens/) for the dataset
- [TMDB](https://www.themoviedb.org/) for movie metadata
- [scikit-surprise](https://surprise.readthedocs.io/) for collaborative filtering algorithms
- [FastAPI](https://fastapi.tiangolo.com/) for the API framework
- [Streamlit](https://streamlit.io/) for the web interface

--------
