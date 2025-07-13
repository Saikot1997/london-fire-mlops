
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

# 3. Start with Docker
docker-compose up -d

# 4. Access the app
open http://localhost:8501
```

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
- **Prometheus**: API metrics, request rates, and performance monitoring
- **Grafana**: Visual dashboards for system health and usage patterns
- **Custom Metrics**: Recommendation latency, success rates, and user engagement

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
- **MLflow**: http://localhost:8085
- **Grafana**: http://localhost:3000
- **Prometheus**: http://localhost:9090
- **pgAdmin**: http://localhost:5050
- **cAdvisor**: http://localhost:8080
- **Node Exporter**: http://localhost:9110
- **Alertmanager**: http://localhost:9093
- **Database**: localhost:5432

#### (b) Production Mode (Only user-facing services exposed)
```bash
# Uses only docker-compose.yml (no override)
# Only exposes essential user-facing services
docker-compose -f docker-compose.yml up -d
```

**Production services accessible at:**
- **Frontend**: http://localhost:8501
- **API Documentation**: http://localhost:8000/docs
- **Grafana**: http://localhost:3000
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
- `POST /svd/train` - Train SVD model
- `POST /tfidf/train` - Train TF-IDF model
- `POST /hybrid/train` - Train hybrid model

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
- `movie_recommendation_requests_total` - Total recommendation requests
- `movie_recommendation_duration_seconds` - Recommendation latency
- `user_ratings_total` - Total user ratings
- `model_training_duration_seconds` - Model training time

### Grafana Dashboards
- API performance metrics
- User engagement statistics
- Model training metrics
- System resource utilization

## :test_tube: Testing

### Load Testing
Use the included load testing script:

```bash
python scripts/fire_requests.py --rate 10 --duration 60
```

### Unit Tests
```bash
pytest tests/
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
│   ├── db/                            # Database files
│   │   └── movielens.sql              # Database schema
│   └── raw/                           # Raw datasets
│       └── ml-latest-small/           # MovieLens dataset
│
├── monitoring/                        # Monitoring configuration
│   ├── prometheus/                    # Prometheus config
│   │   ├── prometheus.yml             # Main Prometheus config
│   │   └── alert.rules                # Alert rules
│   ├── grafana/                       # Grafana config
│   │   ├── dashboards/                # Pre-built dashboards
│   │   └── provisioning/              # Grafana provisioning
│   └── alertmanager/                  # Alertmanager config
│
├── scripts/                           # Utility scripts
│   ├── fire_requests.py               # Load testing script
│   ├── get_movielens_data.sh          # Data download script
│   ├── dump_db.sh                     # Database backup script
│   └── run_*.sh                       # Service startup scripts
│
├── tests/                             # Test files
│   ├── test_app.py                    # Frontend tests
│   ├── test_auth.py                   # Authentication tests
│   ├── test_model_api.py              # Model API tests
│   └── test_*.py                      # Other test modules
│
├── notebooks/                         # Jupyter notebooks (ignored by git)
│   ├── playground.ipynb               # Experimentation notebook
│   └── *.ipynb                        # Data analysis notebooks
│
├── logs/                              # Application logs (ignored by git)
│   ├── .gitkeep                       # Keeps empty directory in git
│   ├── backend.log                    # Backend API logs
│   ├── frontend.log                   # Frontend logs
│   ├── mlflow.log                     # MLflow server logs
│   └── cron.log                       # Scheduled job logs
│
├── models/                            # Trained model artifacts (ignored by git)
│   ├── svd_model_bundle.pkl           # SVD model bundle
│   ├── tfidf_model_bundle.pkl         # TF-IDF model bundle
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
