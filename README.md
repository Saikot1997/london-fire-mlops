# Popcorn Prophet
## A MovieLens Recommendation System

A complete movie recommendation system built with FastAPI, Streamlit, and PostgreSQL, featuring multiple recommendation algorithms (SVD, TF-IDF, Hybrid) with MLflow experiment tracking and Prometheus monitoring.

## 🎯 Overview

This project implements a production-ready movie recommendation system with:
- **Multiple recommendation algorithms**: SVD (Collaborative Filtering), TF-IDF (Content-Based), and Hybrid approaches
- **User authentication**: JWT-based authentication system
- **Real-time recommendations**: RESTful API with FastAPI
- **Interactive web interface**: Streamlit-based user interface
- **Experiment tracking**: MLflow for model versioning and monitoring
- **Performance monitoring**: Prometheus + Grafana dashboards
- **Containerized deployment**: Docker Compose orchestration

## 🏗️ Architecture

<img width="2244" height="963" alt="mov-preprocessing-pipeline_v1 5 drawio" src="https://github.com/user-attachments/assets/f03d8c5b-f853-4e35-bcd2-10bb35568a6a" />

<img width="1343" height="1283" alt="mov-production-pipeline_v1 5 drawio" src="https://github.com/user-attachments/assets/a84fde01-6f12-4f71-bb18-b221dfd9f098" />

## 🚀 Features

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

## 📦 Installation

### Prerequisites
- Docker & Docker Compose
- Python 3.10+ (for local development)
- Git

### Quick Start with Docker

1. **Clone the repository:**
```bash
git clone [<repository-url>](https://github.com/DataScientest-Studio/may25_bmlops_int_movie_reco.git)
cd may25_bmlops_int_movie_reco
```

2. **Set up environment variables:**
```bash
cp .env.example .env
# Edit .env with your configuration
```

3. **Choose your deployment mode:**

#### Development Mode (All services accessible)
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

#### Production Mode (Only user-facing services exposed)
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
python src/data/update_database.py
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

## 🔧 Configuration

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

## 📊 API Endpoints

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

## 🔬 Machine Learning Pipeline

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

## 📈 Monitoring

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

## 🧪 Testing

### Load Testing
Use the included load testing script:

```bash
python scripts/fire_requests.py --rate 10 --duration 60
```

### Unit Tests
```bash
pytest tests/
```

## 🔄 Data Pipeline

### Daily Pipeline
The system includes an automated daily pipeline that:
1. Updates the database with new MovieLens data
2. Runs hyperparameter tuning experiments
3. Registers best-performing models

### Data Sources
- **MovieLens Dataset**: User ratings and movie metadata
- **TMDB API**: Movie posters and additional metadata

## 📝 Project Structure

```
├── src/
│   ├── api/                # FastAPI backend
│   ├── app/                # Streamlit frontend
│   ├── data/               # Data processing utilities
│   ├── models/             # ML models and training scripts
│   └── jobs/               # Scheduled jobs and pipelines
├── monitoring/             # Prometheus & Grafana configs
├── scripts/                # Utility scripts
├── tests/                  # Test files
├── docker-compose.yaml     # Docker orchestration
└── pyproject.toml          # Python dependencies
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [MovieLens](https://grouplens.org/datasets/movielens/) for the dataset
- [TMDB](https://www.themoviedb.org/) for movie metadata
- [scikit-surprise](https://surprise.readthedocs.io/) for collaborative filtering algorithms
- [FastAPI](https://fastapi.tiangolo.com/) for the API framework
- [Streamlit](https://streamlit.io/) for the web interface

--------

<p><small>Project based on the <a target="_blank" href="https://drivendata.github.io/cookiecutter-data-science/">cookiecutter data science project template</a>. #cookiecutterdatascience</small></p>

