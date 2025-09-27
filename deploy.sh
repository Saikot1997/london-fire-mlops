#!/bin/bash
# Docker deployment script for LFB ML Pipeline

echo "🚀 Starting London Fire Brigade ML Pipeline Deployment"
echo "=================================================="

# Check if Docker and Docker Compose are installed
if ! command -v docker &> /dev/null; then
    echo "❌ Docker is not installed. Please install Docker first."
    exit 1
fi

if ! command -v docker-compose &> /dev/null; then
    echo "❌ Docker Compose is not installed. Please install Docker Compose first."
    exit 1
fi

# Stop and remove existing containers
echo "🧹 Cleaning up existing containers..."
docker-compose down --volumes --remove-orphans

# Build and start services
echo "🔨 Building Docker images..."
docker-compose build

echo "🚀 Starting services..."
docker-compose up -d

# Wait for services to start
echo "⏳ Waiting for services to initialize..."
sleep 30

# Check service health
echo "🔍 Checking service health..."

# Check MLflow
if curl -s http://localhost:5000/health > /dev/null; then
    echo "✅ MLflow Server: Running on http://localhost:5000"
else
    echo "❌ MLflow Server: Not responding"
fi

# Check FastAPI
if curl -s http://localhost:8000/health > /dev/null; then
    echo "✅ FastAPI Service: Running on http://localhost:8000"
else
    echo "❌ FastAPI Service: Not responding"
fi

# Check Airflow
if curl -s http://localhost:8081/health > /dev/null; then
    echo "✅ Airflow Webserver: Running on http://localhost:8081"
    echo "   Username: admin | Password: admin"
else
    echo "❌ Airflow Webserver: Not responding"
fi

echo ""
echo "🎉 Deployment Complete!"
echo "======================================"
echo "📊 MLflow UI:     http://localhost:5000"
echo "🔮 FastAPI Docs:  http://localhost:8000/docs"
echo "🌊 Airflow UI:    http://localhost:8081"
echo "======================================"

# Show running containers
echo ""
echo "📋 Running Containers:"
docker-compose ps
