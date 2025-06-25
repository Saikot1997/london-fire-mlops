# FastAPI Backend Dockerfile

FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Copy project files
COPY ../../ /app

# # Install dependencies
# RUN pip install --no-cache-dir -r src/api/requirements.txt

# Install system dependencies for building Python packages
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential gcc libffi-dev libssl-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/* \
    && pip install --no-cache-dir -r src/api/requirements.txt

# Expose FastAPI default port
EXPOSE 8000

# Run Streamlit app
CMD ["python", "-m", "uvicorn", "src.api.backend_api:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]