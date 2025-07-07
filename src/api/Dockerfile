FROM python:3.10-slim

WORKDIR /app

# Copy project files
COPY src/ /app/src/
COPY data/ /app/data/
COPY models/ /app/models/

# Install build dependencies and Python headers
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    python3-dev \
    libffi-dev \
    libssl-dev \
    && pip install --upgrade pip \
    && pip install --no-cache-dir numpy Cython \
    && rm -rf /var/lib/apt/lists/*

# Install project requirements
RUN pip install --no-cache-dir -r /app/src/api/requirements.txt

# Expose port
EXPOSE 8000

# Run app
CMD ["uvicorn", "src.api.backend_api:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]