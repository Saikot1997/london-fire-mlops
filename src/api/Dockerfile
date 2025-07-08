# --- Build stage ---
FROM python:3.10-slim as build

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    python3-dev \
    libffi-dev \
    libssl-dev \
    && pip install --upgrade pip

# Install only numpy and scikit-surprise (forces build here)
COPY src/api/requirements.txt .
# RUN pip install --no-cache-dir numpy scikit-surprise==1.1.4

# Install the rest of your requirements (if any)
RUN pip install --no-cache-dir -r requirements.txt

# --- Runtime stage ---
FROM python:3.10-slim

WORKDIR /app

# Copy only the installed packages from the build stage
COPY --from=build /usr/local/lib/python3.10/site-packages /usr/local/lib/python3.10/site-packages
COPY --from=build /usr/local/bin /usr/local/bin

# Create the log file to be able to run tail
RUN mkdir -p /app/logs
RUN touch /app/logs/backend.log

# Copy your app code
COPY src/ /app/src/
COPY data/ /app/data/
COPY models/ /app/models/

EXPOSE 8000

# CMD ["uvicorn", "src.api.backend_api:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
CMD ["sh", "-c", "uvicorn src.api.backend_api:app --host 0.0.0.0 --port 8000 --reload 2>&1 | tee /app/logs/backend.log"]
