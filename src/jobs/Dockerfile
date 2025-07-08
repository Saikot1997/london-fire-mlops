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
COPY src/jobs/requirements.txt .
# RUN pip install --no-cache-dir numpy scikit-surprise==1.1.4

# Install the rest of your requirements (if any)
RUN pip install --no-cache-dir -r requirements.txt

# --- Runtime stage ---
FROM python:3.10-slim

WORKDIR /app

# Copy only the installed packages from the build stage
COPY --from=build /usr/local/lib/python3.10/site-packages /usr/local/lib/python3.10/site-packages
COPY --from=build /usr/local/bin /usr/local/bin

# Install cron, vim & git
RUN apt-get update && apt-get install -y cron && apt-get install -y vim && apt-get install -y git

# Copy your crontab file
COPY src/jobs/crontab /app/src/jobs/crontab

# Give execution rights on the cron job
RUN chmod +x /app/src/jobs/crontab

# Apply cron job
RUN crontab /app/src/jobs/crontab

# Create the log file to be able to run tail
RUN mkdir -p /app/logs
RUN touch /app/logs/cron.log

# Copy your app code
COPY src/ /app/src/
COPY data/ /app/data/
COPY models/ /app/models/
COPY logs/ /app/logs/

# Start the cron service and tail the log file
# Here a workaround to ensure the environment variables are available
# -> first dump environment variabels to /tmp/container.env
# -> then they are read by the cron job from that file
CMD ["sh", "-c", "printenv > /tmp/container.env && cron && tail -f /app/logs/cron.log"]
