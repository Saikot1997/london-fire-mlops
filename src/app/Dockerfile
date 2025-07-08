# Frontend Dockerfile

FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Create the log file to be able to run tail
RUN mkdir -p /app/logs
RUN touch /app/logs/frontend.log

# Copy project files
COPY src/ /app/src/
COPY static/ /app/static/
COPY logs/ /app/logs/

# Install dependencies
RUN pip install --no-cache-dir -r src/app/requirements.txt

# Expose Streamlit default port
EXPOSE 8501

# Run Streamlit app
CMD ["sh", "-c", "streamlit run src/app/app.py 2>&1 | tee /app/logs/frontend.log"]