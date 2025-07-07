# Frontend Dockerfile

FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Copy project files
COPY src/ /app/src/
COPY static/ /app/static/

# Install dependencies
RUN pip install --no-cache-dir -r src/app/requirements.txt

# Expose Streamlit default port
EXPOSE 8501

# Run Streamlit app
CMD ["streamlit", "run", "src/app/app.py"]