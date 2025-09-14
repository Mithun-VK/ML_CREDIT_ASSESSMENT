# Multi-stage Dockerfile for AI Credit Scoring System
FROM python:3.11-slim as base

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_NO_CACHE_DIR=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    gcc \
    g++ \
    libpq-dev \
    libgomp1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1-mesa-glx \
    git \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Create app directory and user
RUN groupadd -r appuser && useradd -r -g appuser appuser
WORKDIR /app

# Copy requirements first for better Docker layer caching
COPY requirements.txt requirements-dev.txt ./

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Development stage
FROM base as development

# Install development dependencies
RUN pip install --no-cache-dir -r requirements-dev.txt

# Install additional development tools
RUN pip install --no-cache-dir \
    jupyter \
    jupyterlab \
    ipython \
    notebook

# Copy application code
COPY . .

# Change ownership to appuser
RUN chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# Expose port
EXPOSE 8000

# Command for development with hot reload
CMD ["uvicorn", "src.api.credit_scoring_api:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]

# Production stage
FROM base as production

# Copy only necessary files for production
COPY src/ ./src/
COPY config/ ./config/
COPY scripts/ ./scripts/
COPY requirements.txt ./

# Create necessary directories
RUN mkdir -p /app/logs /app/data/models /app/data/features /app/data/raw /app/data/processed

# Copy configuration templates
COPY config/config.yaml ./config/config.yaml

# Change ownership to appuser
RUN chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# Create non-root directories that the app needs
RUN mkdir -p /app/tmp

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Production command with gunicorn
CMD ["gunicorn", "src.api.credit_scoring_api:app", "-w", "4", "-k", "uvicorn.workers.UvicornWorker", "--bind", "0.0.0.0:8000", "--access-logfile", "-", "--error-logfile", "-", "--log-level", "info"]

# Training stage for model development
FROM production as training

# Install additional ML dependencies for training
USER root
RUN pip install --no-cache-dir \
    hyperopt \
    optuna \
    mlflow \
    wandb \
    jupyter

# Switch back to appuser
USER appuser

# Command for training
CMD ["python", "scripts/train_model.py"]

# Testing stage
FROM development as testing

# Install testing dependencies
USER root
RUN pip install --no-cache-dir \
    pytest-xdist \
    pytest-benchmark \
    locust

USER appuser

# Command for running tests
CMD ["pytest", "tests/", "-v", "--cov=src", "--cov-report=html"]

# Minimal production image with optimizations
FROM python:3.11-alpine as minimal-production

# Install runtime dependencies
RUN apk add --no-cache \
    libpq \
    libgomp \
    curl \
    && addgroup -g 1001 -S appuser \
    && adduser -S appuser -G appuser -u 1001

# Set working directory
WORKDIR /app

# Copy requirements and install
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && rm requirements.txt

# Copy application code
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser config/ ./config/

# Create necessary directories
RUN mkdir -p /app/logs /app/data && chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Production command
CMD ["python", "-m", "uvicorn", "src.api.credit_scoring_api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

# Final production stage (default)
FROM production as final

# Add labels for better container management
LABEL maintainer="AI Credit Scoring Team"
LABEL version="1.0.0"
LABEL description="AI-Driven Alternative Credit Scoring System"
LABEL org.opencontainers.image.title="AI Credit Scoring API"
LABEL org.opencontainers.image.description="Advanced AI-powered credit scoring system"
LABEL org.opencontainers.image.version="1.0.0"
LABEL org.opencontainers.image.authors="AI Credit Scoring Team"

# Set final working directory
WORKDIR /app

# Ensure proper permissions
USER appuser

# Final health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default production command
CMD ["gunicorn", "src.api.credit_scoring_api:app", \
     "-w", "4", \
     "-k", "uvicorn.workers.UvicornWorker", \
     "--bind", "0.0.0.0:8000", \
     "--access-logfile", "-", \
     "--error-logfile", "-", \
     "--log-level", "info", \
     "--timeout", "30", \
     "--keepalive", "5", \
     "--max-requests", "1000", \
     "--max-requests-jitter", "100", \
     "--preload"]
