FROM python:3.11-slim

# Set up non-root user
RUN groupadd -r appuser && useradd -r -g appuser appuser

WORKDIR /app

# Install system dependencies (e.g. libgomp1 for LightGBM)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and the training pipeline
COPY src/ /app/src/
COPY scripts/ /app/scripts/

# Build model artifacts inside the image so the container is self-contained.
# This keeps data/ and artifacts/ out of version control while still letting
# anyone (including Hugging Face Spaces) build a runnable image from a clean
# checkout, with no pre-existing model files.
RUN python scripts/generate_data.py \
    && python src/training/train.py \
    && rm -rf /app/data

# Change ownership
RUN chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# PORT is honoured so the same image runs locally and on hosts that inject one.
ENV PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://127.0.0.1:${PORT}/health || exit 1

# Start server
CMD ["sh", "-c", "uvicorn src.serving.app:app --host 0.0.0.0 --port ${PORT}"]
