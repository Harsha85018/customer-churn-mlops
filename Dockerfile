# Start from a slim Python base — smaller image, faster pulls.
FROM python:3.12-slim

# Set the working directory inside the container.
WORKDIR /app

# Copy requirements first and install — this layer gets cached, so rebuilds
# are fast as long as requirements.txt hasn't changed.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code and the trained model into the image.
COPY api/ ./api/
COPY src/ ./src/
COPY models/ ./models/

# The API loads the model from this path (relative to /app).
ENV MODEL_PATH=models/churn_model.joblib
ENV PYTHONUNBUFFERED=1

# Document the port the container listens on.
EXPOSE 8000

# Health check so Docker knows if the service is actually alive.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Run the API. We cd into api/ so the flat "from schemas import" resolves,
# and point the model path back up to /app/models.
WORKDIR /app/api
ENV MODEL_PATH=/app/models/churn_model.joblib
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]