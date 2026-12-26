FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MLFLOW_DISABLE_TELEMETRY=true MODELHARBOR_HOME=/state
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home --uid 10001 harbor && mkdir /state && chown harbor:harbor /state
COPY modelharbor ./modelharbor
WORKDIR /state
ENV PYTHONPATH=/app
USER harbor
EXPOSE 8788
CMD ["python","-m","uvicorn","modelharbor.api:app","--host","0.0.0.0","--port","8788"]
