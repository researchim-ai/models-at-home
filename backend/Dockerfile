# One /opt/venv for the API and every built-in training/inference worker.
FROM models-at-home-base:latest
LABEL com.modelsathome.studio.backend-schema="2"
ENV MODELS_AT_HOME_ROOT=/app
COPY backend/ /app/backend/
COPY examples/ /app/examples/
COPY requirements-benchmarking.txt /app/requirements-benchmarking.txt
COPY requirements-world-foundation.txt /app/requirements-world-foundation.txt
COPY requirements-world-local.txt /app/requirements-world-local.txt
COPY requirements-diffusion.txt /app/requirements-diffusion.txt
RUN uv pip install --no-cache --python /opt/venv/bin/python --constraint /app/torch-constraints.txt -r /app/backend/requirements-unified.txt \
 && uv pip check --python /opt/venv/bin/python
RUN python -c "from backend.services.system_report import PROBE; exec(PROBE)"
EXPOSE 8000 8888
CMD ["python", "-m", "uvicorn", "backend.api:app", "--host", "0.0.0.0", "--port", "8000"]
