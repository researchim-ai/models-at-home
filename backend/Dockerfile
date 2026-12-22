# One /opt/venv for the API and every built-in training/inference worker.
FROM models-at-home-base:latest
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
# TorchCodec dynamically loads the FFmpeg shared libraries, even for audio only.
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/* \
 && python -c "from torchcodec.decoders import AudioDecoder"
# Support a standalone run as the image's appuser without granting write access to code.
RUN install -d -o 1000 -g 1000 /app/models /app/datasets /app/out /app/.runs /app/blueprints /app/notebooks
LABEL com.modelsathome.studio.backend-schema="3"
EXPOSE 8000 8888
CMD ["python", "-m", "uvicorn", "backend.api:app", "--host", "0.0.0.0", "--port", "8000"]
