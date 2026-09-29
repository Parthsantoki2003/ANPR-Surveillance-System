FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# The Docker build context is the repository root. Keeping /app/backend as the
# working directory preserves the relative paths used for local models, sample
# videos, custom feeds, and the 30-camera capture folders.
WORKDIR /app/backend

# OpenCV/FFmpeg runtime libraries plus build tools required by a few OCR wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /tmp/requirements.txt

# Install CUDA-enabled PyTorch first. It uses the NVIDIA GPU when Docker is
# configured with the NVIDIA Container Toolkit and falls back to CPU otherwise.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121
RUN pip install --upgrade pip && \
    pip install torch torchvision --index-url ${TORCH_INDEX_URL} && \
    pip install -r /tmp/requirements.txt

COPY backend/ /app/backend/

# Runtime-persistent folders are mounted by Compose. Creating them in the image
# also keeps the application usable without those mounts.
RUN mkdir -p /app/custom_feeds/cam_custom_feed /app/captured_vehicles

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=45s --retries=8 \
  CMD curl --fail --silent http://localhost:8000/api/feeds/status > /dev/null || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
