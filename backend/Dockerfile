FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for OpenCV, FFmpeg video/RTSP decoding, and PostgreSQL
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libpq-dev \
    libgl1 \
    libglib2.0-0 \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install lightweight CPU PyTorch (~185 MB) by default instead of 3.5 GB of Linux CUDA wheels
# (Override with `--build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121` for NVIDIA Container Toolkit GPU builds)
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir torch torchvision --index-url ${TORCH_INDEX_URL}

# Install remaining python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend application code (141 MB including YOLO weights & sample CCTV assets)
COPY . .

# Create shared directories for custom video feeds and captured vehicle cards
RUN mkdir -p /custom_feeds/cam_custom_feed /captured_vehicles

EXPOSE 8000

# Start FastAPI application
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
