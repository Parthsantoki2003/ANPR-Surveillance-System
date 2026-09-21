import os
import sys
import logging
import asyncio
from typing import List, Dict, Any, Optional
from pathlib import Path
import httpx

# Ensure backend root is on sys.path
backend_dir = str(Path(__file__).resolve().parent.parent)
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from utils.sentinel_client import SentinelCameraGridClient
from utils.video_processor import VideoProcessor

logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("sentinel.worker")

class StreamWorker:
    """
    Video Ingestion Daemon:
    Consumes live camera streams from the Sentinel Camera Grid,
    extracts license plates using YOLOv9 & OCR, and publishes to /api/ingest.
    """

    def __init__(
        self,
        api_url: Optional[str] = None,
        use_hls: bool = False,
        max_fps: float = 12.0,
    ):
        self.api_url = (api_url or os.getenv("API_URL", "http://localhost:8000")).rstrip("/")
        self.ingest_endpoint = f"{self.api_url}/api/ingest"
        self.use_hls = use_hls
        self.max_fps = max_fps
        self.grid_client = SentinelCameraGridClient()
        self.processor = VideoProcessor()
        self.running_tasks: Dict[str, asyncio.Task] = {}
        self.is_running = False

    async def send_detection(self, client: httpx.AsyncClient, detection: Dict[str, Any]):
        """Transmit detected plate event to FastAPI /api/ingest endpoint"""
        try:
            payload = {
                "camera_id": detection["camera_id"],
                "plate_number": detection["plate_number"],
                "confidence": detection["confidence"],
                "vehicle_type": detection.get("vehicle_type", "car"),
                "pts_ms": detection.get("pts_ms", 0),
                "bbox": detection.get("bbox", None),
            }
            resp = await client.post(self.ingest_endpoint, json=payload, timeout=5.0)
            if resp.status_code == 200:
                logger.debug(f"Dispatched plate [{payload['plate_number']}] at {payload['camera_id']}")
        except Exception as e:
            logger.warning(f"Failed to post detection to {self.ingest_endpoint}: {e}")

    async def run_camera_consumer(self, camera_id: str):
        """Single camera consumer loop"""
        logger.info(f"🚀 Starting ingestion worker for camera: {camera_id}")
        async with httpx.AsyncClient(timeout=10.0) as http_client:
            stream_gen = self.grid_client.stream_frames(
                camera_id=camera_id,
                use_hls=self.use_hls,
                max_fps=self.max_fps,
            )

            async for frame, pts_ms, is_loop_cut in stream_gen:
                if not self.is_running:
                    break

                if is_loop_cut:
                    logger.info(f"Handling stream loop discontinuity on {camera_id} - state preserved.")

                # Process frame
                detections = await self.processor.process_frame(
                    frame=frame,
                    camera_id=camera_id,
                    pts_ms=pts_ms,
                )

                for det in detections:
                    await self.send_detection(http_client, det)

    async def start(self, camera_ids: Optional[List[str]] = None):
        """Start multi-camera stream processing"""
        self.is_running = True

        if not camera_ids:
            # Sync with catalog
            catalog = await self.grid_client.fetch_camera_catalog()
            # Select up to first 4 cameras for concurrent worker processing
            camera_ids = [c["camera_id"] for c in catalog[:4]]

        logger.info(f"Monitoring {len(camera_ids)} Sentinel cameras: {camera_ids}")

        tasks = []
        for cid in camera_ids:
            task = asyncio.create_task(self.run_camera_consumer(cid))
            self.running_tasks[cid] = task
            tasks.append(task)

        await asyncio.gather(*tasks, return_exceptions=True)

    def stop(self):
        """Stop all camera consumers"""
        self.is_running = False
        for cid, task in self.running_tasks.items():
            task.cancel()
        logger.info("Stopped all stream workers.")

async def main():
    worker = StreamWorker()
    try:
        await worker.start()
    except KeyboardInterrupt:
        worker.stop()

if __name__ == "__main__":
    asyncio.run(main())
