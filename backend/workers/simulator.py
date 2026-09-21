import os
import sys
import time
import random
import logging
import asyncio
import argparse
from typing import List, Optional
from pathlib import Path
import httpx

# Ensure backend root is on sys.path
backend_dir = str(Path(__file__).resolve().parent.parent)
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("sentinel.simulator")

# Realistic Indian plates for simulation
SAMPLE_PLATES = [
    ("GJ05AB1001", "car"),
    ("MH12CD2002", "truck"),
    ("DL01EF3003", "bus"),
    ("GJ01GH4004", "van"),
    ("KA03JK5005", "car"),
    ("GJ05ST9999", "car"),  # Designated default watchlisted target
]

DEFAULT_SURAT_ROUTE = ["cam01", "cam02", "cam03", "cam04", "cam08"]

class GridSimulator:
    """
    Simulates vehicle trajectories and plate sightings moving through the Sentinel Camera Grid.
    Ideal for automated testing, load evaluation, and hackathon judge demonstrations.
    """

    def __init__(self, api_url: Optional[str] = None):
        self.api_url = (api_url or os.getenv("API_URL", "http://localhost:8000")).rstrip("/")
        self.ingest_endpoint = f"{self.api_url}/api/ingest"
        self.watchlist_endpoint = f"{self.api_url}/api/watchlist"
        self.cameras_endpoint = f"{self.api_url}/api/cameras"

    async def register_default_cameras(self, client: httpx.AsyncClient):
        """Ensure default Surat grid cameras exist in the database"""
        from utils.sentinel_client import DEFAULT_SURAT_CATALOG, SentinelCameraGridClient
        grid = SentinelCameraGridClient()

        for c in DEFAULT_SURAT_CATALOG:
            payload = {
                "camera_id": c["id"],
                "name": c["name"],
                "latitude": c["lat"],
                "longitude": c["lng"],
                "rtsp_url": grid.build_rtsp_url(c["id"]),
                "hls_url": grid.build_hls_url(c["id"]),
                "whep_url": grid.build_whep_url(c["id"]),
                "zone_id": c["zone"],
                "status": "active"
            }
            try:
                await client.post(self.cameras_endpoint, json=payload, timeout=5.0)
            except Exception:
                pass
        logger.info(f"✅ Pre-populated {len(DEFAULT_SURAT_CATALOG)} Surat Grid cameras.")

    async def add_target_to_watchlist(self, client: httpx.AsyncClient, plate: str, severity: str = "HIGH"):
        """Add target vehicle to watchlist"""
        payload = {
            "plate_number": plate,
            "severity": severity,
            "reason": "Simulated red-notice vehicle tracking",
            "added_by": "simulator-demo"
        }
        try:
            resp = await client.post(self.watchlist_endpoint, json=payload, timeout=5.0)
            if resp.status_code == 200:
                logger.info(f"🚨 Added target plate [{plate}] to hot watchlist with severity {severity}.")
        except Exception as e:
            logger.warning(f"Notice adding to watchlist: {e}")

    async def emit_sighting(
        self,
        client: httpx.AsyncClient,
        camera_id: str,
        plate_number: str,
        vehicle_type: str,
        pts_ms: int,
        confidence: float = 0.96,
    ):
        """Send a single sighting to /api/ingest"""
        payload = {
            "camera_id": camera_id,
            "plate_number": plate_number,
            "confidence": confidence,
            "vehicle_type": vehicle_type,
            "pts_ms": pts_ms,
            "bbox": [120, 240, 320, 290]
        }
        resp = await client.post(self.ingest_endpoint, json=payload, timeout=5.0)
        logger.info(f"📍 Sighting emitted: [{plate_number}] at {camera_id} (PTS: {pts_ms}ms, HTTP {resp.status_code})")

    async def run_vehicle_journey(
        self,
        plate_number: str,
        vehicle_type: str = "car",
        camera_sequence: Optional[List[str]] = None,
        delay_seconds: float = 3.0,
        is_watchlisted: bool = True,
    ):
        """Simulate a vehicle driving sequentially past camera locations"""
        cameras = camera_sequence or DEFAULT_SURAT_ROUTE
        logger.info(f"🚗 Commencing simulated journey for [{plate_number}] across {len(cameras)} cameras: {cameras}")

        async with httpx.AsyncClient(timeout=10.0) as client:
            await self.register_default_cameras(client)

            if is_watchlisted:
                await self.add_target_to_watchlist(client, plate_number)

            pts_ms = int(time.time() * 1000)
            for idx, cam_id in enumerate(cameras):
                # Increment monotonic PTS for each hop
                pts_ms += int(delay_seconds * 1000)
                conf = round(random.uniform(0.92, 0.98), 2)
                await self.emit_sighting(client, cam_id, plate_number, vehicle_type, pts_ms, conf)

                if idx < len(cameras) - 1:
                    logger.info(f"Vehicle transit in progress... next camera in {delay_seconds:.1f}s")
                    await asyncio.sleep(delay_seconds)

        logger.info(f"🏁 Journey complete for [{plate_number}]. Route fully reconstructed on GIS map!")

async def main():
    parser = argparse.ArgumentParser(description="Sentinel ANPR Camera Grid Simulator")
    parser.add_argument("--plate", default="GJ05ST9999", help="License plate to simulate")
    parser.add_argument("--type", default="car", help="Vehicle type (car, truck, bus, bike)")
    parser.add_argument("--delay", type=float, default=2.0, help="Seconds delay between camera hops")
    parser.add_argument("--nowatch", action="store_true", help="Do not add to watchlist")
    args = parser.parse_args()

    simulator = GridSimulator()
    await simulator.run_vehicle_journey(
        plate_number=args.plate,
        vehicle_type=args.type,
        delay_seconds=args.delay,
        is_watchlisted=not args.nowatch,
    )

if __name__ == "__main__":
    asyncio.run(main())
