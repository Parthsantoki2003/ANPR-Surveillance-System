import os
import time
import logging
import asyncio
from typing import Dict, List, Optional, Tuple, AsyncGenerator, Any
import httpx

logger = logging.getLogger("sentinel.grid")

# Force RTSP over TCP globally for OpenCV/FFmpeg
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

# Default camera locations across Surat grid for fallback/offline demo
DEFAULT_SURAT_CATALOG = [
    {"id": "cam01", "name": "Ring Road Flyover North", "lat": 21.1852, "lng": 72.8256, "zone": "zone-central"},
    {"id": "cam02", "name": "Majura Gate Junction", "lat": 21.1784, "lng": 72.8201, "zone": "zone-south"},
    {"id": "cam03", "name": "Athwa Gate Circle", "lat": 21.1712, "lng": 72.8123, "zone": "zone-west"},
    {"id": "cam04", "name": "Adajan Patiya Crossing", "lat": 21.1965, "lng": 72.7984, "zone": "zone-west"},
    {"id": "cam05", "name": "Varachha Main Road", "lat": 21.2145, "lng": 72.8521, "zone": "zone-east"},
    {"id": "cam06", "name": "Katargam Darwaja", "lat": 21.2231, "lng": 72.8290, "zone": "zone-north"},
    {"id": "cam07", "name": "Udhna Teen Rasta", "lat": 21.1512, "lng": 72.8423, "zone": "zone-south"},
    {"id": "cam08", "name": "Dumas Road Expressway", "lat": 21.1345, "lng": 72.7654, "zone": "zone-southwest"},
    {"id": "cam09", "name": "Surat Railway Station Entry", "lat": 21.2045, "lng": 72.8412, "zone": "zone-central"},
    {"id": "cam10", "name": "Textile Market Gate 2", "lat": 21.1899, "lng": 72.8465, "zone": "zone-east"},
]

class SentinelCameraGridClient:
    """
    Production Integrator client for the Sentinel Live Camera Grid.
    Enforces TCP transport, monotonic PTS timing, backoff reconnection,
    and loop/scene cut recovery.
    """

    def __init__(
        self,
        email: Optional[str] = None,
        password: Optional[str] = None,
        ip: Optional[str] = None,
        hls_host: Optional[str] = None,
        rtsp_port: int = 8554,
        whep_port: int = 8889,
        catalog_url: Optional[str] = None,
    ):
        self.email = email or os.getenv("SENTINEL_EMAIL", "operator%40sentinel.corp")
        self.password = password or os.getenv("SENTINEL_PASSWORD", "secret")
        self.ip = ip or os.getenv("SENTINEL_IP", "103.250.160.189")
        self.hls_host = (hls_host or os.getenv("SENTINEL_HLS_HOST", "https://cctv.corp8.cloud")).rstrip("/")
        self.rtsp_port = int(os.getenv("SENTINEL_RTSP_PORT", str(rtsp_port)))
        self.whep_port = int(os.getenv("SENTINEL_WHEP_PORT", str(whep_port)))
        self.catalog_url = catalog_url or os.getenv("SENTINEL_CATALOG_URL", "https://cctv.corp8.cloud/cameras.json")

    def build_rtsp_url(self, camera_id: str) -> str:
        """
        Construct authenticated RTSP stream URL with TCP transport.
        Format: rtsp://<email>:<password>@103.250.160.189:8554/stream/<id>
        """
        # Email @ is already %40 or should be encoded
        email_encoded = self.email if "%40" in self.email else self.email.replace("@", "%40")
        return f"rtsp://{email_encoded}:{self.password}@{self.ip}:{self.rtsp_port}/stream/{camera_id}"

    def build_hls_url(self, camera_id: str) -> str:
        """
        Construct HLS stream URL.
        Format: https://cctv.corp8.cloud/<id>/index.m3u8
        """
        return f"{self.hls_host}/{camera_id}/index.m3u8"

    def build_whep_url(self, camera_id: str) -> str:
        """
        Construct WebRTC WHEP preview URL for low-latency browser rendering.
        Format: http://<email>:<password>@103.250.160.189:8889/stream/<id>/whep
        """
        email_encoded = self.email if "%40" in self.email else self.email.replace("@", "%40")
        return f"http://{email_encoded}:{self.password}@{self.ip}:{self.whep_port}/stream/{camera_id}/whep"

    async def fetch_camera_catalog(self) -> List[Dict[str, Any]]:
        """
        Fetch dynamic camera catalog from https://cctv.corp8.cloud/cameras.json.
        Gracefully falls back to the Surat camera grid catalog if offline.
        """
        try:
            async with httpx.AsyncClient(timeout=4.0, follow_redirects=True) as client:
                resp = await client.get(self.catalog_url)
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, list) and len(data) > 0:
                        logger.info(f"✅ Loaded {len(data)} cameras from Sentinel catalog API.")
                        return data
        except Exception as e:
            logger.info(f"Sentinel live catalog probe: {e}. Utilizing Surat Grid default registry.")

        # Return standardized catalog list
        return [
            {
                "camera_id": item["id"],
                "name": item["name"],
                "latitude": item["lat"],
                "longitude": item["lng"],
                "rtsp_url": self.build_rtsp_url(item["id"]),
                "hls_url": self.build_hls_url(item["id"]),
                "whep_url": self.build_whep_url(item["id"]),
                "zone_id": item["zone"],
                "status": "active"
            }
            for item in DEFAULT_SURAT_CATALOG
        ]

    async def stream_frames(
        self,
        camera_id: str,
        use_hls: bool = False,
        max_fps: float = 15.0,
    ) -> AsyncGenerator[Tuple[Any, int, bool], None]:
        """
        Robust frame streamer complying with all Integrator's Guide rules:
        - Forced TCP
        - Monotonic PTS extraction (CAP_PROP_POS_MSEC)
        - Exponential backoff on disconnect (~2s -> 30s)
        - Loop/scene discontinuity detection
        - Paced frame consumption
        Yields: (frame, pts_ms, is_loop_cut)
        """
        try:
            import cv2
        except ImportError:
            logger.error("OpenCV (cv2) is not installed. Frame capture unavailable.")
            return

        stream_url = self.build_hls_url(camera_id) if use_hls else self.build_rtsp_url(camera_id)
        target_delay = 1.0 / max_fps if max_fps > 0 else 0.033

        backoff = 2.0
        max_backoff = 30.0
        last_pts_ms = 0

        while True:
            logger.info(f"Connecting to camera stream [{camera_id}] via {'HLS' if use_hls else 'RTSP (TCP)'}...")
            cap = cv2.VideoCapture(stream_url, cv2.CAP_FFMPEG)

            if not cap.isOpened():
                logger.warning(
                    f"⚠️ Failed to open {camera_id} at {stream_url}. Retrying in {backoff:.1f}s (exponential backoff)..."
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 1.5, max_backoff)
                continue

            # Connection successful - reset backoff
            logger.info(f"✅ Stream [{camera_id}] connected successfully.")
            backoff = 2.0
            consecutive_failures = 0

            try:
                while cap.isOpened():
                    t_start = time.monotonic()
                    ok, frame = cap.read()

                    if not ok:
                        consecutive_failures += 1
                        if consecutive_failures > 5:
                            logger.warning(f"Repeated frame read failures on {camera_id}. Reconnecting with backoff...")
                            break
                        # Inter-frame gap: tolerate without treating as hard disconnect
                        await asyncio.sleep(0.05)
                        continue

                    consecutive_failures = 0

                    # Monotonic PTS extraction: NEVER trust CAP_PROP_FPS or arrival time
                    pts_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
                    if pts_ms <= 0:
                        pts_ms = int(time.time() * 1000)

                    # Scene Discontinuity / Loop Cut Recovery:
                    # Video feeds loop; when loop occurs, PTS abruptly jumps backwards
                    is_loop_cut = False
                    if last_pts_ms > 0 and pts_ms < (last_pts_ms - 2000):
                        logger.info(f"🔄 Loop point / scene cut detected on {camera_id} (PTS: {last_pts_ms} -> {pts_ms})")
                        is_loop_cut = True

                    last_pts_ms = pts_ms
                    yield frame, pts_ms, is_loop_cut

                    # Pace client load to target FPS
                    elapsed = time.monotonic() - t_start
                    delay = max(0.0, target_delay - elapsed)
                    if delay > 0:
                        await asyncio.sleep(delay)

            except asyncio.CancelledError:
                logger.info(f"Stream [{camera_id}] capture cancelled.")
                break
            except Exception as e:
                logger.warning(f"Error reading stream {camera_id}: {e}")
            finally:
                cap.release()
                logger.info(f"Stream [{camera_id}] capture handle released.")

            # Exponential backoff before reconnecting
            await asyncio.sleep(backoff)
            backoff = min(backoff * 1.5, max_backoff)
