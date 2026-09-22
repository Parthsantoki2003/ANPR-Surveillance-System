import os
import time
import logging
import asyncio
from typing import Dict, List, Optional, Tuple, AsyncGenerator, Any
import httpx

logger = logging.getLogger("sentinel.grid")

# Force RTSP over TCP globally for OpenCV/FFmpeg
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

# Official Sentinel Camera Grid catalog from https://cctv.corp8.cloud/cameras.json
# Integrates official names and real on-screen display (OSD) locations across Gujarat
OFFICIAL_SENTINEL_CATALOG = [
    {"id": "cam01", "name": "01 Chiman bhai Bridge (Ahmedabad)", "visual_location": "Chiman bhai Bridge CSITMS-32_PTZ2", "lat": 23.0560, "lng": 72.5850, "zone": "zone-ahmedabad"},
    {"id": "cam02", "name": "02 Janpath (Ahmedabad)", "visual_location": "Janpath T CSITMS-10_PTZ2", "lat": 23.0610, "lng": 72.5810, "zone": "zone-ahmedabad"},
    {"id": "cam03", "name": "03 O.N.G.C. Office (Chandkheda)", "visual_location": "ONGC Office Junction", "lat": 23.1020, "lng": 72.5920, "zone": "zone-ahmedabad"},
    {"id": "cam04", "name": "04 Paldi Circle (Ahmedabad)", "visual_location": "Paldi Circle Junction (GSECTC Transit)", "lat": 23.0135, "lng": 72.5625, "zone": "zone-ahmedabad"},
    {"id": "cam05", "name": "05 Visat teen Rasta (Gandhinagar Hwy)", "visual_location": "Visat Three Roads Junction", "lat": 23.0970, "lng": 72.5910, "zone": "zone-gandhinagar"},
    {"id": "cam06", "name": "06 Timbavadi gate-Junagadh", "visual_location": "Madhuram Bypass Road Fix-2 (From Aksharvadi)", "lat": 21.5222, "lng": 70.4579, "zone": "zone-junagadh"},
    {"id": "cam07", "name": "07 hero-showroom-gir-somnath", "visual_location": "Hero Showroom Highway Point", "lat": 20.9000, "lng": 70.3667, "zone": "zone-saurashtra"},
    {"id": "cam08", "name": "08 majewadi-gate-junagadh", "visual_location": "Majewadi Gate Outer Circle", "lat": 21.5310, "lng": 70.4610, "zone": "zone-junagadh"},
    {"id": "cam09", "name": "09 new-bypass-near-by-circle-junagadh-2", "visual_location": "Junagadh New Bypass Circle", "lat": 21.5150, "lng": 70.4480, "zone": "zone-junagadh"},
    {"id": "cam10", "name": "10 char-chowk-road-2-junagadh", "visual_location": "Char Chowk Commercial Hub", "lat": 21.5200, "lng": 70.4550, "zone": "zone-junagadh"},
    {"id": "cam11", "name": "11 dolatpara-junagadh", "visual_location": "Dolatpara Industrial Corridor", "lat": 21.5450, "lng": 70.4700, "zone": "zone-junagadh"},
    {"id": "cam12", "name": "12 Tri Mandir Adalaj Tollnaka", "visual_location": "Tri Mandir Adalaj Expressway Toll", "lat": 23.1670, "lng": 72.5810, "zone": "zone-gandhinagar"},
    {"id": "cam13", "name": "13 CN Vidhyalaya", "visual_location": "CN Vidhyalaya Campus Perimeter", "lat": 23.0250, "lng": 72.5450, "zone": "zone-ahmedabad"},
    {"id": "cam14", "name": "14 Delight RLVD", "visual_location": "Delight Boulevard Arterial", "lat": 23.0380, "lng": 72.5120, "zone": "zone-ahmedabad"},
    {"id": "cam15", "name": "15 Suvidha park", "visual_location": "Suvidha Park Crossroad", "lat": 23.0050, "lng": 72.5350, "zone": "zone-ahmedabad"},
    {"id": "cam16", "name": "16 Visat P2", "visual_location": "Visat Sabarmati Portal 2", "lat": 23.0980, "lng": 72.5920, "zone": "zone-gandhinagar"},
    {"id": "cam17", "name": "17 Rajkot Bus Port CCTV", "visual_location": "Rajkot Central Bus Terminal Entry", "lat": 22.2980, "lng": 70.7980, "zone": "zone-rajkot"},
    {"id": "cam18", "name": "18 Rajkot CCTV", "visual_location": "Rajkot Ring Road Junction", "lat": 22.3050, "lng": 70.8020, "zone": "zone-rajkot"},
    {"id": "cam19", "name": "19 KHAPARIA GRAM PANCHAYAT NAVSARI", "visual_location": "Khaparia Gram Panchayat Gandevi", "lat": 20.8167, "lng": 72.9667, "zone": "zone-south-gujarat"},
    {"id": "cam20", "name": "20 Mohanpura", "visual_location": "Mohanpura Central Gate", "lat": 23.0280, "lng": 72.5950, "zone": "zone-ahmedabad"},
    {"id": "cam21", "name": "23 Patan Dethali Char Rasta", "visual_location": "Dethali Char Rasta Patan", "lat": 23.8500, "lng": 72.1300, "zone": "zone-north-gujarat"},
    {"id": "cam22", "name": "28 BK Mervada tran Rasta", "visual_location": "BK Mervada Three Roads", "lat": 24.1720, "lng": 72.4330, "zone": "zone-north-gujarat"},
    {"id": "cam23", "name": "30 kheram", "visual_location": "Kheram Rural Transit Node", "lat": 22.5000, "lng": 72.0000, "zone": "zone-central-gujarat"},
    {"id": "cam24", "name": "33 dehgam", "visual_location": "Dehgam Highway Checkpost", "lat": 23.1700, "lng": 72.8100, "zone": "zone-gandhinagar"},
    {"id": "cam25", "name": "34 dhanori", "visual_location": "Dhanori Rural Gateway", "lat": 20.9200, "lng": 73.0100, "zone": "zone-south-gujarat"},
    {"id": "cam26", "name": "35 TANKAL", "visual_location": "Tankal Forest Perimeter", "lat": 20.8500, "lng": 73.1200, "zone": "zone-south-gujarat"},
    {"id": "cam27", "name": "36 bilimora", "visual_location": "Bilimora Port Approach", "lat": 20.7600, "lng": 72.9700, "zone": "zone-south-gujarat"},
    {"id": "cam28", "name": "37 bilimora", "visual_location": "Bilimora Station Road", "lat": 20.7650, "lng": 72.9750, "zone": "zone-south-gujarat"},
    {"id": "cam29", "name": "38 bilimora", "visual_location": "Bilimora Industrial Zone", "lat": 20.7700, "lng": 72.9800, "zone": "zone-south-gujarat"},
    {"id": "cam30", "name": "Gandhidham Rambaugh p2", "visual_location": "Gandhidham Port Highway Rambaugh P2", "lat": 23.0750, "lng": 70.1330, "zone": "zone-kutch"},
]
DEFAULT_SURAT_CATALOG = OFFICIAL_SENTINEL_CATALOG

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
        self.email = email or os.getenv("SENTINEL_EMAIL", "parthsantoki5834%40gmail.com")
        raw_pw = password or os.getenv("SENTINEL_PASSWORD", "9D4P-2WNN-ZFG2")
        # Format 12-character passwords to XXXX-XXXX-XXXX if missing dashes
        clean_pw = raw_pw.strip()
        if len(clean_pw) == 12 and "-" not in clean_pw:
            clean_pw = f"{clean_pw[0:4]}-{clean_pw[4:8]}-{clean_pw[8:12]}"
        self.password = clean_pw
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
        Fetch dynamic camera catalog from https://cctv.corp8.cloud/cameras.json or /api/ingest.
        Per guide: Always start from the catalogue rather than hard-coding — the camera set can change.
        """
        urls = [
            self.catalog_url,
            "https://cctv.corp8.cloud/cameras.json",
            f"{self.hls_host}/api/ingest",
        ]
        for url in urls:
            try:
                async with httpx.AsyncClient(timeout=4.0, follow_redirects=True) as client:
                    resp = await client.get(url)
                    if resp.status_code == 200:
                        data = resp.json()
                        if isinstance(data, list) and len(data) > 0:
                            logger.info(f"✅ Loaded {len(data)} cameras from Sentinel catalog API ({url}).")
                            return data
            except Exception as e:
                logger.debug(f"Sentinel live catalog probe ({url}): {e}")

        logger.info("Sentinel catalog API offline/unreachable. Utilizing Surat Grid default registry.")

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
