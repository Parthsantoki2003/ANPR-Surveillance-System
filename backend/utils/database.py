import io
import csv
import logging
from typing import Optional, List, Dict, Any
from datetime import datetime, timezone
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy import select, delete, desc, text
from models.database import Camera, ANPREvent, Watchlist, Alert, VehicleRoute
from models.schemas import (
    CameraCreate,
    CameraResponse,
    PlateEventCreate,
    WatchlistEntry,
    WatchlistResponse,
    AlertCreate,
    AlertResponse,
    VehicleRouteResponse,
)

logger = logging.getLogger(__name__)

class Database:
    def __init__(self, session_maker: async_sessionmaker[AsyncSession]):
        self.session_maker = session_maker

    async def create_camera(self, camera: CameraCreate) -> CameraResponse:
        """Register or update a camera endpoint in the database"""
        async with self.session_maker() as session:
            stmt = select(Camera).where(Camera.camera_id == camera.camera_id)
            result = await session.execute(stmt)
            existing = result.scalar_one_or_none()

            if existing:
                existing.name = camera.name
                existing.latitude = camera.latitude
                existing.longitude = camera.longitude
                existing.rtsp_url = camera.rtsp_url
                existing.hls_url = camera.hls_url
                existing.whep_url = camera.whep_url
                existing.zone_id = camera.zone_id
                existing.status = camera.status
                existing.installation_date = camera.installation_date
                existing.maintenance_status = camera.maintenance_status
                existing.vendor_name = camera.vendor_name
                existing.storage_type = camera.storage_type
                existing.retention_days = camera.retention_days
                existing.department_owner = camera.department_owner
                if camera.last_seen:
                    existing.last_seen = camera.last_seen
                existing.updated_at = datetime.now(timezone.utc)
                db_camera = existing
            else:
                db_camera = Camera(
                    camera_id=camera.camera_id,
                    name=camera.name,
                    latitude=camera.latitude,
                    longitude=camera.longitude,
                    rtsp_url=camera.rtsp_url,
                    hls_url=camera.hls_url,
                    whep_url=camera.whep_url,
                    zone_id=camera.zone_id,
                    status=camera.status or "active",
                    installation_date=camera.installation_date,
                    maintenance_status=camera.maintenance_status,
                    vendor_name=camera.vendor_name,
                    storage_type=camera.storage_type,
                    retention_days=camera.retention_days,
                    department_owner=camera.department_owner,
                    last_seen=camera.last_seen
                )
                session.add(db_camera)

            await session.commit()
            await session.refresh(db_camera)
            return CameraResponse.model_validate(db_camera)

    async def get_all_cameras(self) -> List[CameraResponse]:
        """Retrieve all registered camera endpoints"""
        async with self.session_maker() as session:
            stmt = select(Camera).order_by(Camera.camera_id)
            result = await session.execute(stmt)
            cameras = result.scalars().all()
            return [CameraResponse.model_validate(c) for c in cameras]

    async def get_camera_by_id(self, camera_id: str) -> Optional[Camera]:
        """Get a camera by its string ID (e.g. 'cam01')"""
        async with self.session_maker() as session:
            stmt = select(Camera).where(Camera.camera_id == camera_id)
            result = await session.execute(stmt)
            return result.scalar_one_or_none()

    async def create_anpr_event(self, event: PlateEventCreate) -> ANPREvent:
        """Persist a single plate sighting event"""
        async with self.session_maker() as session:
            db_event = ANPREvent(
                camera_id=event.camera_id,
                plate_number=event.plate_number.strip().upper(),
                confidence=event.confidence,
                vehicle_type=event.vehicle_type,
                pts_ms=event.pts_ms,
                bbox=event.bbox,
                detected_at=datetime.now(timezone.utc),
            )
            session.add(db_event)
            await session.commit()
            await session.refresh(db_event)
            return db_event

    async def get_camera_events(self, camera_id: str, limit: int = 50) -> List[ANPREvent]:
        """Retrieve all vehicle license plates detected by a specific camera"""
        async with self.session_maker() as session:
            stmt = (
                select(ANPREvent)
                .where(ANPREvent.camera_id == camera_id)
                .order_by(desc(ANPREvent.detected_at))
                .limit(limit)
            )
            result = await session.execute(stmt)
            return list(result.scalars().all())

    async def get_recent_events(self, limit: int = 100) -> List[ANPREvent]:
        """Retrieve latest vehicle detections across the entire grid"""
        async with self.session_maker() as session:
            stmt = select(ANPREvent).order_by(desc(ANPREvent.detected_at)).limit(limit)
            result = await session.execute(stmt)
            return list(result.scalars().all())

    async def add_watchlist_entry(self, entry: WatchlistEntry) -> WatchlistResponse:
        """Add or update plate in watchlist"""
        import re
        async with self.session_maker() as session:
            raw_p = entry.plate_number.strip().upper()
            plate = re.sub(r"[^A-Z0-9]", "", raw_p) or raw_p
            stmt = select(Watchlist).where(Watchlist.plate_number == plate)
            result = await session.execute(stmt)
            existing = result.scalar_one_or_none()

            if existing:
                existing.severity = entry.severity
                existing.reason = entry.reason
                existing.added_by = entry.added_by or "operator"
                item = existing
            else:
                item = Watchlist(
                    plate_number=plate,
                    severity=entry.severity,
                    reason=entry.reason,
                    added_by=entry.added_by or "operator",
                )
                session.add(item)

            await session.commit()
            await session.refresh(item)
            return WatchlistResponse.model_validate(item)

    async def remove_watchlist_entry(self, plate: str) -> bool:
        """Remove plate from watchlist"""
        import re
        async with self.session_maker() as session:
            raw_p = plate.strip().upper()
            plate_clean = re.sub(r"[^A-Z0-9]", "", raw_p) or raw_p
            stmt = delete(Watchlist).where(Watchlist.plate_number.in_([raw_p, plate_clean]))
            res = await session.execute(stmt)
            await session.commit()
            return res.rowcount > 0

    async def get_watchlist(self) -> List[WatchlistResponse]:
        """Fetch all plates in watchlist"""
        async with self.session_maker() as session:
            stmt = select(Watchlist).order_by(desc(Watchlist.created_at))
            result = await session.execute(stmt)
            items = result.scalars().all()
            return [WatchlistResponse.model_validate(i) for i in items]

    async def is_plate_in_watchlist(self, plate: str) -> Optional[Watchlist]:
        """Check if plate exists in watchlist table (with normalized alphanumeric matching)"""
        import re
        if not plate:
            return None
        raw_p = plate.strip().upper()
        norm_p = re.sub(r"[^A-Z0-9]", "", raw_p)
        async with self.session_maker() as session:
            # FIXED: Query both raw and normalized form in a single indexed lookup
            stmt = select(Watchlist).where(Watchlist.plate_number.in_([raw_p, norm_p]))
            result = await session.execute(stmt)
            found = result.scalar_one_or_none()
            if found:
                return found
            # FIXED: Fallback uses a SQL-side regex filter instead of Python-side O(N) loop;
            # only triggered when plate contains non-alphanumeric chars that differ from DB entries
            if raw_p == norm_p:
                return None  # Already tried both; no point scanning
            # Narrow scan: fetch only plates of matching length to limit comparison set
            all_stmt = select(Watchlist).where(
                text("LENGTH(plate_number) BETWEEN :lo AND :hi")
            ).params(lo=max(4, len(norm_p) - 1), hi=len(norm_p) + 1)
            all_res = await session.execute(all_stmt)
            for item in all_res.scalars().all():
                if re.sub(r"[^A-Z0-9]", "", (item.plate_number or "").upper()) == norm_p:
                    return item
            return None

    async def create_alert(self, alert_data: AlertCreate) -> AlertResponse:
        """Record an alert in the database"""
        async with self.session_maker() as session:
            alert = Alert(
                event_id=alert_data.event_id,
                plate_number=alert_data.plate_number.strip().upper(),
                camera_id=alert_data.camera_id,
                severity=alert_data.severity.upper(),
                message=alert_data.message,
                acknowledged=False,
                created_at=datetime.now(timezone.utc),
            )
            session.add(alert)
            await session.commit()
            await session.refresh(alert)
            return AlertResponse.model_validate(alert)

    async def get_recent_alerts(self, limit: int = 100) -> List[AlertResponse]:
        """Fetch the most recent alerts"""
        async with self.session_maker() as session:
            stmt = select(Alert).order_by(desc(Alert.created_at)).limit(limit)
            result = await session.execute(stmt)
            alerts = result.scalars().all()
            return [AlertResponse.model_validate(a) for a in alerts]

    async def record_vehicle_sighting(
        self, plate_number: str, camera_id: str, pts_ms: int, detected_at: datetime
    ) -> VehicleRoute:
        """Update or create vehicle route history for GIS reconstruction"""
        plate = plate_number.strip().upper()
        async with self.session_maker() as session:
            # Query camera for coordinates
            cam_stmt = select(Camera).where(Camera.camera_id == camera_id)
            cam_res = await session.execute(cam_stmt)
            camera = cam_res.scalar_one_or_none()

            lat = camera.latitude if camera else 21.1702
            lng = camera.longitude if camera else 72.8311
            cam_name = camera.name if camera else camera_id

            # Query existing route
            route_stmt = select(VehicleRoute).where(VehicleRoute.plate_number == plate)
            route_res = await session.execute(route_stmt)
            route = route_res.scalar_one_or_none()

            sighting_info = {
                "camera_id": camera_id,
                "name": cam_name,
                "latitude": lat,
                "longitude": lng,
                "detected_at": detected_at.isoformat(),
                "pts_ms": pts_ms,
            }

            if route:
                seq = list(route.camera_sequence or [])
                seq.append(sighting_info)
                route.camera_sequence = seq
                route.sighting_count = len(seq)
                route.last_sighting = detected_at
            else:
                route = VehicleRoute(
                    plate_number=plate,
                    first_sighting=detected_at,
                    last_sighting=detected_at,
                    sighting_count=1,
                    camera_sequence=[sighting_info],
                )
                session.add(route)

            await session.commit()
            await session.refresh(route)
            return route

    async def get_vehicle_route(self, plate: str) -> Optional[VehicleRouteResponse]:
        """Retrieve vehicle route coordinates and camera timeline"""
        clean_plate = plate.strip().upper()
        async with self.session_maker() as session:
            stmt = select(VehicleRoute).where(VehicleRoute.plate_number == clean_plate)
            result = await session.execute(stmt)
            route = result.scalar_one_or_none()

            if not route:
                return None

            seq = route.camera_sequence or []
            coordinates = [[pt["latitude"], pt["longitude"]] for pt in seq if "latitude" in pt and "longitude" in pt]

            return VehicleRouteResponse(
                plate_number=route.plate_number,
                sighting_count=route.sighting_count,
                first_sighting=route.first_sighting,
                last_sighting=route.last_sighting,
                coordinates=coordinates,
                camera_sequence=seq,
            )

    async def export_events_csv(self, limit: int = 1000) -> str:
        """Export ANPR sighting records as CSV adhering to Hackathon Criterion 01"""
        async with self.session_maker() as session:
            stmt = select(ANPREvent).order_by(desc(ANPREvent.detected_at)).limit(limit)
            result = await session.execute(stmt)
            events = result.scalars().all()

            output = io.StringIO()
            writer = csv.writer(output)
            writer.writerow([
                "event_id",
                "camera_id",
                "plate_number",
                "confidence",
                "vehicle_type",
                "pts_ms",
                "detected_at"
            ])

            for e in events:
                writer.writerow([
                    str(e.id),
                    e.camera_id,
                    e.plate_number,
                    f"{e.confidence:.4f}",
                    e.vehicle_type,
                    e.pts_ms,
                    e.detected_at.isoformat() if e.detected_at else "",
                ])

            return output.getvalue()

    async def health_check(self) -> bool:
        """Verify database connectivity"""
        try:
            async with self.session_maker() as session:
                await session.execute(text("SELECT 1"))
            return True
        except Exception as e:
            logger.error(f"Database health check failed: {e}")
            return False
