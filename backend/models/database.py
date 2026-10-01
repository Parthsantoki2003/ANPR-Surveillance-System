import uuid
from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    String,
    Float,
    DateTime,
    Boolean,
    Integer,
    BigInteger,
    JSON,
    Text,
    Uuid,
)
from sqlalchemy.orm import declarative_base

Base = declarative_base()

def now_utc():
    return datetime.now(timezone.utc)

class Camera(Base):
    __tablename__ = "cameras"

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    camera_id = Column(String(50), unique=True, nullable=False, index=True)
    name = Column(String(255), nullable=False)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    rtsp_url = Column(String(512), nullable=False)
    hls_url = Column(String(512), nullable=True)
    whep_url = Column(String(512), nullable=True)
    zone_id = Column(String(100), default="default-zone", index=True)
    status = Column(String(50), default="active")
    
    # Model 1 Hackathon Required Fields
    installation_date = Column(DateTime(timezone=True), nullable=True)
    maintenance_status = Column(String(50), default="Online")
    vendor_name = Column(String(100), nullable=True)
    storage_type = Column(String(50), default="Edge")
    retention_days = Column(Integer, default=7)
    department_owner = Column(String(100), default="Police")
    last_seen = Column(DateTime(timezone=True), default=now_utc)
    
    created_at = Column(DateTime(timezone=True), default=now_utc)
    updated_at = Column(DateTime(timezone=True), default=now_utc, onupdate=now_utc)


class Watchlist(Base):
    __tablename__ = "watchlist"

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    plate_number = Column(String(20), unique=True, nullable=False, index=True)
    severity = Column(String(50), default="MEDIUM", index=True)
    reason = Column(Text, nullable=True)
    added_by = Column(String(255), default="operator")
    created_at = Column(DateTime(timezone=True), default=now_utc)
    expires_at = Column(DateTime(timezone=True), nullable=True)


class ANPREvent(Base):
    __tablename__ = "anpr_events"

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    camera_id = Column(String(50), nullable=False, index=True)
    plate_number = Column(String(20), nullable=False, index=True)
    confidence = Column(Float, default=0.0)
    vehicle_type = Column(String(50), default="car")
    pts_ms = Column(BigInteger, default=0)
    detected_at = Column(DateTime(timezone=True), default=now_utc, index=True)
    bbox = Column(JSON, nullable=True)


class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    event_id = Column(Uuid(as_uuid=True), nullable=True)
    plate_number = Column(String(20), nullable=False, index=True)
    camera_id = Column(String(50), nullable=False)
    severity = Column(String(50), default="MEDIUM", index=True)
    message = Column(Text, nullable=False)
    acknowledged = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), default=now_utc, index=True)


class VehicleRoute(Base):
    __tablename__ = "vehicle_routes"

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    plate_number = Column(String(20), unique=True, nullable=False, index=True)
    first_sighting = Column(DateTime(timezone=True), default=now_utc)
    last_sighting = Column(DateTime(timezone=True), default=now_utc)
    sighting_count = Column(Integer, default=0)
    camera_sequence = Column(JSON, default=list)  # list of {camera_id, timestamp, lat, lng, pts_ms}
