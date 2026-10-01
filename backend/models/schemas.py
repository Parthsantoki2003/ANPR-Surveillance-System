from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, List, Dict, Any
from datetime import datetime
from uuid import UUID

# ==============================================================================
# CAMERA SCHEMAS
# ==============================================================================

class CameraCreate(BaseModel):
    camera_id: str = Field(..., description="Unique camera identifier, e.g. 'cam01'")
    name: str = Field(..., description="Human-readable camera name, e.g. 'Ring Road Junction'")
    latitude: float = Field(..., description="Latitude coordinate")
    longitude: float = Field(..., description="Longitude coordinate")
    rtsp_url: str = Field(..., description="RTSP video stream URL")
    hls_url: Optional[str] = Field(None, description="HLS video stream URL")
    whep_url: Optional[str] = Field(None, description="WebRTC WHEP preview URL")
    zone_id: Optional[str] = Field("default-zone", description="Zone identifier")
    status: Optional[str] = Field("active", description="Camera status: active, offline, degraded")
    installation_date: Optional[datetime] = Field(None, description="Installation timestamp")
    maintenance_status: Optional[str] = Field("Online", description="Online, Offline, Degraded")
    vendor_name: Optional[str] = Field(None, description="Vendor or manufacturer name")
    storage_type: Optional[str] = Field("Edge", description="Storage architecture: Edge, Cloud, Local")
    retention_days: Optional[int] = Field(7, description="Video retention period in days")
    department_owner: Optional[str] = Field("Police", description="Department: Police, RTO, Civil Supplies")
    last_seen: Optional[datetime] = Field(None, description="Timestamp of last successful ping")

class CameraResponse(CameraCreate):
    id: UUID
    created_at: datetime
    updated_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)

# ==============================================================================
# ANPR EVENT & INGEST SCHEMAS
# ==============================================================================

class PlateEventCreate(BaseModel):
    camera_id: str = Field(..., description="Source camera ID")
    plate_number: str = Field(..., description="Detected license plate text")
    confidence: float = Field(0.0, description="Detection/OCR confidence score (0.0 - 1.0)")
    vehicle_type: str = Field("car", description="Vehicle classification (car, truck, bus, bike, van)")
    pts_ms: int = Field(0, description="Monotonic Presentation Timestamp from video frame")
    bbox: Optional[List[int]] = Field(None, description="Bounding box [x1, y1, x2, y2]")

class PlateEventResponse(PlateEventCreate):
    id: UUID
    detected_at: datetime

    model_config = ConfigDict(from_attributes=True)

# ==============================================================================
# WATCHLIST SCHEMAS
# ==============================================================================

class WatchlistEntry(BaseModel):
    plate_number: str = Field(..., description="Target license plate")
    severity: str = Field("MEDIUM", description="Alert severity: LOW, MEDIUM, HIGH")
    reason: Optional[str] = Field(None, description="Operational rationale for tracking")
    added_by: Optional[str] = Field("operator", description="Creator identity")

class WatchlistResponse(WatchlistEntry):
    id: UUID
    created_at: datetime
    expires_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)

# ==============================================================================
# ALERT SCHEMAS
# ==============================================================================

class AlertCreate(BaseModel):
    plate_number: str
    camera_id: str
    severity: str = "MEDIUM"
    message: str
    event_id: Optional[UUID] = None

class AlertResponse(BaseModel):
    id: UUID
    event_id: Optional[UUID] = None
    plate_number: str
    camera_id: str
    severity: str
    message: str
    acknowledged: bool = False
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)

# ==============================================================================
# VEHICLE ROUTE SCHEMAS
# ==============================================================================

class SightingPoint(BaseModel):
    camera_id: str
    name: Optional[str] = None
    latitude: float
    longitude: float
    detected_at: str
    pts_ms: int

class VehicleRouteResponse(BaseModel):
    plate_number: str
    sighting_count: int
    first_sighting: Optional[datetime] = None
    last_sighting: Optional[datetime] = None
    coordinates: List[List[float]] = Field(default_factory=list, description="[[lat, lng], ...]")
    camera_sequence: List[Dict[str, Any]] = Field(default_factory=list)

    model_config = ConfigDict(from_attributes=True)

# ==============================================================================
# HEALTH SCHEMAS
# ==============================================================================

class HealthResponse(BaseModel):
    status: str
    timestamp: str
    services: Dict[str, Any]

class LiveSourceSettingsUpdate(BaseModel):
    mode: Optional[str] = "auto"
    sentinel_email: Optional[str] = None
    sentinel_password: Optional[str] = None
    custom_rtsp_url: Optional[str] = None
    vision_provider: Optional[str] = None  # "groq" | "gemini" | "gpt"
    openai_api_key: Optional[str] = None
    openai_model: Optional[str] = None
    groq_api_key: Optional[str] = None
    groq_model: Optional[str] = None
    gemini_api_key: Optional[str] = None
    gemini_model: Optional[str] = None
    anpr_engine_mode: Optional[str] = None
    llm_quality_filter: Optional[bool] = None
