import pytest
import os
import sys
from pathlib import Path

# Ensure backend directory is in sys.path
backend_dir = str(Path(__file__).resolve().parent.parent)
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

# Ensure test uses SQLite for isolated fast local verification
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"
os.environ["REDIS_URL"] = "redis://localhost:6379/0"
os.environ["KAFKA_BOOTSTRAP_SERVERS"] = "localhost:9092"

from fastapi.testclient import TestClient
from main import app

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client

def test_health_check(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "services" in data
    assert "timestamp" in data

def test_camera_registration_and_list(client):
    # Register test camera
    payload = {
        "camera_id": "cam01",
        "name": "Surat Ring Road Junction",
        "latitude": 21.1702,
        "longitude": 72.8311,
        "rtsp_url": "rtsp://user%40example.com:pass@103.250.160.189:8554/stream/cam01",
        "hls_url": "https://cctv.corp8.cloud/cam01/index.m3u8",
        "whep_url": "http://user%40example.com:pass@103.250.160.189:8889/stream/cam01/whep",
        "zone_id": "zone-south",
        "status": "active"
    }
    create_res = client.post("/api/cameras", json=payload)
    assert create_res.status_code == 200
    created = create_res.json()
    assert created["camera_id"] == "cam01"
    assert created["name"] == "Surat Ring Road Junction"

    # List cameras
    list_res = client.get("/api/cameras")
    assert list_res.status_code == 200
    cameras = list_res.json()
    assert len(cameras) >= 1
    assert any(c["camera_id"] == "cam01" for c in cameras)

def test_watchlist_operations(client):
    # Add plate to watchlist
    plate = "GJ05CD1234"
    add_res = client.post("/api/watchlist", json={
        "plate_number": plate,
        "severity": "HIGH",
        "reason": "Stolen vehicle alert",
        "added_by": "police-hq"
    })
    assert add_res.status_code == 200
    data = add_res.json()
    assert data["plate_number"] == plate
    assert data["severity"] == "HIGH"

    # List watchlist
    list_res = client.get("/api/watchlist")
    assert list_res.status_code == 200
    items = list_res.json()
    assert any(i["plate_number"] == plate for i in items)

    # Delete plate
    del_res = client.delete(f"/api/watchlist/{plate}")
    assert del_res.status_code == 200

def test_ingest_plate_and_route(client):
    plate = "MH12AB9999"
    # Ingest detection 1 at cam01
    event_payload = {
        "camera_id": "cam01",
        "plate_number": plate,
        "confidence": 0.96,
        "vehicle_type": "car",
        "pts_ms": 105000,
        "bbox": [100, 200, 300, 250]
    }
    ingest_res = client.post("/api/ingest", json=event_payload)
    assert ingest_res.status_code == 200
    res_data = ingest_res.json()
    assert res_data["status"] == "accepted"
    assert "event_id" in res_data

    # Query vehicle route
    route_res = client.get(f"/api/vehicle/{plate}")
    assert route_res.status_code == 200
    route = route_res.json()
    assert route["plate_number"] == plate
    assert route["sighting_count"] >= 1
    assert len(route["coordinates"]) >= 1

def test_export_csv(client):
    res = client.get("/api/export")
    assert res.status_code == 200
    assert "text/csv" in res.headers["content-type"]
    lines = res.text.strip().split("\n")
    assert len(lines) >= 1
    header = lines[0].strip()
    assert "event_id" in header
    assert "plate_number" in header
    assert "confidence" in header
