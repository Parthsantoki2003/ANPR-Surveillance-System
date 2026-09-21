import os
import sys
from pathlib import Path

# Ensure backend directory is in sys.path
backend_dir = str(Path(__file__).resolve().parent.parent)
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

# Force isolated SQLite database for zero-dependency standalone verification
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"
os.environ["REDIS_URL"] = "redis://localhost:6379/0"
os.environ["KAFKA_BOOTSTRAP_SERVERS"] = "localhost:9092"

from fastapi.testclient import TestClient
from main import app

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

def run_end_to_end_verification():
    print("=" * 75)
    print(">>> SENTINEL HACKATHON - AUTOMATED END-TO-END SYSTEM VERIFICATION")
    print("=" * 75)

    passed = 0
    total = 7

    with TestClient(app) as client:
        # Step 1: Health Diagnostic
        print("\n[Step 1/7] Probing System Health Endpoint (/api/health)...")
        res = client.get("/api/health")
        assert res.status_code == 200, f"Health check failed: {res.text}"
        data = res.json()
        print(f"  -> Health Status: {data['status'].upper()} (Database: {data['services']['database']})")
        passed += 1

        # Step 2: Camera Grid Registration
        print("\n[Step 2/7] Registering Surat Camera Grid Endpoints (/api/cameras)...")
        cameras = [
            {"camera_id": "cam01", "name": "Ring Road Junction", "latitude": 21.1852, "longitude": 72.8256, "rtsp_url": "rtsp://operator:pass@103.250.160.189:8554/stream/cam01", "zone_id": "zone-central"},
            {"camera_id": "cam02", "name": "Majura Gate", "latitude": 21.1784, "longitude": 72.8201, "rtsp_url": "rtsp://operator:pass@103.250.160.189:8554/stream/cam02", "zone_id": "zone-south"},
            {"camera_id": "cam03", "name": "Athwa Gate Circle", "latitude": 21.1712, "longitude": 72.8123, "rtsp_url": "rtsp://operator:pass@103.250.160.189:8554/stream/cam03", "zone_id": "zone-west"},
        ]
        for c in cameras:
            res = client.post("/api/cameras", json=c)
            assert res.status_code == 200
        cam_list = client.get("/api/cameras").json()
        assert len(cam_list) >= 3
        print(f"  -> Successfully registered {len(cam_list)} surveillance cameras.")
        passed += 1

        # Step 3: Watchlist Target Registration
        target_plate = "GJ05ST9999"
        print(f"\n[Step 3/7] Registering Watchlist Target [{target_plate}] (/api/watchlist)...")
        watch_res = client.post("/api/watchlist", json={
            "plate_number": target_plate,
            "severity": "HIGH",
            "reason": "Vehicle flagged for immediate interception",
            "added_by": "e2e-verifier"
        })
        assert watch_res.status_code == 200
        print(f"  -> Watchlist entry synchronized into hot cache: {watch_res.json()['plate_number']}")
        passed += 1

        # Step 4: Multi-Camera Sequential Transit Ingestion
        print(f"\n[Step 4/7] Ingesting Multi-Camera Transit Sightings (/api/ingest)...")
        transit_hops = [
            {"cam": "cam01", "pts": 101000, "conf": 0.95},
            {"cam": "cam02", "pts": 104000, "conf": 0.97},
            {"cam": "cam03", "pts": 107000, "conf": 0.98},
        ]
        for hop in transit_hops:
            ingest_res = client.post("/api/ingest", json={
                "camera_id": hop["cam"],
                "plate_number": target_plate,
                "confidence": hop["conf"],
                "vehicle_type": "car",
                "pts_ms": hop["pts"],
                "bbox": [100, 200, 300, 250]
            })
            assert ingest_res.status_code == 200
            print(f"  -> Sighting accepted at {hop['cam']} (PTS: {hop['pts']}ms)")
        passed += 1

        # Step 5: Route Reconstruction Verification
        print(f"\n[Step 5/7] Verifying Geospatial Path Reconstruction (/api/vehicle/{target_plate})...")
        route_res = client.get(f"/api/vehicle/{target_plate}")
        assert route_res.status_code == 200
        route_data = route_res.json()
        assert route_data["sighting_count"] == 3
        assert len(route_data["coordinates"]) == 3
        print(f"  -> Reconstructed Trajectory: {route_data['sighting_count']} hops across cameras: {[h['camera_id'] for h in route_data['camera_sequence']]}")
        passed += 1

        # Step 6: Threat Alert Verification
        print(f"\n[Step 6/7] Verifying LangGraph Alert Dispatch (/api/alerts/history)...")
        alerts_res = client.get("/api/alerts/history")
        assert alerts_res.status_code == 200
        alerts = alerts_res.json()
        target_alerts = [a for a in alerts if a["plate_number"] == target_plate]
        assert len(target_alerts) > 0, "No alerts recorded for watchlisted target"
        print(f"  -> Alert verified: [{target_alerts[0]['severity']}] {target_alerts[0]['message']}")
        passed += 1

        # Step 7: Criterion 01 Compliance CSV Report Export
        print(f"\n[Step 7/7] Verifying ANPR CSV Export (/api/export)...")
        export_res = client.get("/api/export")
        assert export_res.status_code == 200
        assert "text/csv" in export_res.headers["content-type"]
        csv_lines = export_res.text.strip().split("\n")
        assert len(csv_lines) >= 4  # Header + 3 sightings
        print(f"  -> Generated {len(csv_lines)} CSV records. Header: {csv_lines[0]}")
        passed += 1

    print("\n" + "=" * 75)
    print(f"[SUCCESS] VERIFICATION COMPLETE: {passed}/{total} INTEGRATION CHECKS PASSED!")
    print("=" * 75)
    return True

if __name__ == "__main__":
    success = run_end_to_end_verification()
    sys.exit(0 if success else 1)
