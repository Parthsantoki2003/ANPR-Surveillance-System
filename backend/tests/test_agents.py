import pytest
import os
import sys
from pathlib import Path

# Ensure backend directory is on sys.path
backend_dir = str(Path(__file__).resolve().parent.parent)
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from utils.agents import (
    plate_extraction_agent,
    watchlist_matching_agent,
    vehicle_classification_agent,
    route_building_agent,
    alert_generation_agent,
    build_agent_graph,
    agent_supervisor,
    AgentState,
)

@pytest.mark.asyncio
async def test_agent1_plate_extraction_valid():
    state: AgentState = {
        "event_id": "evt-1",
        "camera_id": "cam01",
        "plate_number": "gj-05-cd-1234",
        "confidence": 0.95,
        "vehicle_type": "car",
        "pts_ms": 1000,
        "is_valid_plate": False,
        "is_watchlisted": False,
        "watchlist_reason": None,
        "route_coordinates": [],
        "sighting_count": 1,
        "alert_severity": "LOW",
        "alert_message": "",
        "final_decision": "",
        "messages": [],
    }
    result = await plate_extraction_agent(state)
    assert result["is_valid_plate"] is True
    assert result["plate_number"] == "GJ05CD1234"

@pytest.mark.asyncio
async def test_agent1_plate_extraction_invalid():
    state: AgentState = {
        "event_id": "evt-2",
        "camera_id": "cam01",
        "plate_number": "xyz",
        "confidence": 0.3,
        "vehicle_type": "car",
        "pts_ms": 1000,
        "is_valid_plate": False,
        "is_watchlisted": False,
        "watchlist_reason": None,
        "route_coordinates": [],
        "sighting_count": 1,
        "alert_severity": "LOW",
        "alert_message": "",
        "final_decision": "",
        "messages": [],
    }
    result = await plate_extraction_agent(state)
    assert result["is_valid_plate"] is False

@pytest.mark.asyncio
async def test_agent2_watchlist_matching():
    class MockRedis:
        async def is_member(self, key, plate):
            return plate == "GJ05CD1234"

    state: AgentState = {
        "event_id": "evt-3",
        "camera_id": "cam01",
        "plate_number": "GJ05CD1234",
        "confidence": 0.95,
        "vehicle_type": "car",
        "pts_ms": 1000,
        "is_valid_plate": True,
        "is_watchlisted": False,
        "watchlist_reason": None,
        "route_coordinates": [],
        "sighting_count": 1,
        "alert_severity": "LOW",
        "alert_message": "",
        "final_decision": "",
        "messages": [],
    }
    result = await watchlist_matching_agent(state, redis_cache=MockRedis())
    assert result["is_watchlisted"] is True

@pytest.mark.asyncio
async def test_agent3_vehicle_classification():
    state: AgentState = {
        "event_id": "evt-4",
        "camera_id": "cam01",
        "plate_number": "MH01AB1234",
        "confidence": 0.9,
        "vehicle_type": "sedan",
        "pts_ms": 1000,
        "is_valid_plate": True,
        "is_watchlisted": False,
        "watchlist_reason": None,
        "route_coordinates": [],
        "sighting_count": 1,
        "alert_severity": "LOW",
        "alert_message": "",
        "final_decision": "",
        "messages": [],
    }
    result = await vehicle_classification_agent(state)
    assert result["vehicle_type"] == "car"

@pytest.mark.asyncio
async def test_agent5_alert_generation_severity():
    # Test high severity when watchlisted
    state: AgentState = {
        "event_id": "evt-5",
        "camera_id": "cam01",
        "plate_number": "GJ05CD1234",
        "confidence": 0.95,
        "vehicle_type": "car",
        "pts_ms": 1000,
        "is_valid_plate": True,
        "is_watchlisted": True,
        "watchlist_reason": "Stolen vehicle",
        "route_coordinates": [[21.17, 72.83], [21.18, 72.84], [21.19, 72.85]],
        "sighting_count": 3,
        "alert_severity": "HIGH",
        "alert_message": "",
        "final_decision": "",
        "messages": [],
    }
    result = await alert_generation_agent(state)
    # With 3 sightings and watchlist hit, severity escalates to CRITICAL
    assert result["alert_severity"] == "CRITICAL"
    assert "WATCHLIST TARGET" in result["alert_message"]

@pytest.mark.asyncio
async def test_full_langgraph_supervisor_workflow():
    class MockRedis:
        async def is_member(self, key, plate):
            return plate == "GJ05ST9999"

    # Run supervisor on watchlisted vehicle
    result = await agent_supervisor(
        event_id="test-e2e-001",
        camera_id="cam01",
        plate_number="GJ05ST9999",
        pts_ms=105000,
        confidence=0.97,
        vehicle_type="sedan",
        redis_cache=MockRedis()
    )

    assert result["is_valid_plate"] is True
    assert result["is_watchlisted"] is True
    assert result["vehicle_type"] == "car"
    assert result["alert_severity"] in ["HIGH", "CRITICAL"]
    assert "DISPATCH_" in result["final_decision"]
