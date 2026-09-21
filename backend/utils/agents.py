import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

async def agent_supervisor(
    event_id: str,
    camera_id: str,
    plate_number: str,
    pts_ms: int = 0,
    confidence: float = 0.0,
    vehicle_type: str = "car",
    db = None,
    redis_cache = None,
    alert_queue = None,
):
    """
    Initial Agent Supervisor Pipeline.
    Will be expanded into a full LangGraph 5-Agent workflow in Phase 4.
    """
    try:
        clean_plate = plate_number.strip().upper()
        logger.info(f"🤖 [AgentSupervisor] Analyzing plate: {clean_plate} from camera {camera_id}")

        is_watchlisted = False
        reason = "Detected in camera surveillance grid"
        severity = "LOW"

        # Check Redis hot cache or DB
        if redis_cache:
            is_watchlisted = await redis_cache.is_member("watchlist", clean_plate)

        if not is_watchlisted and db:
            entry = await db.is_plate_in_watchlist(clean_plate)
            if entry:
                is_watchlisted = True
                severity = entry.severity or "HIGH"
                reason = entry.reason or "Target on active watchlist"

        # If watchlisted, escalate severity to HIGH or configured severity
        if is_watchlisted:
            severity = severity if severity in ["HIGH", "CRITICAL"] else "HIGH"
            alert_msg = f"🚨 WATCHLIST HIT: Vehicle [{clean_plate}] ({vehicle_type}) sighted at {camera_id}! Reason: {reason}"
        else:
            alert_msg = f"ANPR sighting: Vehicle [{clean_plate}] ({vehicle_type}) at {camera_id}"

        # If watchlisted or high confidence, create alert and push to queue
        if is_watchlisted and db:
            from models.schemas import AlertCreate
            alert_record = await db.create_alert(
                AlertCreate(
                    plate_number=clean_plate,
                    camera_id=camera_id,
                    severity=severity,
                    message=alert_msg,
                )
            )

            if alert_queue:
                alert_dict = {
                    "id": str(alert_record.id),
                    "plate_number": clean_plate,
                    "camera_id": camera_id,
                    "severity": severity,
                    "message": alert_msg,
                    "created_at": alert_record.created_at.isoformat(),
                    "vehicle_type": vehicle_type,
                }
                await alert_queue.put(alert_dict)

        return {
            "plate_number": clean_plate,
            "is_watchlisted": is_watchlisted,
            "severity": severity,
            "message": alert_msg,
        }

    except Exception as e:
        logger.error(f"❌ [AgentSupervisor] Error processing event {event_id}: {e}", exc_info=True)
        return None
