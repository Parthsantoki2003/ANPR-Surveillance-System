import os
import re
import logging
from typing import TypedDict, List, Optional, Dict, Any
from langgraph.graph import StateGraph, START, END

logger = logging.getLogger("sentinel.agents")

# Standard Indian License Plate Regex:
# e.g., MH01AB1234, GJ05CD5678, DL8C1234, KA03HA9000
INDIAN_PLATE_REGEX = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$")

class AgentState(TypedDict):
    event_id: str
    camera_id: str
    plate_number: Optional[str]
    confidence: float
    vehicle_type: str
    pts_ms: int
    is_valid_plate: bool
    is_watchlisted: bool
    watchlist_reason: Optional[str]
    route_coordinates: List[List[float]]
    sighting_count: int
    alert_severity: str
    alert_message: str
    final_decision: str
    messages: List[str]

# ==============================================================================
# SPECIALIST AGENT NODES
# ==============================================================================

async def plate_extraction_agent(state: AgentState) -> AgentState:
    """
    Agent 1: License Plate Validation & Text Sanitization
    Validates syntax against Indian vehicle registration rules,
    corrects optical confusion, and removes non-alphanumeric noise.
    """
    raw_plate = state.get("plate_number") or ""
    logger.info(f"🔍 [Agent:PlateExtraction] Validating plate: '{raw_plate}'")

    # Clean whitespace and punctuation
    cleaned = re.sub(r"[^A-Za-z0-9]", "", raw_plate).upper()

    # Apply optical OCR corrections for state prefix
    digit_to_letter = {"0": "G", "1": "I", "8": "B", "5": "S", "2": "Z", "4": "A"}
    if len(cleaned) >= 2:
        p0 = digit_to_letter.get(cleaned[0], cleaned[0]) if cleaned[0].isdigit() else cleaned[0]
        p1 = digit_to_letter.get(cleaned[1], cleaned[1]) if cleaned[1].isdigit() else cleaned[1]
        cleaned = p0 + p1 + cleaned[2:]

    # Validate plate against Indian standard pattern or length
    is_valid = bool(INDIAN_PLATE_REGEX.match(cleaned)) or (len(cleaned) in range(8, 12) and cleaned[:2].isalpha())

    # Primary LLM semantic fallback using Groq LPU (openai/gpt-oss-120b) or OpenAI
    groq_key = os.getenv("GROQ_API_KEY", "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").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not is_valid and len(cleaned) >= 5:
        if groq_key:
            try:
                import httpx
                async with httpx.AsyncClient(timeout=4.0) as client:
                    resp = await client.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers={"Authorization": f"Bearer {groq_key}"},
                        json={
                            "model": "openai/gpt-oss-120b",
                            "messages": [
                                {
                                    "role": "user",
                                    "content": (
                                        f"Normalize this noisy vehicle license plate to standard uppercase "
                                        f"alphanumeric format (Indian HSRP or 7-char UK/EU) or reply INVALID: {raw_plate}"
                                    ),
                                }
                            ],
                            "temperature": 0.0,
                            "max_tokens": 20,
                        },
                    )
                    if resp.status_code == 200:
                        llm_text = resp.json()["choices"][0]["message"]["content"].strip().upper()
                        if "INVALID" not in llm_text and len(llm_text) >= 6:
                            cleaned = re.sub(r"[^A-Za-z0-9]", "", llm_text)
                            is_valid = True
            except Exception as e:
                logger.debug(f"Groq LLM plate validation notice: {e}")
        elif openai_key:
            try:
                from langchain_openai import ChatOpenAI
                from langchain_core.messages import HumanMessage
                llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
                resp = await llm.ainvoke([
                    HumanMessage(content=f"Normalize this noisy Indian license plate to standard uppercase alphanumeric format or reply INVALID: {raw_plate}")
                ])
                llm_text = resp.content.strip().upper()
                if "INVALID" not in llm_text and len(llm_text) >= 8:
                    cleaned = re.sub(r"[^A-Za-z0-9]", "", llm_text)
                    is_valid = True
            except Exception as e:
                logger.debug(f"LLM plate validation notice: {e}")

    state["plate_number"] = cleaned if is_valid else raw_plate
    state["is_valid_plate"] = is_valid
    state["messages"].append(f"Plate extraction finished: '{state['plate_number']}' (valid={is_valid})")
    return state


async def watchlist_matching_agent(state: AgentState, redis_cache=None, db=None) -> AgentState:
    """
    Agent 2: Hot Watchlist Matcher
    Performs ultra-fast O(1) Redis set lookup to flag hot targets in <1ms.
    Falls back to PostgreSQL watchlist registry if Redis is unpopulated.
    """
    if not state.get("is_valid_plate") or not state.get("plate_number"):
        state["is_watchlisted"] = False
        return state

    plate = state["plate_number"]
    logger.info(f"🎯 [Agent:WatchlistMatcher] Checking watchlist status for: {plate}")

    is_hit = False
    reason = None
    severity = "HIGH"

    # 1. Primary: Redis O(1) SISMEMBER lookup
    if redis_cache:
        try:
            is_hit = await redis_cache.is_member("watchlist", plate)
        except Exception as e:
            logger.warning(f"Redis watchlist query error: {e}")

    # 2. Secondary: Database lookup for metadata and reason
    if db:
        try:
            entry = await db.is_plate_in_watchlist(plate)
            if entry:
                is_hit = True
                severity = entry.severity or "HIGH"
                reason = entry.reason or "Target on active surveillance watchlist"
        except Exception as e:
            logger.warning(f"Database watchlist query error: {e}")

    state["is_watchlisted"] = is_hit
    state["alert_severity"] = severity if is_hit else "LOW"
    state["watchlist_reason"] = reason

    status_str = f"WATCHLIST HIT ({severity}): {reason}" if is_hit else "No watchlist match"
    state["messages"].append(f"Watchlist matching complete: {status_str}")
    return state


async def vehicle_classification_agent(state: AgentState) -> AgentState:
    """
    Agent 3: Vehicle Classification & Profile Normalizer
    Standardizes vehicle types across surveillance classes:
    (car, truck, bus, motorcycle, van, auto).
    """
    raw_type = (state.get("vehicle_type") or "car").strip().lower()
    logger.info(f"🚙 [Agent:VehicleClassifier] Normalizing category: '{raw_type}'")

    category_map = {
        "sedan": "car", "suv": "car", "hatchback": "car", "vehicle": "car",
        "lorry": "truck", "semi": "truck", "dumper": "truck",
        "coach": "bus", "minibus": "bus",
        "bike": "motorcycle", "scooter": "motorcycle", "two-wheeler": "motorcycle",
        "tempo": "van", "pickup": "van",
        "rickshaw": "auto", "tuk-tuk": "auto", "three-wheeler": "auto"
    }

    normalized = category_map.get(raw_type, raw_type)
    if normalized not in ["car", "truck", "bus", "motorcycle", "van", "auto"]:
        normalized = "car"

    state["vehicle_type"] = normalized
    state["messages"].append(f"Vehicle classified as: '{normalized}'")
    return state


async def route_building_agent(state: AgentState, db=None) -> AgentState:
    """
    Agent 4: Route Reconstruction & PostGIS Path Tracing
    Retrieves previous sightings of the vehicle, assembles the multi-camera
    trajectory coordinates, and computes transit history.
    """
    plate = state.get("plate_number")
    if not plate:
        return state

    logger.info(f"🗺️ [Agent:RouteBuilder] Tracing camera transit history for: {plate}")

    coords = []
    sightings = 1

    if db:
        try:
            route_data = await db.get_vehicle_route(plate)
            if route_data:
                coords = route_data.coordinates or []
                sightings = route_data.sighting_count or len(coords)
        except Exception as e:
            logger.warning(f"Route query notice: {e}")

    state["route_coordinates"] = coords
    state["sighting_count"] = max(sightings, 1)
    state["messages"].append(f"Route traced: {len(coords)} coordinates across {sightings} sightings")
    return state


async def alert_generation_agent(state: AgentState, db=None, alert_queue=None) -> AgentState:
    """
    Agent 5: Threat Severity Scoring & Alert Dispatch
    Calculates multi-factor threat level and generates formatted alert narrative.
    Dispatches to real-time SSE stream for operator attention.
    """
    plate = state.get("plate_number", "UNKNOWN")
    camera_id = state.get("camera_id", "cam-unknown")
    vehicle_type = state.get("vehicle_type", "car")
    is_watchlisted = state.get("is_watchlisted", False)
    sightings = state.get("sighting_count", 1)
    reason = state.get("watchlist_reason") or "Standard traffic detection"

    # Multi-factor Severity Scoring
    if is_watchlisted:
        if sightings >= 3:
            severity = "CRITICAL"
        else:
            severity = state.get("alert_severity") or "HIGH"
        alert_msg = f"🚨 [{severity}] WATCHLIST TARGET {plate} ({vehicle_type}) intercepted at {camera_id}! Sightings: {sightings}. Reason: {reason}"
    else:
        severity = "LOW"
        alert_msg = f"ℹ️ Sighting recorded: {plate} ({vehicle_type}) at {camera_id}"

    state["alert_severity"] = severity
    state["alert_message"] = alert_msg
    state["final_decision"] = f"DISPATCH_{severity}"
    state["messages"].append(f"Alert generated with severity {severity}")

    # Record alert to database if watchlisted
    if is_watchlisted and db:
        try:
            from models.schemas import AlertCreate
            record = await db.create_alert(
                AlertCreate(
                    plate_number=plate,
                    camera_id=camera_id,
                    severity=severity,
                    message=alert_msg,
                )
            )

            # Broadcast to live SSE queue for React Dashboard
            if alert_queue:
                alert_dict = {
                    "id": str(record.id),
                    "plate_number": plate,
                    "camera_id": camera_id,
                    "severity": severity,
                    "message": alert_msg,
                    "created_at": record.created_at.isoformat(),
                    "vehicle_type": vehicle_type,
                    "sighting_count": sightings,
                }
                await alert_queue.put(alert_dict)
                logger.info(f"📢 Emitted live SSE alert to dashboard for {plate} [{severity}]")
        except Exception as e:
            logger.warning(f"Error persisting/broadcasting alert: {e}")

    return state

# ==============================================================================
# SUPERVISOR & CONDITIONAL ROUTING LOGIC
# ==============================================================================

def route_after_watchlist(state: AgentState) -> str:
    """Conditional router determining next specialist agent based on state"""
    if not state.get("is_valid_plate"):
        return "invalid_plate"
    if state.get("is_watchlisted"):
        return "process_watchlist_hit"
    return "process_normal_traffic"

def build_agent_graph(db=None, redis_cache=None, alert_queue=None):
    """
    Constructs and compiles the 5-agent LangGraph workflow.
    """
    workflow = StateGraph(AgentState)

    # Wrap nodes with injected dependencies
    async def _extract(s: AgentState):
        return await plate_extraction_agent(s)

    async def _match(s: AgentState):
        return await watchlist_matching_agent(s, redis_cache=redis_cache, db=db)

    async def _classify(s: AgentState):
        return await vehicle_classification_agent(s)

    async def _route(s: AgentState):
        return await route_building_agent(s, db=db)

    async def _alert(s: AgentState):
        return await alert_generation_agent(s, db=db, alert_queue=alert_queue)

    # Register Nodes
    workflow.add_node("plate_extraction", _extract)
    workflow.add_node("watchlist_matching", _match)
    workflow.add_node("vehicle_classification", _classify)
    workflow.add_node("route_building", _route)
    workflow.add_node("alert_generation", _alert)

    # Connect Edges
    workflow.add_edge(START, "plate_extraction")
    workflow.add_edge("plate_extraction", "watchlist_matching")

    # Conditional branching
    workflow.add_conditional_edges(
        "watchlist_matching",
        route_after_watchlist,
        {
            "invalid_plate": END,
            "process_watchlist_hit": "vehicle_classification",
            "process_normal_traffic": "route_building",
        }
    )

    workflow.add_edge("vehicle_classification", "route_building")
    workflow.add_edge("route_building", "alert_generation")
    workflow.add_edge("alert_generation", END)

    return workflow.compile()

# ==============================================================================
# MAIN ENTRYPOINT: AGENT SUPERVISOR
# ==============================================================================

async def agent_supervisor(
    event_id: str,
    camera_id: str,
    plate_number: str,
    pts_ms: int = 0,
    confidence: float = 0.0,
    vehicle_type: str = "car",
    db=None,
    redis_cache=None,
    alert_queue=None,
) -> Dict[str, Any]:
    """
    Main Supervisor entrypoint called asynchronously by /api/ingest.
    Executes the compiled 5-Agent LangGraph pipeline.
    """
    try:
        app_graph = build_agent_graph(db=db, redis_cache=redis_cache, alert_queue=alert_queue)

        initial_state: AgentState = {
            "event_id": event_id,
            "camera_id": camera_id,
            "plate_number": plate_number,
            "confidence": confidence,
            "vehicle_type": vehicle_type,
            "pts_ms": pts_ms,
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

        result = await app_graph.ainvoke(initial_state)
        logger.info(
            f"✅ [AgentSupervisor] Pipeline complete for '{result['plate_number']}' "
            f"-> Decision: {result.get('final_decision')}, Severity: {result.get('alert_severity')}"
        )
        return result

    except Exception as e:
        logger.error(f"❌ [AgentSupervisor] Critical workflow failure: {e}", exc_info=True)
        return {
            "plate_number": plate_number,
            "is_valid_plate": False,
            "is_watchlisted": False,
            "alert_severity": "LOW",
            "error": str(e)
        }
