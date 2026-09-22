import json
import logging
import asyncio
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

class KafkaProducer:
    def __init__(self, bootstrap_servers: str):
        self.bootstrap_servers = [s.strip() for s in bootstrap_servers.split(",") if s.strip()]
        self.producer = None
        self.is_connected = False
        self._buffered_events = []

    async def start(self):
        """Initialize Kafka connection with non-blocking fallback"""
        try:
            from kafka import KafkaProducer as _KafkaProducer
            # Running in executor to prevent event loop blocking on initial handshake
            loop = asyncio.get_event_loop()
            def _connect():
                return _KafkaProducer(
                    bootstrap_servers=self.bootstrap_servers,
                    value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                    acks="all",
                    retries=1,
                    request_timeout_ms=1500,
                    api_version_auto_timeout_ms=1500,
                    max_block_ms=1500,
                )
            self.producer = await asyncio.wait_for(loop.run_in_executor(None, _connect), timeout=2.0)
            self.is_connected = True
            logger.info(f"✅ Kafka producer connected to {self.bootstrap_servers}")
        except Exception as e:
            logger.warning(f"⚠️ Kafka producer unavailable ({e}). Using local in-memory event buffer.")
            self.is_connected = False

    async def publish(self, topic: str, value: Dict[str, Any]) -> bool:
        """Publish ANPR event to Kafka topic or in-memory fallback"""
        if self.is_connected and self.producer:
            try:
                loop = asyncio.get_event_loop()
                future = self.producer.send(topic, value=value)
                # Wait briefly for metadata in executor
                await loop.run_in_executor(None, lambda: future.get(timeout=3))
                logger.debug(f"Event published to Kafka [{topic}]")
                return True
            except Exception as e:
                logger.error(f"Kafka publish error: {e}")
                self.is_connected = False

        # In-memory buffer fallback
        self._buffered_events.append({"topic": topic, "value": value})
        if len(self._buffered_events) > 1000:
            self._buffered_events.pop(0)
        return True

    def is_healthy(self) -> bool:
        return self.is_connected

    async def close(self):
        """Flush and close producer"""
        if self.producer:
            try:
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(None, self.producer.flush)
                await loop.run_in_executor(None, self.producer.close)
                logger.info("Kafka producer closed.")
            except Exception as e:
                logger.warning(f"Error closing Kafka producer: {e}")
