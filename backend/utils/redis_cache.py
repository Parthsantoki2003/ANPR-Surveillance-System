import logging
from typing import Set, Optional
try:
    import redis.asyncio as redis
except ImportError:
    redis = None

logger = logging.getLogger(__name__)

class RedisCache:
    def __init__(self, redis_url: str):
        self.redis_url = redis_url
        self.client: Optional[redis.Redis] = None
        self._fallback_memory: dict[str, set] = {}
        self.is_connected = False

    async def connect(self):
        """Establish async Redis connection with graceful in-memory fallback"""
        try:
            self.client = redis.from_url(
                self.redis_url,
                encoding="utf-8",
                decode_responses=True,
                socket_timeout=2.0
            )
            await self.client.ping()
            self.is_connected = True
            logger.info("✅ Redis connected successfully.")
        except Exception as e:
            logger.warning(f"⚠️ Redis connection failed ({e}). Operating in memory-fallback mode.")
            self.is_connected = False

    async def add_to_set(self, key: str, value: str) -> bool:
        """Add plate/item to set (O(1))"""
        val_clean = value.strip().upper()
        if self.is_connected and self.client:
            try:
                await self.client.sadd(key, val_clean)
                return True
            except Exception as e:
                logger.error(f"Redis sadd error: {e}")
        
        # Fallback
        if key not in self._fallback_memory:
            self._fallback_memory[key] = set()
        self._fallback_memory[key].add(val_clean)
        return True

    async def is_member(self, key: str, value: str) -> bool:
        """Check if plate/item exists in set (O(1))"""
        val_clean = value.strip().upper()
        if self.is_connected and self.client:
            try:
                return bool(await self.client.sismember(key, val_clean))
            except Exception as e:
                logger.error(f"Redis sismember error: {e}")

        # Fallback
        return val_clean in self._fallback_memory.get(key, set())

    async def remove_from_set(self, key: str, value: str) -> bool:
        """Remove plate/item from set"""
        val_clean = value.strip().upper()
        if self.is_connected and self.client:
            try:
                await self.client.srem(key, val_clean)
                return True
            except Exception as e:
                logger.error(f"Redis srem error: {e}")

        # Fallback
        if key in self._fallback_memory and val_clean in self._fallback_memory[key]:
            self._fallback_memory[key].remove(val_clean)
            return True
        return False

    async def get_all_watchlist(self, key: str = "watchlist") -> Set[str]:
        """Fetch all watched plates"""
        if self.is_connected and self.client:
            try:
                members = await self.client.smembers(key)
                return set(members)
            except Exception as e:
                logger.error(f"Redis smembers error: {e}")

        return set(self._fallback_memory.get(key, set()))

    async def ping(self) -> bool:
        """Health check probe"""
        if self.is_connected and self.client:
            try:
                return await self.client.ping()
            except Exception:
                return False
        return False

    async def close(self):
        """Close connection pool"""
        if self.client:
            if hasattr(self.client, "aclose"):
                await self.client.aclose()
            else:
                await self.client.close()
            logger.info("Redis client disconnected.")
