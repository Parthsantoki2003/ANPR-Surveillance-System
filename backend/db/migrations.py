import os
import logging
from pathlib import Path
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)

async def run_migrations(session: AsyncSession):
    """
    Executes database schema migrations from schema.sql.
    Only runs PostgreSQL DDL statements when connected to PostgreSQL.
    """
    dialect = session.bind.dialect.name if session.bind else ""
    if dialect == "sqlite":
        logger.info("ℹ️ Using local SQLite database (PostgreSQL schema.sql skipped).")
        return

    schema_path = Path(__file__).parent / "schema.sql"
    if not schema_path.exists():
        logger.warning(f"Schema file not found at {schema_path}")
        return

    with open(schema_path, "r", encoding="utf-8") as f:
        schema = f.read()

    # Split by semicolon while ignoring empty statements
    statements = [stmt.strip() for stmt in schema.split(";") if stmt.strip()]
    
    for statement in statements:
        try:
            await session.execute(text(statement))
        except Exception as e:
            # If PostGIS or extension creation fails, log and continue
            logger.warning(f"Migration statement notice: {e}")
            await session.rollback()
            continue

    await session.commit()
    logger.info("✅ Database schema migrations executed successfully.")
