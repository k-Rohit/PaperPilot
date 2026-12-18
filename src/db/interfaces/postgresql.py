import logging
from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import Session, sessionmaker

from src.db.interfaces.base import BaseDatabase

logger = logging.getLogger(__name__)


Base = declarative_base()


class PostgreSQLDatabase(BaseDatabase):
    """PostgreSQL database implementation."""

    def __init__(self, database_url: str, echo_sql: bool = False, pool_size: int = 5, max_overflow: int = 0):
        """
        :param database_url: SQLAlchemy connection URL. No default on purpose — a
                             missing URL should fail loudly here, not silently connect
                             somewhere unintended.
        :param echo_sql:     Log every statement SQLAlchemy emits.
        :param pool_size:    Connections held open. Kept small for Supabase's pooler.
        :param max_overflow: Extra connections allowed beyond pool_size.
        """
        self.database_url = database_url
        self.echo_sql = echo_sql
        self.pool_size = pool_size
        self.max_overflow = max_overflow
        self.engine: Engine | None = None
        self.session_factory: sessionmaker | None = None

    def startup(self) -> None:
        """Initialize the database connection."""
        try:
            # Log the host only — the URL carries the Supabase password.
            logger.info(
                f"Attempting to connect to PostgreSQL at: {self.database_url.split('@')[1] if '@' in self.database_url else 'localhost'}"
            )

            self.engine = create_engine(
                self.database_url,
                echo=self.echo_sql,
                pool_size=self.pool_size,
                max_overflow=self.max_overflow,
                pool_pre_ping=True,  # Verify connections before use
            )

            self.session_factory = sessionmaker(bind=self.engine, expire_on_commit=False)

            # Test the connection
            assert self.engine is not None
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
                logger.info("Database connection test successful")

            # Check which tables exist before creating
            inspector = inspect(self.engine)
            existing_tables = inspector.get_table_names()

            # Create tables if they don't exist (idempotent operation)
            Base.metadata.create_all(bind=self.engine)

            # Check if any new tables were created
            updated_tables = inspector.get_table_names()
            new_tables = set(updated_tables) - set(existing_tables)

            if new_tables:
                logger.info(f"Created new tables: {', '.join(new_tables)}")
            else:
                logger.info("All tables already exist - no new tables created")

            logger.info("PostgreSQL database initialized successfully")
            assert self.engine is not None
            logger.info(f"Database: {self.engine.url.database}")
            logger.info(f"Total tables: {', '.join(updated_tables) if updated_tables else 'None'}")
            logger.info("Database connection established")

        except Exception as e:
            logger.error(f"Failed to initialize PostgreSQL database: {e}")
            raise

    def teardown(self) -> None:
        """Close the database connection."""
        if self.engine:
            self.engine.dispose()
            logger.info("PostgreSQL database connections closed")

    @contextmanager
    def get_session(self) -> Generator[Session, None, None]:
        """Get a database session."""
        if not self.session_factory:
            raise RuntimeError("Database not initialized. Call startup() first.")

        session = self.session_factory()
        try:
            yield session
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
