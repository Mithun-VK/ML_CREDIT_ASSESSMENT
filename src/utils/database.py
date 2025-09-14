"""
Database Connection and Management Module
Handles PostgreSQL, MongoDB, and Redis connections with connection pooling
"""

import os
from typing import Optional, Dict, Any
from contextlib import contextmanager
from datetime import datetime
import json

# SQLAlchemy imports
import sqlalchemy as sa
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Boolean, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import QueuePool

# MongoDB
from pymongo import MongoClient

# Redis
import redis
from redis.connection import ConnectionPool

# Internal utilities
from utils.logging_config import get_logger
from utils.config import config

logger = get_logger(__name__)

Base = sa.orm.declarative_base()

# Database Models

class GSTProfile(Base):
    __tablename__ = 'gst_profiles'
    id = Column(Integer, primary_key=True)
    gstin = Column(String(15), unique=True, nullable=False, index=True)
    legal_name = Column(String(255), nullable=False)
    trade_name = Column(String(255))
    registration_date = Column(DateTime)
    business_nature = Column(String(100))
    aggregate_turnover = Column(Float)
    state_code = Column(String(2))
    status = Column(String(20))
    compliance_score = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

class UPITransaction(Base):
    __tablename__ = 'upi_transactions'
    id = Column(Integer, primary_key=True)
    transaction_id = Column(String(50), unique=True, nullable=False, index=True)
    user_id = Column(String(100), nullable=False, index=True)
    amount = Column(Float, nullable=False)
    timestamp = Column(DateTime, nullable=False, index=True)
    transaction_type = Column(String(30))
    merchant_id = Column(String(100))
    merchant_category = Column(String(20))
    status = Column(String(20))
    failure_reason = Column(String(255))
    is_recurring = Column(Boolean, default=False)
    location = Column(String(100))
    created_at = Column(DateTime, default=datetime.utcnow)

class CreditScore(Base):
    __tablename__ = 'credit_scores'
    id = Column(Integer, primary_key=True)
    applicant_id = Column(String(100), nullable=False, index=True)
    credit_score = Column(Integer, nullable=False)
    default_probability = Column(Float, nullable=False)
    risk_category = Column(String(20))
    recommendation = Column(String(20))
    confidence = Column(Float)
    model_version = Column(String(50))
    feature_importance = Column(JSON)
    shap_values = Column(JSON)
    data_sources_used = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)


# PostgreSQL Manager

class PostgreSQLManager:
    def __init__(self):
        self.engine = None
        self.SessionLocal = None
        self._initialize_engine()

    def _initialize_engine(self):
        try:
            db = config.database
            url = f"postgresql://{db.postgres_username}:{db.postgres_password}@{db.postgres_host}:{db.postgres_port}/{db.postgres_database}"

            self.engine = create_engine(
                url,
                poolclass=QueuePool,
                pool_size=10,
                max_overflow=20,
                pool_pre_ping=True,
                pool_recycle=3600,
                echo=False,
            )
            self.SessionLocal = sessionmaker(bind=self.engine, autocommit=False, autoflush=False)
            logger.info("PostgreSQL engine initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize PostgreSQL engine: {e}")
            raise

    def create_tables(self):
        try:
            Base.metadata.create_all(bind=self.engine)
            logger.info("Database tables created successfully")
        except Exception as e:
            logger.error(f"Failed to create tables: {e}")
            raise

    @contextmanager
    def get_db_session(self):
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception as e:
            session.rollback()
            logger.error(f"Database session error: {e}")
            raise
        finally:
            session.close()

# MongoDB Manager

class MongoDBManager:
    def __init__(self):
        self.client = None
        self.database = None
        self._initialize_client()

    def _initialize_client(self):
        try:
            db = config.database
            if db.mongodb_username and db.mongodb_password:
                url = f"mongodb://{db.mongodb_username}:{db.mongodb_password}@{db.mongodb_host}:{db.mongodb_port}/{db.mongodb_database}"
            else:
                url = f"mongodb://{db.mongodb_host}:{db.mongodb_port}/{db.mongodb_database}"

            self.client = MongoClient(url)
            self.database = self.client[db.mongodb_database]

            self.client.admin.command("ping")
            logger.info("MongoDB client initialized successfully without authentication")
        except Exception as e:
            logger.error(f"Failed to initialize MongoDB client: {e}")
            raise

    def get_collection(self, collection_name: str):
        return self.database[collection_name]

# Redis Manager

class RedisManager:
    def __init__(self):
        self.connection_pool = None
        self.redis_client = None
        self._initialize_client()

    def _initialize_client(self):
        try:
            db = config.database
            url = f"redis://{db.redis_host}:{db.redis_port}/{db.redis_database}"

            self.connection_pool = ConnectionPool.from_url(
                url,
                max_connections=20,
                retry_on_timeout=True,
                socket_keepalive=True,
            )
            self.redis_client = redis.Redis(
                connection_pool=self.connection_pool,
                decode_responses=True,
            )

            self.redis_client.ping()
            logger.info("Redis client initialized successfully without authentication")

        except Exception as e:
            logger.error(f"Failed to initialize Redis client: {e}")
            raise

    def get_client(self):
        return self.redis_client

    def set_cache(self, key: str, value: Any, expiry: int = 3600) -> bool:
        try:
            if isinstance(value, (dict, list)):
                value = json.dumps(value, default=str)
            elif not isinstance(value, str):
                value = str(value)
            return self.redis_client.setex(key, expiry, value)
        except Exception as e:
            logger.error(f"Failed to set cache for key {key}: {e}")
            return False

    def get_cache(self, key: str) -> Optional[Any]:
        try:
            value = self.redis_client.get(key)
            if value:
                try:
                    return json.loads(value)
                except json.JSONDecodeError:
                    return value
            return None
        except Exception as e:
            logger.error(f"Failed to get cache for key {key}: {e}")
            return None

# Instances

postgresql_manager = PostgreSQLManager()
mongodb_manager = MongoDBManager()
redis_manager = RedisManager()

# Convenience functions

def get_db_session():
    return postgresql_manager.get_db_session()

def get_mongo_collection(collection_name: str):
    return mongodb_manager.get_collection(collection_name)

def get_redis_client():
    return redis_manager.get_client()

# Health check function

def health_check_databases() -> dict:
    """
    Check health of all configured databases.
    Returns dict with status for postgres, mongodb, and redis.
    """
    health = {"postgres": False, "mongodb": False, "redis": False}

    # PostgreSQL check
    try:
        with get_db_session() as session:
            session.execute("SELECT 1")
        health["postgres"] = True
    except Exception:
        pass

    # MongoDB check
    try:
        mongodb_manager.client.admin.command("ping")
        health["mongodb"] = True
    except Exception:
        pass

    # Redis check
    try:
        redis_manager.get_client().ping()
        health["redis"] = True
    except Exception:
        pass

    return health

# Database Initialization method

def initialize_database():
    """
    Initialize the database, creating all necessary tables.
    """
    try:
        postgresql_manager.create_tables()
        logger.info("Database initialization completed.")
    except Exception as e:
        logger.error(f"Database initialization failed: {e}")
        raise
