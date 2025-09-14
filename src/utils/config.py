"""
Configuration Management Module
Handles loading and validation of application configuration
"""

import os
import yaml
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from pathlib import Path

@dataclass
class APIConfig:
    """API configuration"""
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    cors_origins: list = field(default_factory=list)
    rate_limit: Dict[str, int] = field(default_factory=dict)

@dataclass
class DatabaseConfig:
    """Database configuration"""
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_username: str = "postgres"
    postgres_password: str = ""
    postgres_database: str = "credit_scoring_db"
    
    mongodb_host: str = "localhost"
    mongodb_port: int = 27017
    mongodb_username: str = ""
    mongodb_password: str = ""
    mongodb_database: str = "credit_scoring_mongo"
    
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_database: int = 0
    redis_password: str = ""

@dataclass
class SecurityConfig:
    """Security configuration"""
    secret_key: str = ""
    jwt_algorithm: str = "HS256"
    jwt_expiration_minutes: int = 60
    encryption_key: str = ""
    password_hash_rounds: int = 12

@dataclass
class ModelConfig:
    """Model configuration"""
    default_model: str = "xgboost"
    model_path: str = "/app/data/models/"
    feature_store_path: str = "/app/data/features/"
    prediction_threshold: float = 0.5
    explanation_method: str = "shap"
    xgboost_params: Dict[str, Any] = field(default_factory=dict)
    lightgbm_params: Dict[str, Any] = field(default_factory=dict)

@dataclass
class AppConfig:
    """Main application configuration"""
    api: APIConfig = field(default_factory=APIConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

class ConfigManager:
    """Configuration manager"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or self._find_config_file()
        self._config_data = {}
        self.load_config()
    
    def _find_config_file(self) -> str:
        """Find configuration file"""
        possible_paths = [
            "config/config.yaml",
            "../config/config.yaml",
            "../../config/config.yaml",
            "/app/config/config.yaml"
        ]
        
        for path in possible_paths:
            if Path(path).exists():
                return path
        
        # Return default path if none found
        return "config/config.yaml"
    
    def load_config(self):
        """Load configuration from YAML file"""
        try:
            if Path(self.config_path).exists():
                with open(self.config_path, 'r') as f:
                    self._config_data = yaml.safe_load(f)
                    
                # Substitute environment variables
                self._substitute_env_vars(self._config_data)
            else:
                print(f"Warning: Config file {self.config_path} not found. Using defaults.")
                self._config_data = {}
                
        except Exception as e:
            print(f"Error loading config: {e}. Using defaults.")
            self._config_data = {}
    
    def _substitute_env_vars(self, data: Any):
        """Recursively substitute environment variables"""
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
                    env_var = value[2:-1]
                    data[key] = os.getenv(env_var, value)
                elif isinstance(value, (dict, list)):
                    self._substitute_env_vars(value)
        elif isinstance(data, list):
            for item in data:
                self._substitute_env_vars(item)
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by key"""
        keys = key.split('.')
        value = self._config_data
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def to_app_config(self) -> AppConfig:
        """Convert to structured configuration"""
        return AppConfig(
            api=APIConfig(
                host=self.get('api.host', 'localhost'),
                port=self.get('api.port', 8000),
                workers=self.get('api.workers', 4),
                cors_origins=self.get('api.cors_origins', []),
                rate_limit=self.get('api.rate_limit', {})
            ),
            database=DatabaseConfig(
                postgres_host=self.get('database.postgres_host', 'localhost'),
                postgres_port=self.get('database.postgres_port', 5432),
                postgres_username=self.get('database.postgres_username', 'postgres'),
                postgres_password=self.get('database.postgres_password', ''),
                postgres_database=self.get('database.postgres_database', 'credit_scoring_db'),
                mongodb_host=self.get('database.mongodb_host', 'localhost'),
                mongodb_port=self.get('database.mongodb_port', 27017),
                mongodb_username=self.get('database.mongodb_username', ''),
                mongodb_password=self.get('database.mongodb_password', ''),
                mongodb_database=self.get('database.mongodb_database', 'credit_scoring_mongo'),
                redis_host=self.get('database.redis_host', 'localhost'),
                redis_port=self.get('database.redis_port', 6379),
                redis_database=self.get('database.redis_database', 0),
                redis_password=self.get('database.redis_password', '')
            ),
            security=SecurityConfig(
                secret_key=self.get('security.secret_key', 'change-me-in-production'),
                jwt_algorithm=self.get('security.jwt_algorithm', 'HS256'),
                jwt_expiration_minutes=self.get('security.jwt_expiration_minutes', 60),
                encryption_key=self.get('security.encryption_key', 'change-me-in-production'),
                password_hash_rounds=self.get('security.password_hash_rounds', 12)
            ),
            model=ModelConfig(
                default_model=self.get('model.default_model', 'xgboost'),
                model_path=self.get('model.model_path', '/app/data/models/'),
                feature_store_path=self.get('model.feature_store_path', '/app/data/features/'),
                prediction_threshold=self.get('model.prediction_threshold', 0.5),
                explanation_method=self.get('model.explanation_method', 'shap'),
                xgboost_params=self.get('model.xgboost_params', {}),
                lightgbm_params=self.get('model.lightgbm_params', {})
            )
        )

# Global configuration instance
config_manager = ConfigManager()
config = config_manager.to_app_config()
