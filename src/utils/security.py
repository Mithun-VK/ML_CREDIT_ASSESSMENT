"""
Security and Authentication Module
Handles JWT tokens, data encryption, and security utilities
"""

import os
import hashlib
import secrets
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, Union
import jwt
from passlib.context import CryptContext
from passlib.hash import bcrypt
from cryptography.fernet import Fernet
import base64
import re
from functools import wraps

from utils.logging_config import get_logger
from utils.config import config

logger = get_logger(__name__)

# Password hashing context
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# JWT Configuration
SECRET_KEY = config.security.secret_key
ALGORITHM = config.security.jwt_algorithm
ACCESS_TOKEN_EXPIRE_MINUTES = config.security.jwt_expiration_minutes

# Encryption key for sensitive data - Fixed implementation
try:
    ENCRYPTION_KEY = config.security.encryption_key
    if isinstance(ENCRYPTION_KEY, str):
        ENCRYPTION_KEY = ENCRYPTION_KEY.encode()
except AttributeError:
    logger.warning("No encryption key found in config, generating temporary key")
    ENCRYPTION_KEY = Fernet.generate_key()

class SecurityManager:
    """Centralized security management"""
    
    def __init__(self):
        # Fixed Fernet key initialization
        try:
            if isinstance(ENCRYPTION_KEY, str) and len(ENCRYPTION_KEY) == 44:
                # It's already a proper Fernet key
                self.fernet = Fernet(ENCRYPTION_KEY.encode() if isinstance(ENCRYPTION_KEY, str) else ENCRYPTION_KEY)
            elif len(ENCRYPTION_KEY) >= 32:
                # Convert to proper Fernet key
                self.fernet = Fernet(base64.urlsafe_b64encode(ENCRYPTION_KEY[:32]))
            else:
                # Generate a new key for development
                logger.warning("Invalid encryption key, generating new key for this session")
                self.fernet = Fernet(Fernet.generate_key())
        except Exception as e:
            logger.error(f"Error initializing encryption: {e}")
            # Fallback: generate a new key
            self.fernet = Fernet(Fernet.generate_key())
            
        self.pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
    
    # Password Management
    def hash_password(self, password: str) -> str:
        """Hash a password"""
        return self.pwd_context.hash(password)
    
    def verify_password(self, plain_password: str, hashed_password: str) -> bool:
        """Verify a password against its hash"""
        return self.pwd_context.verify(plain_password, hashed_password)
    
    def validate_password_strength(self, password: str) -> Dict[str, Any]:
        """Validate password strength"""
        result = {
            "is_valid": True,
            "errors": [],
            "score": 0
        }
        
        # Length check
        if len(password) < 8:
            result["errors"].append("Password must be at least 8 characters long")
            result["is_valid"] = False
        else:
            result["score"] += 1
        
        # Uppercase check
        if not re.search(r"[A-Z]", password):
            result["errors"].append("Password must contain at least one uppercase letter")
            result["is_valid"] = False
        else:
            result["score"] += 1
        
        # Lowercase check
        if not re.search(r"[a-z]", password):
            result["errors"].append("Password must contain at least one lowercase letter")
            result["is_valid"] = False
        else:
            result["score"] += 1
        
        # Number check
        if not re.search(r"\d", password):
            result["errors"].append("Password must contain at least one number")
            result["is_valid"] = False
        else:
            result["score"] += 1
        
        # Special character check
        if not re.search(r"[!@#$%^&*(),.?\":{}|<>]", password):
            result["errors"].append("Password must contain at least one special character")
            result["is_valid"] = False
        else:
            result["score"] += 1
        
        return result
    
    # JWT Token Management
    def create_access_token(self, data: dict, expires_delta: Optional[timedelta] = None) -> str:
        """Create JWT access token"""
        to_encode = data.copy()
        
        if expires_delta:
            expire = datetime.utcnow() + expires_delta
        else:
            expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
        
        to_encode.update({"exp": expire, "iat": datetime.utcnow()})
        
        encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
        return encoded_jwt
    
    def verify_token(self, token: str) -> Dict[str, Any]:
        """Verify and decode JWT token"""
        try:
            payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
            
            # Check if token is expired
            exp = payload.get("exp")
            if exp and datetime.fromtimestamp(exp) < datetime.utcnow():
                raise jwt.ExpiredSignatureError("Token has expired")
            
            return payload
            
        except jwt.ExpiredSignatureError:
            logger.warning("Token expired")
            raise
        except jwt.InvalidTokenError:
            logger.warning("Invalid token")
            raise
    
    # Data Encryption
    def encrypt_data(self, data: Union[str, bytes]) -> str:
        """Encrypt sensitive data"""
        if isinstance(data, str):
            data = data.encode()
        
        encrypted = self.fernet.encrypt(data)
        return base64.urlsafe_b64encode(encrypted).decode()
    
    def decrypt_data(self, encrypted_data: str) -> str:
        """Decrypt sensitive data"""
        try:
            encrypted_bytes = base64.urlsafe_b64decode(encrypted_data.encode())
            decrypted = self.fernet.decrypt(encrypted_bytes)
            return decrypted.decode()
        except Exception as e:
            logger.error(f"Decryption failed: {e}")
            raise

# Global security manager instance
security_manager = SecurityManager()

def hash_password(password: str) -> str:
    """Hash password - convenience function"""
    return security_manager.hash_password(password)

def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify password - convenience function"""
    return security_manager.verify_password(plain_password, hashed_password)

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Create access token - convenience function"""
    return security_manager.create_access_token(data, expires_delta)

def verify_token(token: str) -> Dict[str, Any]:
    """Verify token - convenience function"""
    return security_manager.verify_token(token)

def encrypt_sensitive_data(data: Union[str, bytes]) -> str:
    """Encrypt sensitive data - convenience function"""
    return security_manager.encrypt_data(data)

def decrypt_sensitive_data(encrypted_data: str) -> str:
    """Decrypt sensitive data - convenience function"""
    return security_manager.decrypt_data(encrypted_data)
