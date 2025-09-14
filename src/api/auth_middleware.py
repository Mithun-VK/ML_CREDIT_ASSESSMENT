"""
Authentication Middleware for FastAPI
Handles JWT authentication, user permissions, and security
"""

import jwt
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List, Callable
from fastapi import HTTPException, Request, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from enum import Enum
import json

from utils.logging_config import get_logger, set_correlation_id
from utils.security import security_manager
from utils.database import get_redis_client

logger = get_logger(__name__)


class UserRole(Enum):
    """User roles for authorization"""
    ADMIN = "admin"
    ANALYST = "analyst"
    VIEWER = "viewer"
    API_CLIENT = "api_client"


class Permission(Enum):
    """System permissions"""
    READ_CREDIT_SCORES = "read_credit_scores"
    WRITE_CREDIT_SCORES = "write_credit_scores"
    READ_MODELS = "read_models"
    WRITE_MODELS = "write_models"
    READ_DATA = "read_data"
    WRITE_DATA = "write_data"
    ADMIN_ACCESS = "admin_access"
    BATCH_PROCESS = "batch_process"


# Role-Permission mapping
ROLE_PERMISSIONS = {
    UserRole.ADMIN: [
        Permission.READ_CREDIT_SCORES,
        Permission.WRITE_CREDIT_SCORES,
        Permission.READ_MODELS,
        Permission.WRITE_MODELS,
        Permission.READ_DATA,
        Permission.WRITE_DATA,
        Permission.ADMIN_ACCESS,
        Permission.BATCH_PROCESS
    ],
    UserRole.ANALYST: [
        Permission.READ_CREDIT_SCORES,
        Permission.WRITE_CREDIT_SCORES,
        Permission.READ_MODELS,
        Permission.READ_DATA,
        Permission.BATCH_PROCESS
    ],
    UserRole.VIEWER: [
        Permission.READ_CREDIT_SCORES,
        Permission.READ_MODELS,
        Permission.READ_DATA
    ],
    UserRole.API_CLIENT: [
        Permission.READ_CREDIT_SCORES,
        Permission.WRITE_CREDIT_SCORES,
        Permission.READ_DATA
    ]
}


class AuthUser:
    """Authenticated user representation"""
    
    def __init__(self, user_id: str, username: str, role: UserRole, 
                 permissions: List[Permission], metadata: Dict[str, Any] = None):
        self.user_id = user_id
        self.username = username
        self.role = role
        self.permissions = permissions
        self.metadata = metadata or {}
        self.authenticated_at = datetime.utcnow()
    
    def has_permission(self, permission: Permission) -> bool:
        """Check if user has specific permission"""
        return permission in self.permissions
    
    def has_any_permission(self, permissions: List[Permission]) -> bool:
        """Check if user has any of the specified permissions"""
        return any(perm in self.permissions for perm in permissions)
    
    def has_all_permissions(self, permissions: List[Permission]) -> bool:
        """Check if user has all specified permissions"""
        return all(perm in self.permissions for perm in permissions)


class AuthenticationManager:
    """Manages authentication and authorization"""
    
    def __init__(self):
        self.security = security_manager
        try:
            self.redis_client = get_redis_client()
        except Exception:
            self.redis_client = None
            logger.warning("Redis client not available for session management")
        
        self.token_blacklist_prefix = "blacklisted_token:"
        self.user_session_prefix = "user_session:"
    
    async def authenticate_token(self, token: str, request: Request = None) -> AuthUser:
        """Authenticate JWT token and return user"""
        try:
            # Check if token is blacklisted
            if self._is_token_blacklisted(token):
                raise HTTPException(status_code=401, detail="Token has been revoked")
            
            # Verify and decode token
            payload = self.security.verify_token(token)
            
            # Extract user information
            user_id = payload.get("sub")
            username = payload.get("username")
            role_str = payload.get("role")
            
            if not all([user_id, username, role_str]):
                raise HTTPException(status_code=401, detail="Invalid token payload")
            
            # Convert role string to enum
            try:
                role = UserRole(role_str)
            except ValueError:
                raise HTTPException(status_code=401, detail=f"Invalid role: {role_str}")
            
            # Get permissions for role
            permissions = ROLE_PERMISSIONS.get(role, [])
            
            # Create user object
            user = AuthUser(
                user_id=user_id,
                username=username,
                role=role,
                permissions=permissions,
                metadata=payload.get("metadata", {})
            )
            
            # Set correlation ID for request tracing
            correlation_id = payload.get("correlation_id") or f"auth_{user_id}_{datetime.utcnow().timestamp()}"
            set_correlation_id(correlation_id)
            
            # Log successful authentication
            ip_address = self._get_client_ip(request) if request else "unknown"
            
            logger.info(f"User authenticated successfully: {username} ({role.value})")
            return user
            
        except jwt.ExpiredSignatureError:
            logger.warning("Token expired")
            raise HTTPException(status_code=401, detail="Token has expired")
            
        except jwt.InvalidTokenError:
            logger.warning("Invalid token")
            raise HTTPException(status_code=401, detail="Invalid token")
            
        except Exception as e:
            logger.error(f"Authentication error: {e}")
            raise HTTPException(status_code=401, detail="Authentication failed")
    
    def authorize_user(self, user: AuthUser, required_permissions: List[Permission]) -> bool:
        """Check if user has required permissions"""
        if not required_permissions:
            return True
        
        has_permission = user.has_all_permissions(required_permissions)
        
        if not has_permission:
            logger.warning(f"Authorization failed for user {user.username}: missing permissions {[p.value for p in required_permissions]}")
        
        return has_permission
    
    def create_user_token(self, user_id: str, username: str, role: UserRole, 
                          expires_delta: Optional[timedelta] = None,
                          metadata: Dict[str, Any] = None) -> str:
        """Create JWT token for user"""
        token_data = {
            "sub": user_id,
            "username": username,
            "role": role.value,
            "metadata": metadata or {}
        }
        
        token = self.security.create_access_token(token_data, expires_delta)
        logger.info(f"Token created for user: {username}")
        return token
    
    def revoke_token(self, token: str) -> bool:
        """Add token to blacklist"""
        if not self.redis_client:
            return False
            
        try:
            # Decode token to get expiration
            payload = jwt.decode(token, options={"verify_signature": False})
            exp = payload.get("exp")
            
            if exp:
                # Add to blacklist until expiration
                expiry_time = datetime.fromtimestamp(exp)
                ttl = int((expiry_time - datetime.utcnow()).total_seconds())
                
                if ttl > 0:
                    self.redis_client.setex(
                        f"{self.token_blacklist_prefix}{token}",
                        ttl,
                        "revoked"
                    )
                    return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error revoking token: {e}")
            return False
    
    def _is_token_blacklisted(self, token: str) -> bool:
        """Check if token is blacklisted"""
        if not self.redis_client:
            return False
            
        try:
            return self.redis_client.exists(f"{self.token_blacklist_prefix}{token}")
        except Exception as e:
            logger.error(f"Error checking token blacklist: {e}")
            return False
    
    def _get_client_ip(self, request: Request) -> str:
        """Extract client IP from request"""
        # Check for forwarded IP first (behind proxy)
        forwarded_for = request.headers.get("x-forwarded-for")
        if forwarded_for:
            return forwarded_for.split(",")[0].strip()
        
        # Check for real IP
        real_ip = request.headers.get("x-real-ip")
        if real_ip:
            return real_ip
        
        # Fall back to client host
        return getattr(request.client, "host", "unknown") if request.client else "unknown"


# Global authentication manager
auth_manager = AuthenticationManager()


# FastAPI dependencies
security_scheme = HTTPBearer()


async def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials = Depends(security_scheme)
) -> AuthUser:
    """FastAPI dependency to get current authenticated user"""
    return await auth_manager.authenticate_token(credentials.credentials, request)


def require_permissions(required_permissions: List[Permission]):
    """Decorator factory to require specific permissions for API endpoint access.

    Args:
        required_permissions (List[Permission]): List of permissions required.

    Returns:
        Callable: A FastAPI dependency requiring the user to have all specified permissions.
    """
    def permission_dependency(current_user: AuthUser = Depends(get_current_user)) -> AuthUser:
        if not auth_manager.authorize_user(current_user, required_permissions):
            missing_perms = [p.value for p in required_permissions if p not in current_user.permissions]
            logger.warning(
                f"User {current_user.username} missing permissions: {missing_perms}"
            )
            raise HTTPException(
                status_code=403,
                detail=f"Insufficient permissions. Required: {missing_perms}"
            )
        return current_user

    return permission_dependency


def require_role(required_role: UserRole):
    """Decorator factory to require a specific user role for API endpoint access.

    Args:
        required_role (UserRole): The user role required.

    Returns:
        Callable: A FastAPI dependency requiring the user to have the specified role.
    """
    def role_dependency(current_user: AuthUser = Depends(get_current_user)) -> AuthUser:
        if current_user.role != required_role:
            logger.warning(
                f"User {current_user.username} role '{current_user.role.value}' "
                f"is not sufficient; requires '{required_role.value}'."
            )
            raise HTTPException(
                status_code=403,
                detail=f"Insufficient role. Required: {required_role.value}, Got: {current_user.role.value}"
            )
        return current_user

    return role_dependency


# Convenience dependencies with documentation and type hints
require_read_access: Callable[..., AuthUser] = require_permissions([Permission.READ_CREDIT_SCORES])
require_write_access: Callable[..., AuthUser] = require_permissions([Permission.WRITE_CREDIT_SCORES])
require_admin_access: Callable[..., AuthUser] = require_permissions([Permission.ADMIN_ACCESS])

require_batch_access: Callable[..., AuthUser] = require_permissions(
    [Permission.BATCH_PROCESS]
)
"""
Dependency for endpoints requiring batch processing permission.

Use as:
current_user: AuthUser = Depends(require_batch_access)

Only users with the `BATCH_PROCESS` permission (e.g., ADMIN, ANALYST) can access.
"""


# Demo user store (in production, use proper user database)
DEMO_USERS = {
    "admin": {
        "user_id": "admin_001",
        "username": "admin",
        "password_hash": security_manager.hash_password("admin123"),
        "role": UserRole.ADMIN
    },
    "analyst": {
        "user_id": "analyst_001", 
        "username": "analyst",
        "password_hash": security_manager.hash_password("analyst123"),
        "role": UserRole.ANALYST
    },
    "demo": {
        "user_id": "demo_001",
        "username": "demo", 
        "password_hash": security_manager.hash_password("demo123"),
        "role": UserRole.API_CLIENT
    }
}


def authenticate_user(username: str, password: str) -> Optional[Dict[str, Any]]:
    """Authenticate user credentials"""
    user_data = DEMO_USERS.get(username)
    if not user_data:
        return None
    
    if security_manager.verify_password(password, user_data["password_hash"]):
        return user_data
    
    return None


# Login endpoint models
from pydantic import BaseModel


class LoginRequest(BaseModel):
    """Login request model"""
    username: str
    password: str
    remember_me: bool = False


class LoginResponse(BaseModel):
    """Login response model"""
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user_info: Dict[str, Any]


class UserInfo(BaseModel):
    """User information model"""
    user_id: str
    username: str
    role: str
    permissions: List[str]
    last_login: Optional[str] = None


def get_user_info(user: AuthUser) -> UserInfo:
    """Get user information"""
    return UserInfo(
        user_id=user.user_id,
        username=user.username,
        role=user.role.value,
        permissions=[p.value for p in user.permissions],
        last_login=user.authenticated_at.isoformat()
    )
