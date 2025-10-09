"""Pydantic schemas for authentication and authorization."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class LoginRequest(BaseModel):
    """Login request payload."""

    email: EmailStr
    password: str


class LoginResponse(BaseModel):
    """Login response payload."""

    token: str
    user: Optional["UserResponse"] = None
    requires_password_change: bool
    first_user: bool = False
    signup_token: Optional[str] = None


class ChangePasswordRequest(BaseModel):
    """Change password request payload."""

    current_password: str
    new_password: str = Field(min_length=8)


class FirstUserSignupRequest(BaseModel):
    """First user signup request payload."""

    email: EmailStr
    password: str = Field(min_length=8)
    organization_name: str = Field(min_length=1, max_length=200)
    signup_token: str


class UserResponse(BaseModel):
    """User response model (without sensitive data)."""

    id: str
    email: str
    account_type: str
    roles: list[str]
    is_temporary_password: bool
    password_expires_at: datetime | None = None
    email_delivery_status: str | None = None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class UserCreateRequest(BaseModel):
    """Create user request payload."""

    email: EmailStr
    account_type: str = Field(pattern="^(admin|document_manager|member)$")
    roles: list[str] = Field(default_factory=list)


class UserCreateResponse(BaseModel):
    """Create user response with temporary password."""

    user: UserResponse
    temporary_password: str
    email_sent: bool


class UserUpdateRequest(BaseModel):
    """Update user request payload."""

    account_type: str | None = Field(None, pattern="^(admin|document_manager|member)$")
    roles: list[str] | None = None


class RoleResponse(BaseModel):
    """Role response model."""

    id: str
    name: str
    description: str | None
    created_by: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class RoleCreateRequest(BaseModel):
    """Create role request payload."""

    name: str = Field(min_length=1, max_length=100)
    description: str | None = None


class RoleUpdateRequest(BaseModel):
    """Update role request payload."""

    name: str | None = Field(None, min_length=1, max_length=100)
    description: str | None = None


class SessionResponse(BaseModel):
    """Session response model."""

    id: str
    user_id: str
    expires_at: datetime
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class UserInviteBulkRequest(BaseModel):
    """Bulk user invitation request payload."""

    invitations: list[UserCreateRequest]


class InvitationResult(BaseModel):
    """Result of a single invitation attempt."""

    email: str
    success: bool
    user_id: str | None = None
    temporary_password: str | None = None
    email_sent: bool = False
    error_message: str | None = None


class InvitationBulkResponse(BaseModel):
    """Bulk invitation response with success/failure breakdown."""

    total: int
    successful: int
    failed: int
    results: list[InvitationResult]


class AuditLogResponse(BaseModel):
    """Audit log response model."""

    id: str
    admin_id: str | None
    action: str
    target_user_id: str | None
    target_email: str | None
    details: dict | None
    ip_address: str | None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class AuditLogListResponse(BaseModel):
    """Audit log list response with pagination."""

    total: int
    logs: list[AuditLogResponse]
    limit: int
    offset: int
