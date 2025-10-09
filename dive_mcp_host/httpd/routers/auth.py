"""Authentication and authorization API endpoints."""

import logging
import os
import secrets
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from ..database.auth_models import AccountType
from ..database.auth_schemas import (
    AuditLogListResponse,
    AuditLogResponse,
    ChangePasswordRequest,
    FirstUserSignupRequest,
    InvitationBulkResponse,
    InvitationResult,
    LoginRequest,
    LoginResponse,
    RoleCreateRequest,
    RoleResponse,
    RoleUpdateRequest,
    UserCreateRequest,
    UserCreateResponse,
    UserInviteBulkRequest,
    UserResponse,
    UserUpdateRequest,
)
from ..dependencies import get_app
from ..services.auth_service import AuthenticationError, AuthorizationError, AuthService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/auth", tags=["authentication"])
users_router = APIRouter(prefix="/api/users", tags=["users"])
roles_router = APIRouter(prefix="/api/roles", tags=["roles"])
audit_router = APIRouter(prefix="/api/audit", tags=["audit"])


async def get_db_session(app=Depends(get_app)) -> AsyncSession:
    """Get database session from app."""
    async with app.db_sessionmaker() as session:
        yield session


def _get_or_generate_jwt_secret() -> str:
    """Get JWT secret from environment or generate and persist one.

    Returns:
        JWT secret key string.
    """
    # Try to get from environment variable
    jwt_secret = os.getenv("JWT_SECRET_KEY")
    if jwt_secret:
        return jwt_secret

    # Generate a new secret and try to persist it
    jwt_secret = secrets.token_urlsafe(32)
    logger.warning(
        "JWT_SECRET_KEY not found in environment. Generated new key. "
        "Add this to your .env file to persist across restarts: "
        f"JWT_SECRET_KEY={jwt_secret}"
    )

    # Try to append to .env file if it exists in project root
    try:
        # Look for .env file in common locations
        env_paths = [
            Path.cwd() / ".env",  # Current working directory
            Path(__file__).parent.parent.parent.parent.parent / ".env",  # Project root
        ]

        for env_path in env_paths:
            if env_path.exists():
                # Check if JWT_SECRET_KEY already exists in file
                content = env_path.read_text()
                if "JWT_SECRET_KEY=" not in content:
                    with env_path.open("a") as f:
                        f.write(f"\n# Auto-generated JWT secret key\nJWT_SECRET_KEY={jwt_secret}\n")
                    logger.info(f"JWT_SECRET_KEY saved to {env_path}")
                break
        else:
            logger.warning("Could not find .env file to persist JWT_SECRET_KEY")
    except Exception as e:
        logger.warning(f"Could not persist JWT_SECRET_KEY to .env file: {e}")

    # Set in current environment for this runtime
    os.environ["JWT_SECRET_KEY"] = jwt_secret
    return jwt_secret


def _generate_temp_admin_password() -> str:
    """Generate temporary admin password for first-time setup.

    Returns:
        Temporary admin password string.
    """
    temp_password = os.getenv("TEMP_ADMIN_PASSWORD")
    if temp_password:
        logger.warning(
            "\n" + "="*80 + "\n"
            "TEMPORARY ADMIN PASSWORD (for first user setup):\n"
            f"  {temp_password}\n"
            "Use this password to log in and create the first admin user.\n"
            "This password will be disabled after the first user is created.\n"
            + "="*80 + "\n"
        )
        return temp_password

    # Generate new temporary password
    temp_password = secrets.token_urlsafe(12)
    os.environ["TEMP_ADMIN_PASSWORD"] = temp_password

    logger.warning(
        "\n" + "="*80 + "\n"
        "TEMPORARY ADMIN PASSWORD GENERATED (for first user setup):\n"
        f"  {temp_password}\n"
        "Use this password to log in and create the first admin user.\n"
        "This password will be disabled after the first user is created.\n"
        + "="*80 + "\n"
    )

    return temp_password


# Generate temp admin password on module load
_TEMP_ADMIN_PASSWORD = _generate_temp_admin_password()


async def get_auth_service() -> AuthService:
    """Get AuthService instance."""
    jwt_secret = _get_or_generate_jwt_secret()
    return AuthService(
        jwt_secret_key=jwt_secret,
        jwt_algorithm="HS256",
        temp_admin_password=_TEMP_ADMIN_PASSWORD,
    )


async def get_current_user(
    authorization: Annotated[str | None, Header()] = None,
    session: AsyncSession = Depends(get_db_session),
    auth_service: AuthService = Depends(get_auth_service),
) -> UserResponse:
    """Get current authenticated user from JWT token."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid authorization header")

    token = authorization[7:]  # Strip "Bearer " prefix

    try:
        user = await auth_service.verify_token(session, token)
        return UserResponse.model_validate(user)
    except AuthenticationError as e:
        raise HTTPException(status_code=401, detail=str(e)) from e


async def require_admin(current_user: UserResponse = Depends(get_current_user)) -> UserResponse:
    """Require admin account type."""
    if current_user.account_type != AccountType.ADMIN.value:
        raise HTTPException(
            status_code=403,
            detail="Admin privileges required",
        )
    return current_user


# ===========================
# Authentication Endpoints
# ===========================


@router.post("/login", response_model=LoginResponse)
async def login(
    request: LoginRequest,
    session: AsyncSession = Depends(get_db_session),
    auth_service: AuthService = Depends(get_auth_service),
) -> LoginResponse:
    """Login with email and password.

    Returns JWT token and user information.
    """
    try:
        return await auth_service.login(session, request)
    except AuthenticationError as e:
        raise HTTPException(status_code=401, detail=str(e)) from e


@router.post("/logout")
async def logout(
    authorization: Annotated[str | None, Header()] = None,
    session: AsyncSession = Depends(get_db_session),
    auth_service: AuthService = Depends(get_auth_service),
) -> dict[str, str]:
    """Logout and invalidate session token."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid authorization header")

    token = authorization[7:]  # Strip "Bearer " prefix

    try:
        await auth_service.logout(session, token)
        return {"message": "Logged out successfully"}
    except Exception as e:
        logger.error(f"Logout error: {e}")
        raise HTTPException(status_code=500, detail="Logout failed") from e


@router.post("/change-password")
async def change_password(
    request: ChangePasswordRequest,
    current_user: UserResponse = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    auth_service: AuthService = Depends(get_auth_service),
) -> dict[str, str]:
    """Change current user's password.

    Invalidates all existing sessions after password change.
    """
    try:
        await auth_service.change_password(session, current_user.id, request)
        return {"message": "Password changed successfully"}
    except AuthenticationError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@router.post("/first-user-signup", response_model=LoginResponse)
async def first_user_signup(
    request: FirstUserSignupRequest,
    session: AsyncSession = Depends(get_db_session),
    auth_service: AuthService = Depends(get_auth_service),
) -> LoginResponse:
    """Create first admin user. Only works when no users exist."""
    try:
        return await auth_service.first_user_signup(session, request)
    except AuthorizationError as e:
        raise HTTPException(status_code=403, detail=str(e)) from e


@router.get("/me", response_model=UserResponse)
async def get_current_user_info(
    current_user: UserResponse = Depends(get_current_user),
) -> UserResponse:
    """Get current authenticated user information."""
    return current_user


# ===========================
# User Management Endpoints (Admin Only)
# ===========================


@users_router.get("", response_model=list[UserResponse])
async def list_users(
    _admin: UserResponse = Depends(require_admin),
    session: AsyncSession = Depends(get_db_session),
    auth_service: AuthService = Depends(get_auth_service),
) -> list[UserResponse]:
    """List all users (admin only)."""
    return await auth_service.list_users(session)


@users_router.post("", response_model=UserCreateResponse)
async def create_user(
    request: UserCreateRequest,
    admin: UserResponse = Depends(require_admin),
    session: AsyncSession = Depends(get_db_session),
    auth_service: AuthService = Depends(get_auth_service),
) -> UserCreateResponse:
    """Create a new user account (admin only).

    Returns the created user and temporary password.
    Admin should provide the password to the user manually.
    """
    try:
        return await auth_service.create_user(session, request, admin.id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@users_router.get("/{user_id}", response_model=UserResponse)
async def get_user(
    user_id: str,
    _admin: UserResponse = Depends(require_admin),
    session: AsyncSession = Depends(get_db_session),
    auth_service: AuthService = Depends(get_auth_service),
) -> UserResponse:
    """Get user by ID (admin only)."""
    user = await auth_service.get_user(session, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


@users_router.put("/{user_id}", response_model=UserResponse)
async def update_user(
    user_id: str,
    request: UserUpdateRequest,
    _admin: UserResponse = Depends(require_admin),
    session: AsyncSession = Depends(get_db_session),
    auth_service: AuthService = Depends(get_auth_service),
) -> UserResponse:
    """Update user account (admin only)."""
    try:
        return await auth_service.update_user(session, user_id, request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@users_router.delete("/{user_id}")
async def delete_user(
    user_id: str,
    _admin: UserResponse = Depends(require_admin),
    session: AsyncSession = Depends(get_db_session),
    auth_service: AuthService = Depends(get_auth_service),
) -> dict[str, str]:
    """Delete user account (admin only)."""
    try:
        await auth_service.delete_user(session, user_id)
        return {"message": "User deleted successfully"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


# ===========================
# Role Management Endpoints (Admin Only)
# ===========================


@roles_router.get("", response_model=list[RoleResponse])
async def list_roles(
    current_user: UserResponse = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    auth_service: AuthService = Depends(get_auth_service),
) -> list[RoleResponse]:
    """List all roles.

    Available to all authenticated users (for role selection in UI).
    """
    return await auth_service.list_roles(session)


@roles_router.post("", response_model=RoleResponse)
async def create_role(
    request: RoleCreateRequest,
    admin: UserResponse = Depends(require_admin),
    session: AsyncSession = Depends(get_db_session),
    auth_service: AuthService = Depends(get_auth_service),
) -> RoleResponse:
    """Create a new role (admin only)."""
    try:
        return await auth_service.create_role(session, request, admin.id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@roles_router.get("/{role_id}", response_model=RoleResponse)
async def get_role(
    role_id: str,
    _user: UserResponse = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
    auth_service: AuthService = Depends(get_auth_service),
) -> RoleResponse:
    """Get role by ID."""
    role = await auth_service.get_role(session, role_id)
    if not role:
        raise HTTPException(status_code=404, detail="Role not found")
    return role


@roles_router.put("/{role_id}", response_model=RoleResponse)
async def update_role(
    role_id: str,
    request: RoleUpdateRequest,
    _admin: UserResponse = Depends(require_admin),
    session: AsyncSession = Depends(get_db_session),
    auth_service: AuthService = Depends(get_auth_service),
) -> RoleResponse:
    """Update role (admin only)."""
    try:
        return await auth_service.update_role(session, role_id, request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@roles_router.delete("/{role_id}")
async def delete_role(
    role_id: str,
    _admin: UserResponse = Depends(require_admin),
    session: AsyncSession = Depends(get_db_session),
    auth_service: AuthService = Depends(get_auth_service),
) -> dict[str, str]:
    """Delete role (admin only)."""
    try:
        await auth_service.delete_role(session, role_id)
        return {"message": "Role deleted successfully"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


# ===========================
# Bulk Invitation Endpoints (Admin Only)
# ===========================


@users_router.post("/invite-bulk", response_model=InvitationBulkResponse)
async def bulk_invite_users(
    request: UserInviteBulkRequest,
    admin: UserResponse = Depends(require_admin),
    session: AsyncSession = Depends(get_db_session),
    auth_service: AuthService = Depends(get_auth_service),
) -> InvitationBulkResponse:
    """Bulk invite users (admin only).

    Creates multiple user accounts and sends invitation emails.
    Returns detailed results for each invitation attempt.
    """
    from ..services.audit_service import AuditService

    # Process bulk invitations
    successful, failed = await auth_service.bulk_invite_users(
        session, request.invitations, admin.id
    )

    # Build results list
    results = []

    for success_item in successful:
        results.append(
            InvitationResult(
                email=success_item.user.email,
                success=True,
                user_id=success_item.user.id,
                temporary_password=success_item.temporary_password,
                email_sent=success_item.email_sent,
            )
        )

        # Log audit event
        await AuditService.log_action(
            session=session,
            admin_id=admin.id,
            action="user_invited",
            target_user_id=success_item.user.id,
            target_email=success_item.user.email,
            details={
                "account_type": success_item.user.account_type,
                "roles": success_item.user.roles,
                "email_sent": success_item.email_sent,
            },
        )

    for failed_item in failed:
        results.append(
            InvitationResult(
                email=failed_item["email"],
                success=False,
                error_message=failed_item["error"],
            )
        )

        # Log failed invitation
        await AuditService.log_action(
            session=session,
            admin_id=admin.id,
            action="user_invitation_failed",
            target_email=failed_item["email"],
            details={"error": failed_item["error"]},
        )

    return InvitationBulkResponse(
        total=len(results),
        successful=len(successful),
        failed=len(failed),
        results=results,
    )


# ===========================
# Audit Log Endpoints (Admin Only)
# ===========================


@audit_router.get("/logs", response_model=AuditLogListResponse)
async def get_audit_logs(
    admin_id: str | None = None,
    action: str | None = None,
    target_email: str | None = None,
    limit: int = 100,
    offset: int = 0,
    _admin: UserResponse = Depends(require_admin),
    session: AsyncSession = Depends(get_db_session),
) -> AuditLogListResponse:
    """Get audit logs with optional filtering (admin only).

    Allows filtering by admin ID, action type, target email,
    with pagination support.
    """
    from ..services.audit_service import AuditService

    # Get logs
    logs = await AuditService.get_logs(
        session=session,
        admin_id=admin_id,
        action=action,
        target_email=target_email,
        limit=limit,
        offset=offset,
    )

    # Get total count
    total = await AuditService.count_logs(
        session=session,
        admin_id=admin_id,
        action=action,
        target_email=target_email,
    )

    return AuditLogListResponse(
        total=total,
        logs=[AuditLogResponse.model_validate(log) for log in logs],
        limit=limit,
        offset=offset,
    )
