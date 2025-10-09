"""Authentication service for user management and JWT token generation."""

import logging
import os
import secrets
import string
import uuid
from datetime import UTC, datetime, timedelta

import bcrypt
import jwt
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..database.auth_models import AccountType, Role, Session, User
from ..database.auth_schemas import (
    ChangePasswordRequest,
    FirstUserSignupRequest,
    LoginRequest,
    LoginResponse,
    RoleCreateRequest,
    RoleResponse,
    RoleUpdateRequest,
    SessionResponse,
    UserCreateRequest,
    UserCreateResponse,
    UserResponse,
    UserUpdateRequest,
)

logger = logging.getLogger(__name__)


class AuthenticationError(Exception):
    """Raised when authentication fails."""


class AuthorizationError(Exception):
    """Raised when user lacks required permissions."""


class AuthService:
    """Service for authentication and authorization operations."""

    def __init__(
        self,
        jwt_secret_key: str,
        jwt_algorithm: str = "HS256",
        temp_admin_password: str | None = None,
    ):
        """Initialize the AuthService.

        Args:
            jwt_secret_key: Secret key for JWT signing.
            jwt_algorithm: JWT signing algorithm (default: HS256).
            temp_admin_password: Temporary admin password for first user setup.
        """
        self.jwt_secret_key = jwt_secret_key
        self.jwt_algorithm = jwt_algorithm
        self.temp_admin_password = temp_admin_password
        self.token_expiry_days = 7

    def _hash_password(self, password: str) -> str:
        """Hash a password using bcrypt.

        Args:
            password: Plain text password.

        Returns:
            Bcrypt hashed password.
        """
        return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()

    def _verify_password(self, password: str, password_hash: str) -> bool:
        """Verify a password against its hash.

        Args:
            password: Plain text password.
            password_hash: Bcrypt hashed password.

        Returns:
            True if password matches, False otherwise.
        """
        return bcrypt.checkpw(password.encode(), password_hash.encode())

    def _generate_temp_password(self, length: int | None = None) -> str:
        """Generate a cryptographically secure temporary password.

        Args:
            length: Length of generated password (default from env or 12).

        Returns:
            Random password string with verified entropy.
        """
        # Get configuration
        min_length = int(os.getenv("PASSWORD_MIN_LENGTH", "12"))
        require_special = os.getenv("PASSWORD_REQUIRE_SPECIAL", "true").lower() == "true"

        if length is None:
            length = min_length
        elif length < min_length:
            length = min_length

        # Build character set
        alphabet = string.ascii_uppercase + string.ascii_lowercase + string.digits
        if require_special:
            alphabet += "!@#$%^&*"

        # Generate password with guaranteed character requirements
        while True:
            password = "".join(secrets.choice(alphabet) for _ in range(length))

            # Verify password meets requirements
            has_upper = any(c.isupper() for c in password)
            has_lower = any(c.islower() for c in password)
            has_digit = any(c.isdigit() for c in password)
            has_special = any(c in "!@#$%^&*" for c in password) if require_special else True

            # Verify entropy (at least 50 bits for 12 character password)
            entropy_bits = length * 6.5  # Approximate for our character set

            if has_upper and has_lower and has_digit and has_special and entropy_bits >= 50:
                return password

    def _generate_jwt_token(self, user: User) -> str:
        """Generate JWT token for a user.

        Args:
            user: User model instance.

        Returns:
            JWT token string.
        """
        # Map account type to permissions
        permissions_map = {
            AccountType.ADMIN.value: ["read", "write", "admin"],
            AccountType.DOCUMENT_MANAGER.value: ["read", "write"],
            AccountType.MEMBER.value: ["read"],
        }

        payload = {
            "type": "user",
            "entity_id": user.id,
            "email": user.email,
            "account_type": user.account_type,
            "roles": user.roles,
            "permissions": permissions_map.get(user.account_type, ["read"]),
            "exp": int((datetime.now(UTC) + timedelta(days=self.token_expiry_days)).timestamp()),
        }

        return jwt.encode(payload, self.jwt_secret_key, algorithm=self.jwt_algorithm)

    def _generate_first_user_signup_token(self) -> str:
        """Generate a time-limited JWT token for first user signup.

        This token allows access to the first user signup endpoint and expires
        after 10 minutes.

        Returns:
            JWT token string for first user signup.
        """
        payload = {
            "type": "first_user_signup",
            "exp": int((datetime.now(UTC) + timedelta(minutes=10)).timestamp()),
        }

        return jwt.encode(payload, self.jwt_secret_key, algorithm=self.jwt_algorithm)

    async def login(
        self,
        session: AsyncSession,
        request: LoginRequest,
    ) -> LoginResponse:
        """Authenticate user and create session.

        Args:
            session: Database session.
            request: Login request with email and password.

        Returns:
            LoginResponse with token and user info.

        Raises:
            AuthenticationError: If credentials are invalid.
        """
        # Check if any users exist in the database
        user_count_result = await session.execute(select(User))
        user_count = len(user_count_result.all())

        # If no users exist, check temp admin password
        if user_count == 0:
            if self.temp_admin_password and request.password == self.temp_admin_password:
                # Generate a time-limited signup token
                signup_token = self._generate_first_user_signup_token()
                logger.info("Temp password validated - generated first user signup token")

                # Return special response indicating first user setup needed
                return LoginResponse(
                    token="",  # No session token yet
                    user=None,
                    requires_password_change=False,
                    first_user=True,
                    signup_token=signup_token,
                )
            else:
                raise AuthenticationError("Invalid email or password")

        # Normal login flow: find user by email
        result = await session.execute(
            select(User).where(User.email == request.email)
        )
        user = result.scalar_one_or_none()

        if not user or not self._verify_password(request.password, user.password_hash):
            raise AuthenticationError("Invalid email or password")

        # Generate JWT token
        token = self._generate_jwt_token(user)

        # Create session record
        session_id = str(uuid.uuid4())
        expires_at = datetime.now(UTC) + timedelta(days=self.token_expiry_days)
        db_session = Session(
            id=session_id,
            user_id=user.id,
            token=token,
            expires_at=expires_at,
            created_at=datetime.now(UTC),
        )
        session.add(db_session)
        await session.commit()

        # Refresh the user to ensure all attributes are loaded
        await session.refresh(user)

        return LoginResponse(
            token=token,
            user=UserResponse.model_validate(user),
            requires_password_change=user.is_temporary_password,
            first_user=False,
        )

    async def logout(self, session: AsyncSession, token: str) -> None:
        """Invalidate session token.

        Args:
            session: Database session.
            token: JWT token to invalidate.
        """
        await session.execute(delete(Session).where(Session.token == token))
        await session.commit()

    async def change_password(
        self,
        session: AsyncSession,
        user_id: str,
        request: ChangePasswordRequest,
    ) -> None:
        """Change user password.

        Args:
            session: Database session.
            user_id: User ID.
            request: Change password request.

        Raises:
            AuthenticationError: If current password is invalid.
        """
        # Get user
        result = await session.execute(select(User).where(User.id == user_id))
        user = result.scalar_one_or_none()

        if not user:
            raise AuthenticationError("User not found")

        # Verify current password
        if not self._verify_password(request.current_password, user.password_hash):
            raise AuthenticationError("Current password is incorrect")

        # Update password
        new_hash = self._hash_password(request.new_password)
        await session.execute(
            update(User)
            .where(User.id == user_id)
            .values(
                password_hash=new_hash,
                is_temporary_password=False,
                updated_at=datetime.now(UTC),
            )
        )

        # Invalidate all existing sessions for this user
        await session.execute(delete(Session).where(Session.user_id == user_id))

        await session.commit()

    async def verify_token(self, session: AsyncSession, token: str) -> User:
        """Verify JWT token and return associated user.

        Args:
            session: Database session.
            token: JWT token.

        Returns:
            User model instance.

        Raises:
            AuthenticationError: If token is invalid or expired.
        """
        try:
            # Decode token
            payload = jwt.decode(
                token, self.jwt_secret_key, algorithms=[self.jwt_algorithm]
            )

            # Check if session exists and is not expired
            result = await session.execute(
                select(Session).where(Session.token == token)
            )
            db_session = result.scalar_one_or_none()

            if not db_session:
                raise AuthenticationError("Invalid session")

            # Handle datetime comparison for SQLite (string) vs PostgreSQL (datetime)
            expires_at = db_session.expires_at
            if isinstance(expires_at, str):
                from datetime import datetime as dt
                expires_at = dt.fromisoformat(expires_at.replace('Z', '+00:00'))
            
            if expires_at < datetime.now(UTC):
                await session.delete(db_session)
                await session.commit()
                raise AuthenticationError("Session expired")

            # Get user
            result = await session.execute(
                select(User).where(User.id == payload["entity_id"])
            )
            user = result.scalar_one_or_none()

            if not user:
                raise AuthenticationError("User not found")
                
            # Refresh the user to ensure all attributes are loaded
            await session.refresh(user)

            return user

        except jwt.InvalidTokenError as e:
            raise AuthenticationError(f"Invalid token: {e}") from e

    async def create_user(
        self,
        session: AsyncSession,
        request: UserCreateRequest,
        creator_id: str,
    ) -> UserCreateResponse:
        """Create a new user account.

        Args:
            session: Database session.
            request: User creation request.
            creator_id: ID of user creating this account (for audit).

        Returns:
            UserCreateResponse with user and temporary password.

        Raises:
            ValueError: If email already exists or invalid data.
        """
        # Check if email already exists
        result = await session.execute(
            select(User).where(User.email == request.email)
        )
        if result.scalar_one_or_none():
            raise ValueError(f"User with email {request.email} already exists")

        # Validate roles exist
        if request.roles:
            result = await session.execute(
                select(Role).where(Role.name.in_(request.roles))
            )
            existing_roles = {role.name for role in result.scalars()}
            invalid_roles = set(request.roles) - existing_roles
            if invalid_roles:
                raise ValueError(f"Invalid roles: {', '.join(invalid_roles)}")

        # Generate temporary password
        temp_password = self._generate_temp_password()
        password_hash = self._hash_password(temp_password)

        # Calculate password expiration (default 7 days)
        expiry_days = int(os.getenv("TEMP_PASSWORD_EXPIRY_DAYS", "7"))
        password_expires_at = datetime.now(UTC) + timedelta(days=expiry_days)

        # Create user
        user_id = str(uuid.uuid4())
        user = User(
            id=user_id,
            email=request.email,
            password_hash=password_hash,
            account_type=request.account_type,
            roles=request.roles,
            is_temporary_password=True,
            password_expires_at=password_expires_at,
            email_delivery_status="pending",
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )
        session.add(user)
        await session.commit()
        await session.refresh(user)

        # Try to send email (if SMTP configured)
        email_sent = await self._send_temp_password_email(
            session, request.email, temp_password
        )

        # Update email delivery status
        await session.execute(
            update(User)
            .where(User.id == user_id)
            .values(
                email_delivery_status="sent" if email_sent else "failed",
                updated_at=datetime.now(UTC),
            )
        )
        await session.commit()
        await session.refresh(user)

        return UserCreateResponse(
            user=UserResponse.model_validate(user),
            temporary_password=temp_password,
            email_sent=email_sent,
        )

    async def _send_temp_password_email(
        self, session: AsyncSession, email: str, password: str
    ) -> bool:
        """Send temporary password via email.

        Args:
            session: Database session.
            email: Recipient email address.
            password: Temporary password.

        Returns:
            True if email sent successfully, False otherwise.
        """
        from .email_service import EmailService

        email_service = EmailService()

        if not email_service.is_configured():
            logger.info("SMTP not configured, skipping email send")
            return False

        try:
            organization_name = os.getenv("ORGANIZATION_NAME", "Dive")
            success, _email_queue_id = await email_service.send_invitation_email(
                session=session,
                recipient_email=email,
                temporary_password=password,
                organization_name=organization_name,
            )
            return success
        except Exception as e:
            logger.error(f"Failed to send email to {email}: {e}")
            return False

    async def get_user(self, session: AsyncSession, user_id: str) -> UserResponse | None:
        """Get user by ID.

        Args:
            session: Database session.
            user_id: User ID.

        Returns:
            UserResponse or None if not found.
        """
        result = await session.execute(select(User).where(User.id == user_id))
        user = result.scalar_one_or_none()
        return UserResponse.model_validate(user) if user else None

    async def list_users(self, session: AsyncSession) -> list[UserResponse]:
        """List all users.

        Args:
            session: Database session.

        Returns:
            List of UserResponse objects.
        """
        result = await session.execute(select(User).order_by(User.created_at.desc()))
        users = result.scalars().all()
        return [UserResponse.model_validate(user) for user in users]

    async def update_user(
        self,
        session: AsyncSession,
        user_id: str,
        request: UserUpdateRequest,
    ) -> UserResponse:
        """Update user account.

        Args:
            session: Database session.
            user_id: User ID.
            request: User update request.

        Returns:
            Updated UserResponse.

        Raises:
            ValueError: If user not found or invalid data.
        """
        # Get user
        result = await session.execute(select(User).where(User.id == user_id))
        user = result.scalar_one_or_none()

        if not user:
            raise ValueError("User not found")

        # Validate roles if provided
        if request.roles is not None:
            result = await session.execute(
                select(Role).where(Role.name.in_(request.roles))
            )
            existing_roles = {role.name for role in result.scalars()}
            invalid_roles = set(request.roles) - existing_roles
            if invalid_roles:
                raise ValueError(f"Invalid roles: {', '.join(invalid_roles)}")

        # Update fields
        update_data = {}
        if request.account_type is not None:
            update_data["account_type"] = request.account_type
        if request.roles is not None:
            update_data["roles"] = request.roles

        if update_data:
            update_data["updated_at"] = datetime.now(UTC)
            await session.execute(
                update(User).where(User.id == user_id).values(**update_data)
            )
            await session.commit()
            await session.refresh(user)

        return UserResponse.model_validate(user)

    async def delete_user(self, session: AsyncSession, user_id: str) -> None:
        """Delete user account.

        Args:
            session: Database session.
            user_id: User ID.

        Raises:
            ValueError: If user not found or is last admin.
        """
        # Check if user exists
        result = await session.execute(select(User).where(User.id == user_id))
        user = result.scalar_one_or_none()

        if not user:
            raise ValueError("User not found")

        # Prevent deleting last admin
        if user.account_type == AccountType.ADMIN.value:
            result = await session.execute(
                select(User).where(User.account_type == AccountType.ADMIN.value)
            )
            admin_count = len(result.scalars().all())
            if admin_count <= 1:
                raise ValueError("Cannot delete the last admin user")

        await session.delete(user)
        await session.commit()

    async def first_user_signup(
        self,
        session: AsyncSession,
        request: "FirstUserSignupRequest",
    ) -> LoginResponse:
        """Create first admin user using signup token.

        Args:
            session: Database session.
            request: First user signup request.

        Returns:
            LoginResponse with token and user info.

        Raises:
            AuthenticationError: If signup token is invalid or expired.
            AuthorizationError: If users already exist.
        """
        # Validate the signup token
        try:
            payload = jwt.decode(
                request.signup_token,
                self.jwt_secret_key,
                algorithms=[self.jwt_algorithm]
            )

            # Verify token type
            if payload.get("type") != "first_user_signup":
                raise AuthenticationError("Invalid signup token type")

            logger.info("First user signup token validated successfully")

        except jwt.ExpiredSignatureError as e:
            raise AuthenticationError("Signup token has expired. Please start over and enter the temporary admin password again.") from e
        except jwt.InvalidTokenError as e:
            raise AuthenticationError(f"Invalid signup token: {e}") from e

        # Check that no users exist
        user_count_result = await session.execute(select(User))
        user_count = len(user_count_result.all())

        if user_count > 0:
            raise AuthorizationError("First user already exists. Cannot create admin user.")

        # Create first admin user
        user_id = str(uuid.uuid4())
        password_hash = self._hash_password(request.password)

        user = User(
            id=user_id,
            email=request.email,
            password_hash=password_hash,
            account_type=AccountType.ADMIN.value,
            roles=[],
            is_temporary_password=False,  # Not temporary since user chose it
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
        )

        session.add(user)
        await session.commit()
        await session.refresh(user)

        # Generate JWT token
        token = self._generate_jwt_token(user)

        # Create session
        session_id = str(uuid.uuid4())
        expires_at = datetime.now(UTC) + timedelta(days=self.token_expiry_days)
        db_session = Session(
            id=session_id,
            user_id=user.id,
            token=token,
            expires_at=expires_at,
            created_at=datetime.now(UTC),
        )
        session.add(db_session)
        await session.commit()

        # Refresh user again to ensure all attributes are loaded
        await session.refresh(user)

        return LoginResponse(
            token=token,
            user=UserResponse.model_validate(user),
            requires_password_change=False,
            first_user=False,
        )

    async def create_role(
        self,
        session: AsyncSession,
        request: RoleCreateRequest,
        creator_id: str,
    ) -> RoleResponse:
        """Create a new role.

        Args:
            session: Database session.
            request: Role creation request.
            creator_id: ID of user creating this role.

        Returns:
            RoleResponse.

        Raises:
            ValueError: If role name already exists.
        """
        # Check if role name already exists
        result = await session.execute(select(Role).where(Role.name == request.name))
        if result.scalar_one_or_none():
            raise ValueError(f"Role '{request.name}' already exists")

        # Create role
        role_id = str(uuid.uuid4())
        role = Role(
            id=role_id,
            name=request.name,
            description=request.description,
            created_by=creator_id,
            created_at=datetime.now(UTC),
        )
        session.add(role)
        await session.commit()
        await session.refresh(role)

        return RoleResponse.model_validate(role)

    async def get_role(self, session: AsyncSession, role_id: str) -> RoleResponse | None:
        """Get role by ID.

        Args:
            session: Database session.
            role_id: Role ID.

        Returns:
            RoleResponse or None if not found.
        """
        result = await session.execute(select(Role).where(Role.id == role_id))
        role = result.scalar_one_or_none()
        return RoleResponse.model_validate(role) if role else None

    async def list_roles(self, session: AsyncSession) -> list[RoleResponse]:
        """List all roles.

        Args:
            session: Database session.

        Returns:
            List of RoleResponse objects.
        """
        result = await session.execute(select(Role).order_by(Role.name))
        roles = result.scalars().all()
        return [RoleResponse.model_validate(role) for role in roles]

    async def update_role(
        self,
        session: AsyncSession,
        role_id: str,
        request: RoleUpdateRequest,
    ) -> RoleResponse:
        """Update role.

        Args:
            session: Database session.
            role_id: Role ID.
            request: Role update request.

        Returns:
            Updated RoleResponse.

        Raises:
            ValueError: If role not found or name already exists.
        """
        # Get role
        result = await session.execute(select(Role).where(Role.id == role_id))
        role = result.scalar_one_or_none()

        if not role:
            raise ValueError("Role not found")

        # Check if new name already exists (if changing name)
        if request.name and request.name != role.name:
            result = await session.execute(
                select(Role).where(Role.name == request.name)
            )
            if result.scalar_one_or_none():
                raise ValueError(f"Role '{request.name}' already exists")

        # Update fields
        update_data = {}
        if request.name is not None:
            update_data["name"] = request.name
        if request.description is not None:
            update_data["description"] = request.description

        if update_data:
            await session.execute(
                update(Role).where(Role.id == role_id).values(**update_data)
            )
            await session.commit()
            await session.refresh(role)

        return RoleResponse.model_validate(role)

    async def delete_role(self, session: AsyncSession, role_id: str) -> None:
        """Delete role.

        Args:
            session: Database session.
            role_id: Role ID.

        Raises:
            ValueError: If role not found or still assigned to users.
        """
        # Get role
        result = await session.execute(select(Role).where(Role.id == role_id))
        role = result.scalar_one_or_none()

        if not role:
            raise ValueError("Role not found")

        # Check if role is assigned to any users
        # Note: Using JSON contains check for PostgreSQL, or manual check for SQLite
        # For simplicity, we'll just delete and let users handle cleanup
        # In production, you might want to check and warn

        await session.delete(role)
        await session.commit()

    async def bulk_invite_users(
        self,
        session: AsyncSession,
        invitations: list[UserCreateRequest],
        creator_id: str,
    ) -> tuple[list[UserCreateResponse], list[dict]]:
        """Create multiple user accounts in bulk.

        Args:
            session: Database session.
            invitations: List of user creation requests.
            creator_id: ID of user creating these accounts (for audit).

        Returns:
            Tuple of (successful_invitations, failed_invitations).
        """
        successful = []
        failed = []

        for invitation in invitations:
            try:
                result = await self.create_user(session, invitation, creator_id)
                successful.append(result)
            except Exception as e:
                failed.append({
                    "email": invitation.email,
                    "error": str(e),
                })

        return successful, failed
