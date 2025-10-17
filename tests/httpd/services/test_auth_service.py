"""Tests for AuthService."""

import os

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

from dive_mcp_host.httpd.database.auth_models import Base
from dive_mcp_host.httpd.database.auth_schemas import (
    ChangePasswordRequest,
    LoginRequest,
    RoleCreateRequest,
    UserCreateRequest,
    UserUpdateRequest,
)
from dive_mcp_host.httpd.services.auth_service import (
    AuthenticationError,
    AuthService,
)

# Set JWT_SECRET_KEY for testing
os.environ["JWT_SECRET_KEY"] = "test-secret-key-for-testing"


@pytest_asyncio.fixture
async def test_db():
    """Create a test database and session."""
    # Use in-memory SQLite for testing
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)

    # Create tables
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

        # Insert default admin user
        admin_password_hash = "$2b$12$uTucX4yD9t2FJ8oqYaSBUuc3ZVwHnMCY0rUtapAsU97y5w2awoPE2"
        await conn.execute(
            text(
                """
                INSERT INTO auth_users (id, email, password_hash, account_type, roles, is_temporary_password, created_at, updated_at)
                VALUES (:id, :email, :password_hash, :account_type, :roles, :is_temporary_password, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                """
            ),
            {
                "id": "00000000-0000-0000-0000-000000000001",
                "email": "admin@example.com",
                "password_hash": admin_password_hash,
                "account_type": "admin",
                "roles": "[]",
                "is_temporary_password": 1,
            },
        )

    async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    yield async_session

    await engine.dispose()


@pytest_asyncio.fixture
async def auth_service():
    """Create an AuthService instance."""
    return AuthService(jwt_secret_key="test-secret-key-for-testing")


class TestPasswordHashing:
    """Test password hashing and verification."""

    @pytest.mark.asyncio
    async def test_hash_password(self, auth_service):
        """Test password hashing."""
        password = "TestPassword123!"
        hashed = auth_service._hash_password(password)

        assert hashed != password
        assert len(hashed) > 0
        assert hashed.startswith("$2b$")

    @pytest.mark.asyncio
    async def test_verify_password(self, auth_service):
        """Test password verification."""
        password = "TestPassword123!"
        hashed = auth_service._hash_password(password)

        assert auth_service._verify_password(password, hashed) is True
        assert auth_service._verify_password("WrongPassword", hashed) is False

    @pytest.mark.asyncio
    async def test_generate_temp_password(self, auth_service):
        """Test temporary password generation."""
        password = auth_service._generate_temp_password()

        assert len(password) == 12
        assert any(c.isalpha() for c in password)
        assert any(c.isdigit() for c in password)

        # Generate multiple passwords and ensure they're unique
        passwords = [auth_service._generate_temp_password() for _ in range(10)]
        assert len(set(passwords)) == 10


class TestJWTGeneration:
    """Test JWT token generation."""

    @pytest.mark.asyncio
    async def test_generate_jwt_token(self, auth_service, test_db):
        """Test JWT token generation."""
        async with test_db() as session:
            # Login to get a user object
            login_request = LoginRequest(email="admin@example.com", password="Admin123!")
            response = await auth_service.login(session, login_request)

            token = response.token
            assert token is not None
            assert len(token) > 0

            # Token should contain required fields
            import jwt

            decoded = jwt.decode(
                token, "test-secret-key-for-testing", algorithms=["HS256"]
            )
            assert decoded["type"] == "user"
            assert decoded["email"] == "admin@example.com"
            assert decoded["account_type"] == "admin"
            assert "permissions" in decoded
            assert "exp" in decoded


class TestLoginLogout:
    """Test login and logout functionality."""

    @pytest.mark.asyncio
    async def test_successful_login(self, auth_service, test_db):
        """Test successful login."""
        async with test_db() as session:
            login_request = LoginRequest(email="admin@example.com", password="Admin123!")
            response = await auth_service.login(session, login_request)

            assert response.token is not None
            assert response.user.email == "admin@example.com"
            assert response.requires_password_change is True

    @pytest.mark.asyncio
    async def test_login_invalid_password(self, auth_service, test_db):
        """Test login with invalid password."""
        async with test_db() as session:
            login_request = LoginRequest(
                email="admin@example.com", password="WrongPassword"
            )

            with pytest.raises(AuthenticationError):
                await auth_service.login(session, login_request)

    @pytest.mark.asyncio
    async def test_login_nonexistent_user(self, auth_service, test_db):
        """Test login with non-existent user."""
        async with test_db() as session:
            login_request = LoginRequest(
                email="nonexistent@example.com", password="password"
            )

            with pytest.raises(AuthenticationError):
                await auth_service.login(session, login_request)

    @pytest.mark.asyncio
    async def test_logout(self, auth_service, test_db):
        """Test logout."""
        async with test_db() as session:
            # Login first
            login_request = LoginRequest(email="admin@example.com", password="Admin123!")
            response = await auth_service.login(session, login_request)
            token = response.token

            # Logout
            await auth_service.logout(session, token)

            # Token should no longer be valid
            with pytest.raises(AuthenticationError):
                await auth_service.verify_token(session, token)


class TestPasswordChange:
    """Test password change functionality."""

    @pytest.mark.asyncio
    async def test_change_password(self, auth_service, test_db):
        """Test password change."""
        async with test_db() as session:
            # Login first
            login_request = LoginRequest(email="admin@example.com", password="Admin123!")
            response = await auth_service.login(session, login_request)
            user_id = response.user.id

            # Change password
            change_request = ChangePasswordRequest(
                current_password="Admin123!", new_password="NewPassword123!"
            )
            await auth_service.change_password(session, user_id, change_request)

        # Login with new password (new session)
        async with test_db() as session:
            login_request = LoginRequest(
                email="admin@example.com", password="NewPassword123!"
            )
            response = await auth_service.login(session, login_request)
            assert response.token is not None
            assert response.requires_password_change is False

    @pytest.mark.asyncio
    async def test_change_password_wrong_current(self, auth_service, test_db):
        """Test password change with wrong current password."""
        async with test_db() as session:
            # Login first
            login_request = LoginRequest(email="admin@example.com", password="Admin123!")
            response = await auth_service.login(session, login_request)
            user_id = response.user.id

            # Try to change with wrong current password
            change_request = ChangePasswordRequest(
                current_password="WrongPassword", new_password="NewPassword123!"
            )

            with pytest.raises(AuthenticationError):
                await auth_service.change_password(session, user_id, change_request)


class TestUserManagement:
    """Test user CRUD operations."""

    @pytest.mark.asyncio
    async def test_create_user(self, auth_service, test_db):
        """Test user creation."""
        async with test_db() as session:
            create_request = UserCreateRequest(
                email="test@example.com", account_type="member", roles=[]
            )
            response = await auth_service.create_user(
                session, create_request, creator_id="admin-id"
            )

            assert response.user.email == "test@example.com"
            assert response.user.account_type == "member"
            assert len(response.temporary_password) >= 12
            assert response.email_sent is False

    @pytest.mark.asyncio
    async def test_create_duplicate_user(self, auth_service, test_db):
        """Test creating user with duplicate email."""
        async with test_db() as session:
            create_request = UserCreateRequest(
                email="admin@example.com", account_type="member", roles=[]
            )

            with pytest.raises(ValueError, match="already exists"):
                await auth_service.create_user(
                    session, create_request, creator_id="admin-id"
                )

    @pytest.mark.asyncio
    async def test_list_users(self, auth_service, test_db):
        """Test listing users."""
        async with test_db() as session:
            users = await auth_service.list_users(session)

            assert len(users) >= 1
            assert any(u.email == "admin@example.com" for u in users)

    @pytest.mark.asyncio
    async def test_get_user(self, auth_service, test_db):
        """Test getting user by ID."""
        async with test_db() as session:
            # Get admin user
            user = await auth_service.get_user(
                session, "00000000-0000-0000-0000-000000000001"
            )

            assert user is not None
            assert user.email == "admin@example.com"

    @pytest.mark.asyncio
    async def test_update_user(self, auth_service, test_db):
        """Test updating user."""
        async with test_db() as session:
            # Create user first
            create_request = UserCreateRequest(
                email="updatetest@example.com", account_type="member", roles=[]
            )
            create_response = await auth_service.create_user(
                session, create_request, creator_id="admin-id"
            )
            user_id = create_response.user.id

        async with test_db() as session:
            # Update user
            update_request = UserUpdateRequest(
                account_type="document_manager", roles=[]
            )
            updated = await auth_service.update_user(session, user_id, update_request)

            assert updated.account_type == "document_manager"

    @pytest.mark.asyncio
    async def test_delete_user(self, auth_service, test_db):
        """Test deleting user."""
        async with test_db() as session:
            # Create user first
            create_request = UserCreateRequest(
                email="deletetest@example.com", account_type="member", roles=[]
            )
            create_response = await auth_service.create_user(
                session, create_request, creator_id="admin-id"
            )
            user_id = create_response.user.id

        async with test_db() as session:
            # Delete user
            await auth_service.delete_user(session, user_id)

            # User should not exist
            user = await auth_service.get_user(session, user_id)
            assert user is None

    @pytest.mark.asyncio
    async def test_cannot_delete_last_admin(self, auth_service, test_db):
        """Test that last admin cannot be deleted."""
        async with test_db() as session:
            with pytest.raises(ValueError, match="last admin"):
                await auth_service.delete_user(
                    session, "00000000-0000-0000-0000-000000000001"
                )


class TestRoleManagement:
    """Test role CRUD operations."""

    @pytest.mark.asyncio
    async def test_create_role(self, auth_service, test_db):
        """Test role creation."""
        async with test_db() as session:
            create_request = RoleCreateRequest(
                name="Engineering", description="Engineering team"
            )
            role = await auth_service.create_role(
                session, create_request, creator_id="admin-id"
            )

            assert role.name == "Engineering"
            assert role.description == "Engineering team"

    @pytest.mark.asyncio
    async def test_create_duplicate_role(self, auth_service, test_db):
        """Test creating role with duplicate name."""
        async with test_db() as session:
            create_request = RoleCreateRequest(
                name="Marketing", description="Marketing team"
            )
            await auth_service.create_role(
                session, create_request, creator_id="admin-id"
            )

            # Try to create duplicate
            with pytest.raises(ValueError, match="already exists"):
                await auth_service.create_role(
                    session, create_request, creator_id="admin-id"
                )

    @pytest.mark.asyncio
    async def test_list_roles(self, auth_service, test_db):
        """Test listing roles."""
        async with test_db() as session:
            # Create some roles
            await auth_service.create_role(
                session,
                RoleCreateRequest(name="HR", description="Human Resources"),
                creator_id="admin-id",
            )
            await auth_service.create_role(
                session,
                RoleCreateRequest(name="Sales", description="Sales team"),
                creator_id="admin-id",
            )

            roles = await auth_service.list_roles(session)
            assert len(roles) >= 2

    @pytest.mark.asyncio
    async def test_delete_role(self, auth_service, test_db):
        """Test deleting role."""
        async with test_db() as session:
            # Create role first
            create_request = RoleCreateRequest(
                name="TempRole", description="Temporary"
            )
            role = await auth_service.create_role(
                session, create_request, creator_id="admin-id"
            )
            role_id = role.id

        async with test_db() as session:
            # Delete role
            await auth_service.delete_role(session, role_id)

            # Role should not exist
            role = await auth_service.get_role(session, role_id)
            assert role is None


class TestUserWithRoles:
    """Test user and role integration."""

    @pytest.mark.asyncio
    async def test_create_user_with_role(self, auth_service, test_db):
        """Test creating user with assigned role."""
        async with test_db() as session:
            # Create role first
            role = await auth_service.create_role(
                session,
                RoleCreateRequest(name="Design", description="Design team"),
                creator_id="admin-id",
            )

            # Create user with role
            create_request = UserCreateRequest(
                email="designer@example.com",
                account_type="document_manager",
                roles=["Design"],
            )
            response = await auth_service.create_user(
                session, create_request, creator_id="admin-id"
            )

            assert "Design" in response.user.roles

    @pytest.mark.asyncio
    async def test_create_user_with_invalid_role(self, auth_service, test_db):
        """Test creating user with non-existent role."""
        async with test_db() as session:
            create_request = UserCreateRequest(
                email="test@example.com",
                account_type="member",
                roles=["NonExistentRole"],
            )

            with pytest.raises(ValueError, match="Invalid roles"):
                await auth_service.create_user(
                    session, create_request, creator_id="admin-id"
                )
