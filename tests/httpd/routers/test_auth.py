"""Tests for authentication and authorization endpoints."""

import os
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from dive_mcp_host.httpd.app import DiveHostAPI

# Set JWT_SECRET_KEY and temp admin password for testing
os.environ["JWT_SECRET_KEY"] = "test-secret-key-for-testing"
os.environ["TEMP_ADMIN_PASSWORD"] = "test-temp-admin-password"


def create_first_admin(client: TestClient) -> tuple[str, str]:
    """Helper to create first admin user during tests.

    Returns:
        Tuple of (token, user_email)
    """
    # Login with temp password to get signup token
    temp_login = client.post(
        "/api/auth/login",
        json={"email": "any@email.com", "password": "test-temp-admin-password"},
    )
    assert temp_login.status_code == 200
    login_data = temp_login.json()
    assert login_data["first_user"] is True
    assert "signup_token" in login_data
    signup_token = login_data["signup_token"]

    # Create first admin user with signup token
    response = client.post(
        "/api/auth/first-user-signup",
        json={
            "organization_name": "Test Org",
            "email": "admin@example.com",
            "password": "admin123!",
            "signup_token": signup_token,
        },
    )
    assert response.status_code == 200
    data = response.json()
    return data["token"], data["user"]["email"]


class TestAuthenticationEndpoints:
    """Test authentication endpoints."""

    def test_first_user_login_with_temp_password(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test that temp password works when no users exist."""
        client, _ = test_client

        response = client.post(
            "/api/auth/login",
            json={"email": "any@email.com", "password": "test-temp-admin-password"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["first_user"] is True
        assert data["user"] is None
        assert data["token"] == ""
        assert "signup_token" in data
        assert data["signup_token"] != ""

    def test_first_user_signup(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test first user signup flow with two-step process."""
        client, _ = test_client

        # Step 1: Login with temp password to get signup token
        temp_login = client.post(
            "/api/auth/login",
            json={"email": "any@email.com", "password": "test-temp-admin-password"},
        )
        assert temp_login.status_code == 200
        login_data = temp_login.json()
        assert login_data["first_user"] is True
        assert "signup_token" in login_data
        signup_token = login_data["signup_token"]

        # Step 2: Create first admin user with signup token
        response = client.post(
            "/api/auth/first-user-signup",
            json={
                "organization_name": "Test Organization",
                "email": "admin@example.com",
                "password": "SecurePassword123!",
                "signup_token": signup_token,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert "token" in data
        assert "user" in data
        assert data["user"]["email"] == "admin@example.com"
        assert data["user"]["account_type"] == "admin"
        assert data["user"]["is_temporary_password"] is False
        assert data["first_user"] is False

    def test_temp_password_disabled_after_first_user(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test that temp password doesn't work after first user created."""
        client, _ = test_client

        # Create first user
        create_first_admin(client)

        # Try to use temp password again
        response = client.post(
            "/api/auth/login",
            json={"email": "any@email.com", "password": "test-temp-admin-password"},
        )

        assert response.status_code == 401

    def test_login_with_created_admin(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test login with created admin credentials."""
        client, _ = test_client

        # Create first user
        create_first_admin(client)

        # Now login normally
        response = client.post(
            "/api/auth/login",
            json={"email": "admin@example.com", "password": "admin123!"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "token" in data
        assert "user" in data
        assert data["user"]["email"] == "admin@example.com"
        assert data["user"]["account_type"] == "admin"
        assert data["requires_password_change"] is False

    def test_login_with_invalid_credentials(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test login with invalid credentials."""
        client, _ = test_client

        # Create first user
        create_first_admin(client)

        response = client.post(
            "/api/auth/login",
            json={"email": "admin@example.com", "password": "wrongpassword"},
        )

        assert response.status_code == 401
        assert "detail" in response.json()

    def test_login_with_nonexistent_user(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test login with non-existent user."""
        client, _ = test_client

        # Create first user
        create_first_admin(client)

        response = client.post(
            "/api/auth/login",
            json={"email": "nonexistent@example.com", "password": "password123"},
        )

        assert response.status_code == 401

    def test_get_current_user(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test getting current user info."""
        client, _ = test_client

        # Create first user
        token, _ = create_first_admin(client)

        # Get current user
        response = client.get(
            "/api/auth/me", headers={"Authorization": f"Bearer {token}"}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["email"] == "admin@example.com"
        assert data["account_type"] == "admin"

    def test_get_current_user_without_token(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test getting current user without token."""
        client, _ = test_client

        response = client.get("/api/auth/me")

        assert response.status_code == 401

    def test_change_password(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test password change."""
        client, _ = test_client

        # Create first user and get token
        token, _ = create_first_admin(client)

        # Change password
        response = client.post(
            "/api/auth/change-password",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "current_password": "admin123!",
                "new_password": "NewSecurePassword123!",
            },
        )

        assert response.status_code == 200

        # Old token should be invalidated, try to use it
        response = client.get(
            "/api/auth/me", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 401

        # Login with new password
        login_response = client.post(
            "/api/auth/login",
            json={"email": "admin@example.com", "password": "NewSecurePassword123!"},
        )
        assert login_response.status_code == 200
        # Password was changed, so no longer temporary
        assert login_response.json()["requires_password_change"] is False

    def test_change_password_with_wrong_current(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test password change with wrong current password."""
        client, _ = test_client

        # Create first user and get token
        token, _ = create_first_admin(client)

        # Try to change with wrong current password
        response = client.post(
            "/api/auth/change-password",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "current_password": "WrongPassword",
                "new_password": "NewSecurePassword123!",
            },
        )

        assert response.status_code == 400

    def test_logout(self, test_client: tuple[TestClient, DiveHostAPI]) -> None:
        """Test logout."""
        client, _ = test_client

        # Create first user and get token
        token, _ = create_first_admin(client)

        # Logout
        response = client.post(
            "/api/auth/logout", headers={"Authorization": f"Bearer {token}"}
        )

        assert response.status_code == 200

        # Token should be invalidated
        response = client.get(
            "/api/auth/me", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 401


class TestUserManagementEndpoints:
    """Test user management endpoints (admin only)."""

    def test_list_users_as_admin(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test listing users as admin."""
        client, _ = test_client

        # Create first user and get token
        token, _ = create_first_admin(client)

        # List users
        response = client.get(
            "/api/users", headers={"Authorization": f"Bearer {token}"}
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) >= 1  # At least the admin user

    def test_create_user_as_admin(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test creating a user as admin."""
        client, _ = test_client

        # Create first user and get token
        token, _ = create_first_admin(client)

        # Create user
        response = client.post(
            "/api/users",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "email": "testuser@example.com",
                "account_type": "member",
                "roles": [],
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert "user" in data
        assert "temporary_password" in data
        assert data["user"]["email"] == "testuser@example.com"
        assert data["user"]["account_type"] == "member"
        assert len(data["temporary_password"]) >= 12

        # Should be able to login with temporary password
        login_response = client.post(
            "/api/auth/login",
            json={
                "email": "testuser@example.com",
                "password": data["temporary_password"],
            },
        )
        assert login_response.status_code == 200
        assert login_response.json()["requires_password_change"] is True

    def test_create_duplicate_user(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test creating a user with duplicate email."""
        client, _ = test_client

        # Create first user and get token
        token, _ = create_first_admin(client)

        # Try to create user with admin email
        response = client.post(
            "/api/users",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "email": "admin@example.com",
                "account_type": "member",
                "roles": [],
            },
        )

        assert response.status_code == 400
        assert "already exists" in response.json()["detail"].lower()

    def test_update_user_as_admin(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test updating a user as admin."""
        client, _ = test_client

        # Create first user and get token
        token, _ = create_first_admin(client)

        # Create user first
        create_response = client.post(
            "/api/users",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "email": "updatetest@example.com",
                "account_type": "member",
                "roles": [],
            },
        )
        user_id = create_response.json()["user"]["id"]

        # Update user
        response = client.put(
            f"/api/users/{user_id}",
            headers={"Authorization": f"Bearer {token}"},
            json={"account_type": "document_manager", "roles": []},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["account_type"] == "document_manager"

    def test_delete_user_as_admin(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test deleting a user as admin."""
        client, _ = test_client

        # Create first user and get token
        token, _ = create_first_admin(client)

        # Create user first
        create_response = client.post(
            "/api/users",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "email": "deletetest@example.com",
                "account_type": "member",
                "roles": [],
            },
        )
        user_id = create_response.json()["user"]["id"]

        # Delete user
        response = client.delete(
            f"/api/users/{user_id}", headers={"Authorization": f"Bearer {token}"}
        )

        assert response.status_code == 200

        # User should not exist anymore
        response = client.get(
            f"/api/users/{user_id}", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 404

    def test_cannot_delete_last_admin(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test that last admin cannot be deleted."""
        client, _ = test_client

        # Create first user and get token
        token, _ = create_first_admin(client)

        # Get admin ID
        me_response = client.get(
            "/api/auth/me", headers={"Authorization": f"Bearer {token}"}
        )
        admin_id = me_response.json()["id"]

        # Try to delete admin (should fail as it's the only admin)
        response = client.delete(
            f"/api/users/{admin_id}", headers={"Authorization": f"Bearer {token}"}
        )

        assert response.status_code == 400
        assert "last admin" in response.json()["detail"].lower()

    def test_user_operations_require_admin(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test that user operations require admin privileges."""
        client, _ = test_client

        # Create first user and get token
        admin_token, _ = create_first_admin(client)

        create_response = client.post(
            "/api/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "member@example.com",
                "account_type": "member",
                "roles": [],
            },
        )
        temp_password = create_response.json()["temporary_password"]

        # Login as member
        member_login = client.post(
            "/api/auth/login",
            json={"email": "member@example.com", "password": temp_password},
        )
        member_token = member_login.json()["token"]

        # Try to list users as member (should fail)
        response = client.get(
            "/api/users", headers={"Authorization": f"Bearer {member_token}"}
        )
        assert response.status_code == 403


class TestRoleManagementEndpoints:
    """Test role management endpoints."""

    def test_list_roles(self, test_client: tuple[TestClient, DiveHostAPI]) -> None:
        """Test listing roles (available to all authenticated users)."""
        client, _ = test_client

        # Create first user and get token
        token, _ = create_first_admin(client)

        # List roles
        response = client.get(
            "/api/roles", headers={"Authorization": f"Bearer {token}"}
        )

        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)

    def test_create_role_as_admin(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test creating a role as admin."""
        client, _ = test_client

        # Create first user and get token
        token, _ = create_first_admin(client)

        # Create role
        response = client.post(
            "/api/roles",
            headers={"Authorization": f"Bearer {token}"},
            json={"name": "Engineering", "description": "Engineering team"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "Engineering"
        assert data["description"] == "Engineering team"

    def test_create_duplicate_role(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test creating a role with duplicate name."""
        client, _ = test_client

        # Create first user and get token
        token, _ = create_first_admin(client)

        # Create role
        client.post(
            "/api/roles",
            headers={"Authorization": f"Bearer {token}"},
            json={"name": "HR", "description": "Human Resources"},
        )

        # Try to create duplicate
        response = client.post(
            "/api/roles",
            headers={"Authorization": f"Bearer {token}"},
            json={"name": "HR", "description": "Different description"},
        )

        assert response.status_code == 400
        assert "already exists" in response.json()["detail"].lower()

    def test_update_role_as_admin(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test updating a role as admin."""
        client, _ = test_client

        # Create first user and get token
        token, _ = create_first_admin(client)

        # Create role
        create_response = client.post(
            "/api/roles",
            headers={"Authorization": f"Bearer {token}"},
            json={"name": "Sales", "description": "Sales team"},
        )
        role_id = create_response.json()["id"]

        # Update role
        response = client.put(
            f"/api/roles/{role_id}",
            headers={"Authorization": f"Bearer {token}"},
            json={"description": "Updated sales team description"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["description"] == "Updated sales team description"

    def test_delete_role_as_admin(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test deleting a role as admin."""
        client, _ = test_client

        # Create first user and get token
        token, _ = create_first_admin(client)

        # Create role
        create_response = client.post(
            "/api/roles",
            headers={"Authorization": f"Bearer {token}"},
            json={"name": "TempRole", "description": "Temporary role"},
        )
        role_id = create_response.json()["id"]

        # Delete role
        response = client.delete(
            f"/api/roles/{role_id}", headers={"Authorization": f"Bearer {token}"}
        )

        assert response.status_code == 200

        # Role should not exist anymore
        response = client.get(
            f"/api/roles/{role_id}", headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 404

    def test_role_create_delete_require_admin(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test that role create/update/delete require admin privileges."""
        client, _ = test_client

        # Create first user and get token
        admin_token, _ = create_first_admin(client)

        create_response = client.post(
            "/api/users",
            headers={"Authorization": f"Bearer {admin_token}"},
            json={
                "email": "member2@example.com",
                "account_type": "member",
                "roles": [],
            },
        )
        temp_password = create_response.json()["temporary_password"]

        # Login as member
        member_login = client.post(
            "/api/auth/login",
            json={"email": "member2@example.com", "password": temp_password},
        )
        member_token = member_login.json()["token"]

        # Try to create role as member (should fail)
        response = client.post(
            "/api/roles",
            headers={"Authorization": f"Bearer {member_token}"},
            json={"name": "TestRole", "description": "Test"},
        )
        assert response.status_code == 403


class TestUserWithRoles:
    """Test user creation with roles."""

    def test_create_user_with_roles(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test creating a user with roles."""
        client, _ = test_client

        # Create first user and get token
        token, _ = create_first_admin(client)

        # Create role first
        role_response = client.post(
            "/api/roles",
            headers={"Authorization": f"Bearer {token}"},
            json={"name": "Marketing", "description": "Marketing team"},
        )
        assert role_response.status_code == 200

        # Create user with role
        response = client.post(
            "/api/users",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "email": "marketer@example.com",
                "account_type": "document_manager",
                "roles": ["Marketing"],
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert "Marketing" in data["user"]["roles"]

    def test_create_user_with_invalid_role(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test creating a user with non-existent role."""
        client, _ = test_client

        # Create first user and get token
        token, _ = create_first_admin(client)

        # Try to create user with invalid role
        response = client.post(
            "/api/users",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "email": "test@example.com",
                "account_type": "member",
                "roles": ["NonExistentRole"],
            },
        )

        assert response.status_code == 400
        assert "invalid roles" in response.json()["detail"].lower()
