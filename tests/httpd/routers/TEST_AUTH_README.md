# Authentication Tests

This directory contains comprehensive tests for the authentication and authorization system.

## Test Files

### `test_auth.py`
API endpoint tests for authentication, user management, and role management.

**Test Classes:**
- `TestAuthenticationEndpoints` - Login, logout, password change, current user
- `TestUserManagementEndpoints` - User CRUD operations (admin only)
- `TestRoleManagementEndpoints` - Role CRUD operations
- `TestUserWithRoles` - Integration tests for users with assigned roles

### `../services/test_auth_service.py`
Unit tests for the `AuthService` class.

**Test Classes:**
- `TestPasswordHashing` - Password hashing and verification
- `TestJWTGeneration` - JWT token generation and validation
- `TestLoginLogout` - Login and logout functionality
- `TestPasswordChange` - Password change operations
- `TestUserManagement` - User CRUD service methods
- `TestRoleManagement` - Role CRUD service methods
- `TestUserWithRoles` - User-role integration

## Running Tests

### Run all authentication tests:
```bash
cd Dive/mcp-host
pytest tests/httpd/routers/test_auth.py -v
pytest tests/httpd/services/test_auth_service.py -v
```

### Run specific test class:
```bash
pytest tests/httpd/routers/test_auth.py::TestAuthenticationEndpoints -v
pytest tests/httpd/services/test_auth_service.py::TestPasswordHashing -v
```

### Run specific test:
```bash
pytest tests/httpd/routers/test_auth.py::TestAuthenticationEndpoints::test_login_with_default_admin -v
```

### Run with coverage:
```bash
pytest tests/httpd/routers/test_auth.py --cov=dive_mcp_host.httpd.routers.auth --cov-report=html
pytest tests/httpd/services/test_auth_service.py --cov=dive_mcp_host.httpd.services.auth_service --cov-report=html
```

## Test Coverage

### API Endpoints (`test_auth.py`)
✅ Authentication:
- Login with valid credentials
- Login with invalid credentials
- Login with non-existent user
- Get current user info
- Get current user without token
- Change password
- Change password with wrong current password
- Logout

✅ User Management (Admin Only):
- List users
- Create user
- Create duplicate user
- Update user
- Delete user
- Cannot delete last admin
- Non-admin cannot perform user operations

✅ Role Management:
- List roles (all authenticated users)
- Create role (admin only)
- Create duplicate role
- Update role (admin only)
- Delete role (admin only)
- Non-admin cannot create/update/delete roles

✅ User-Role Integration:
- Create user with roles
- Create user with invalid role

### Service Layer (`test_auth_service.py`)
✅ Password Operations:
- Hash password
- Verify password
- Generate temporary password

✅ JWT Operations:
- Generate JWT token with correct claims

✅ Authentication:
- Successful login
- Login with invalid password
- Login with non-existent user
- Logout
- Verify token

✅ Password Change:
- Change password successfully
- Change password with wrong current password
- Sessions invalidated after password change

✅ User CRUD:
- Create user
- Create duplicate user
- List users
- Get user by ID
- Update user
- Delete user
- Cannot delete last admin

✅ Role CRUD:
- Create role
- Create duplicate role
- List roles
- Delete role

✅ User-Role Integration:
- Create user with valid roles
- Create user with invalid roles
- Update user roles

## Test Data

### Default Admin Account
- Email: `admin@localhost`
- Password: `Admin123!`
- Account Type: `admin`
- Roles: `[]`
- Temporary Password: `True`
- ID: `00000000-0000-0000-0000-000000000001`

### JWT Secret (Test Only)
```
JWT_SECRET_KEY=test-secret-key-for-testing
```

## Test Fixtures

### `test_client` (from `conftest.py`)
Provides a FastAPI `TestClient` with:
- Temporary SQLite database
- All tables created via migrations
- Default admin user inserted
- Service configuration loaded

### `test_db` (in `test_auth_service.py`)
Provides:
- In-memory SQLite database
- Async session factory
- Default admin user pre-inserted

### `auth_service` (in `test_auth_service.py`)
Provides:
- Configured `AuthService` instance
- Test JWT secret key

## Expected Test Results

All tests should pass with the authentication system fully functional:

```
tests/httpd/routers/test_auth.py::TestAuthenticationEndpoints::test_login_with_default_admin PASSED
tests/httpd/routers/test_auth.py::TestAuthenticationEndpoints::test_login_with_invalid_credentials PASSED
tests/httpd/routers/test_auth.py::TestAuthenticationEndpoints::test_get_current_user PASSED
tests/httpd/routers/test_auth.py::TestAuthenticationEndpoints::test_change_password PASSED
tests/httpd/routers/test_auth.py::TestUserManagementEndpoints::test_create_user_as_admin PASSED
tests/httpd/routers/test_auth.py::TestRoleManagementEndpoints::test_create_role_as_admin PASSED
...

===== 30+ tests passed =====
```

## Common Issues

### 1. JWT_SECRET_KEY Not Set
**Error:** `ValueError: JWT_SECRET_KEY environment variable not set`

**Solution:** The test files automatically set this, but if running manually:
```bash
export JWT_SECRET_KEY=test-secret-key-for-testing
pytest tests/httpd/routers/test_auth.py
```

### 2. Migration Not Run
**Error:** `sqlalchemy.exc.OperationalError: no such table: auth_users`

**Solution:** The fixtures handle this, but if testing manually:
```bash
dive_cli migrate
pytest tests/httpd/routers/test_auth.py
```

### 3. Import Errors
**Error:** `ModuleNotFoundError: No module named 'dive_mcp_host.httpd.routers.auth'`

**Solution:** Install package in development mode:
```bash
pip install -e ".[dev]"
```

## Adding New Tests

### 1. Add API Endpoint Test
```python
# In test_auth.py
class TestNewFeature:
    """Test description."""

    def test_new_endpoint(
        self, test_client: tuple[TestClient, DiveHostAPI]
    ) -> None:
        """Test new endpoint."""
        client, _ = test_client

        # Login as admin
        login_response = client.post(
            "/api/auth/login",
            json={"email": "admin@localhost", "password": "Admin123!"},
        )
        token = login_response.json()["token"]

        # Test your endpoint
        response = client.get(
            "/api/new-endpoint",
            headers={"Authorization": f"Bearer {token}"}
        )

        assert response.status_code == 200
```

### 2. Add Service Layer Test
```python
# In test_auth_service.py
class TestNewService:
    """Test description."""

    @pytest.mark.asyncio
    async def test_new_method(self, auth_service, test_db):
        """Test new service method."""
        async with test_db() as session:
            result = await auth_service.new_method(session, ...)
            assert result is not None
```

## Test Maintenance

- Update tests when API contracts change
- Add tests for new endpoints immediately
- Keep test data realistic
- Document test assumptions
- Run full test suite before committing

