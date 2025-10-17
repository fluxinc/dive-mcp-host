import sys
import tempfile
from collections.abc import AsyncGenerator, Generator
from dataclasses import dataclass
from pathlib import Path

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient
from pydantic import AnyUrl
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession

from dive_mcp_host.host.conf import CheckpointerConfig
from dive_mcp_host.host.conf.llm import LLMConfiguration
from dive_mcp_host.httpd.app import DiveHostAPI, create_app
from dive_mcp_host.httpd.conf.httpd_service import (
    ConfigLocation,
    DBConfig,
    ServiceConfig,
    ServiceManager,
)
from dive_mcp_host.httpd.conf.mcp_servers import Config, MCPServerConfig
from dive_mcp_host.httpd.database.migrate import db_migration
from dive_mcp_host.httpd.routers.models import ModelFullConfigs

TEST_CHAT_ID = "41a81e8c-ed6d-4d93-8988-c8763f7b3e30"


@dataclass(slots=True)
class ConfigFileNames:
    """Config file names."""

    service_config_file: str
    mcp_server_config_file: str
    model_config_file: str
    prompt_config_file: str
    command_alias_config_file: str


@pytest.fixture
def config_files() -> Generator[ConfigFileNames, None, None]:
    """Create config files."""
    # Use delete=False to avoid Windows permission issues
    with (
        tempfile.NamedTemporaryFile(
            prefix="testServiceConfig_", suffix=".json", delete=False
        ) as service_config_file,
        tempfile.NamedTemporaryFile(
            prefix="testMcpServerConfig_", suffix=".json", delete=False
        ) as mcp_server_config_file,
        tempfile.NamedTemporaryFile(
            prefix="testModelConfig_", suffix=".json", delete=False
        ) as model_config_file,
        tempfile.NamedTemporaryFile(suffix=".testCustomrules", delete=False) as prompt_config_file,
        tempfile.NamedTemporaryFile(
            prefix="testCommandAlias_", suffix=".json", delete=False
        ) as command_alias_file,
        tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as db_file,
        tempfile.TemporaryDirectory() as resource_dir,
    ):
        service_config_file.write(
            ServiceConfig(
                db=DBConfig(
                    uri=f"sqlite:///{db_file.name}",
                    async_uri=f"sqlite+aiosqlite:///{db_file.name}",
                ),
                checkpointer=CheckpointerConfig(
                    uri=AnyUrl(f"sqlite:///{db_file.name}"),
                ),
                config_location=ConfigLocation(
                    mcp_server_config_path=mcp_server_config_file.name,
                    model_config_path=model_config_file.name,
                    prompt_config_path=prompt_config_file.name,
                    command_alias_config_path=command_alias_file.name,
                ),
                resource_dir=Path(resource_dir),
            )
            .model_dump_json(by_alias=True)
            .encode("utf-8")
        )
        service_config_file.flush()
        service_config_file.close()  # Close file to allow other processes to read it

        mcp_server_config_file.write(
            Config(
                mcpServers={
                    "echo": MCPServerConfig(
                        transport="stdio",
                        command=sys.executable,  # Use current Python executable
                        args=[
                            "-m",
                            "dive_mcp_host.host.tools.echo",
                            "--transport=stdio",
                        ],
                        env={"NODE_ENV": "production"},
                    ),
                },
            )
            .model_dump_json(by_alias=True)
            .encode("utf-8")
        )
        mcp_server_config_file.flush()
        mcp_server_config_file.close()

        model_config_file.write(
            ModelFullConfigs.model_validate(
                {
                    "activeProvider": "dive",
                    "enableTools": True,
                    "configs": {
                        "dive": {
                            "modelProvider": "dive",
                            "model": "fake",
                            "configuration": LLMConfiguration(),
                        },
                    },
                }
            )
            .model_dump_json(by_alias=True)
            .encode("utf-8")
        )
        model_config_file.flush()
        model_config_file.close()

        prompt_config_file.write(b"testCustomrules")
        prompt_config_file.flush()
        prompt_config_file.close()

        # Create empty command alias config
        command_alias_file.write(b"{}")
        command_alias_file.flush()
        command_alias_file.close()

        # Store filenames before closing files
        config_filenames = ConfigFileNames(
            service_config_file=service_config_file.name,
            mcp_server_config_file=mcp_server_config_file.name,
            model_config_file=model_config_file.name,
            prompt_config_file=prompt_config_file.name,
            command_alias_config_file=command_alias_file.name,
        )

    try:
        yield config_filenames
    finally:
        # Manually clean up the temporary files
        import os
        for filename in [
            config_filenames.service_config_file,
            config_filenames.mcp_server_config_file,
            config_filenames.model_config_file,
            config_filenames.prompt_config_file,
            config_filenames.command_alias_config_file,
            db_file.name,
        ]:
            try:
                os.unlink(filename)
            except (FileNotFoundError, PermissionError):
                pass  # File might already be deleted or locked


@pytest_asyncio.fixture
async def test_client(
    config_files: ConfigFileNames,
) -> AsyncGenerator[tuple[TestClient, DiveHostAPI], None]:
    """Create a test client with fake model.

    This fixture creates a test client with a DiveHostAPI instance. The DiveHostAPI
    instance can be used to mock methods and test router endpoints.
    The fixture yields both the test client and app instance to allow access to both
    during testing.

    Returns:
        A tuple of the test client and the app.
    """
    service_manager = ServiceManager(config_files.service_config_file)
    service_manager.initialize()
    
    # Run database migrations to create tables and insert default admin user
    db_migration(service_manager.current_setting.db.uri)
    
    app = create_app(service_manager)
    app.set_status_report_info(listen="127.0.0.1")
    app.set_listen_port(61990)
    
    # Use async context manager for proper async handling
    async with app.prepare():
        # Override the async database dependency for testing
        from dive_mcp_host.httpd.routers.auth import get_db_session, get_auth_service
        from dive_mcp_host.httpd.services.auth_service import AuthService
        import os

        async def override_get_db_session():
            # Use the same async engine as the app but within the test context
            async with app.db_sessionmaker() as session:
                yield session

        async def override_get_auth_service():
            # Use test environment variables for JWT and temp password
            jwt_secret = os.getenv("JWT_SECRET_KEY", "test-secret-key-for-testing")
            temp_password = os.getenv("TEMP_ADMIN_PASSWORD", "test-temp-admin-password")
            return AuthService(
                jwt_secret_key=jwt_secret,
                jwt_algorithm="HS256",
                temp_admin_password=temp_password,
            )

        app.dependency_overrides[get_db_session] = override_get_db_session
        app.dependency_overrides[get_auth_service] = override_get_auth_service

        with TestClient(app, raise_server_exceptions=False) as client:
            # create a simple chat
            client.get("/api/tools/initialized")
            client.post(
                "/api/chat", data={"message": "Hello, world!", "chatId": TEST_CHAT_ID, "sessionId": "test-session"}
            )

            yield client, app


