import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from logging import getLogger

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware

from dive_mcp_host.httpd.conf.httpd_service import ServiceManager
from dive_mcp_host.httpd.middlewares import default_state, error_handler
from dive_mcp_host.httpd.routers.chat import chat
from dive_mcp_host.httpd.routers.config import config
from dive_mcp_host.httpd.routers.ingestion import ingestion
from dive_mcp_host.httpd.routers.model_verify import model_verify
from dive_mcp_host.httpd.routers.openai import openai
from dive_mcp_host.httpd.routers.tools import tools
from dive_mcp_host.httpd.routers.documents import router as documents_router
from dive_mcp_host.httpd.routers.auth import (
    audit_router,
    router as auth_router,
    roles_router,
    users_router,
)
from dive_mcp_host.httpd.routers.governance import governance_router
from dive_mcp_host.httpd.server import DiveHostAPI

logger = getLogger(__name__)


@asynccontextmanager
async def lifespan(app: DiveHostAPI) -> AsyncGenerator[None, None]:
    """Lifespan for the FastAPI app."""
    try:
        async with app.prepare():
            app.report_status()
            yield
    except Exception as e:
        logger.exception("Error in lifespan")
        app.report_status(error=str(e))
        yield
    finally:
        await app.cleanup()


def create_app(
    service_config_manager: ServiceManager,
) -> DiveHostAPI:
    """Create the FastAPI app."""
    app = DiveHostAPI(
        lifespan=lifespan,
        service_config_manager=service_config_manager,
        redirect_slashes=False,
    )
    app.add_exception_handler(Exception, error_handler)

    service_setting = service_config_manager.current_setting

    # Determine CORS origins (priority: config file > APP_URL env var > default)
    # Support multiple origins for flexibility
    cors_origins = []

    # Add config file CORS origin if specified
    if service_setting and service_setting.cors_origin:
        cors_origins.append(service_setting.cors_origin)

    # Add APP_URL environment variable (for email links)
    app_url = os.getenv("APP_URL")
    if app_url and app_url not in cors_origins:
        cors_origins.append(app_url)

    # Add default localhost if no origins specified
    if not cors_origins:
        cors_origins.append("http://localhost:7777")

    # Always ensure the default is included for local development
    if "http://localhost:7777" not in cors_origins:
        cors_origins.append("http://localhost:7777")

    logger.info(f"Enabling CORS for origins: {', '.join(cors_origins)}")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.add_middleware(BaseHTTPMiddleware, dispatch=default_state)

    # Authentication routers (no prefix, already included in router definition)
    app.include_router(auth_router)
    app.include_router(users_router)
    app.include_router(roles_router)
    app.include_router(audit_router)
    app.include_router(governance_router)

    # Existing routers
    app.include_router(openai, prefix="/v1/openai")
    app.include_router(chat, prefix="/api/chat")
    app.include_router(tools, prefix="/api/tools")
    app.include_router(config, prefix="/api/config")
    app.include_router(model_verify, prefix="/model_verify")
    app.include_router(ingestion, prefix="/api/ingestion")
    app.include_router(documents_router, prefix="/api/documents")

    # remote endpoints
    app.include_router(chat, prefix="/api/v1/mcp")

    return app
