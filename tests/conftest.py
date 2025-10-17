import asyncio
import signal
import tempfile
from collections.abc import AsyncGenerator, Callable, Generator
from contextlib import asynccontextmanager

import httpx
import pytest
import pytest_asyncio

from dive_mcp_host.host.tools import ServerConfig


@pytest.fixture
def sqlite_uri() -> Generator[str, None, None]:
    """Create a temporary SQLite URI."""
    with tempfile.NamedTemporaryFile(
        prefix="testServiceConfig_", suffix=".json"
    ) as service_config_file:
        yield f"sqlite:///{service_config_file.name}"


@pytest.fixture
def echo_tool_stdio_config() -> dict[str, ServerConfig]:  # noqa: D103
    return {
        "echo": ServerConfig(
            name="echo",
            command="python3",
            args=[
                "-m",
                "dive_mcp_host.host.tools.echo",
                "--transport=stdio",
            ],
            transport="stdio",
        ),
    }


@pytest.fixture
def echo_tool_local_sse_config(
    unused_tcp_port_factory: Callable[[], int],
) -> dict[str, ServerConfig]:
    """Echo Local SSE server configuration."""
    port = unused_tcp_port_factory()
    return {
        "echo": ServerConfig(
            name="echo",
            command="python3",
            args=[
                "-m",
                "dive_mcp_host.host.tools.echo",
                "--transport=sse",
                "--host=localhost",
                f"--port={port}",
            ],
            transport="sse",
            url=f"http://localhost:{port}/sse",
        ),
    }


@pytest_asyncio.fixture
@asynccontextmanager
async def echo_tool_sse_server(
    unused_tcp_port_factory: Callable[[], int],
) -> AsyncGenerator[tuple[int, dict[str, ServerConfig]], None]:
    """Start the echo tool SSE server."""
    port = unused_tcp_port_factory()
    proc = await asyncio.create_subprocess_exec(
        "python3",
        "-m",
        "dive_mcp_host.host.tools.echo",
        "--transport=sse",
        "--host=localhost",
        f"--port={port}",
    )
    
    # Add timeout to prevent infinite hanging
    import time
    MAX_WAIT_TIME = 30  # 30 seconds max
    wait_start = time.time()
    
    while True:
        elapsed = time.time() - wait_start
        if elapsed > MAX_WAIT_TIME:
            raise TimeoutError(f"SSE server failed to start within {MAX_WAIT_TIME} seconds")
            
        try:
            async with asyncio.timeout(2):  # 2-second timeout per attempt
                _ = await httpx.AsyncClient().get(f"http://localhost:{port}/xxxx")
            break
        except httpx.HTTPStatusError:
            break
        except (asyncio.TimeoutError, httpx.ConnectError):
            # Expected errors while server is starting up
            await asyncio.sleep(0.1)
        except Exception as e:
            # Unexpected errors - log and continue for a bit, then fail
            if elapsed > 5:  # If we've been trying for 5+ seconds, something's wrong
                raise RuntimeError(f"Unexpected error starting SSE server: {e}") from e
            await asyncio.sleep(0.1)
    
    try:
        yield (
            port,
            {
                "echo": ServerConfig(
                    name="echo", url=f"http://localhost:{port}/sse", transport="sse"
                )
            },
        )
    finally:
        # Cross-platform subprocess termination
        try:
            # Try graceful termination first
            if hasattr(signal, 'SIGTERM'):
                proc.send_signal(signal.SIGTERM)
            else:
                proc.terminate()
            
            # Wait for graceful shutdown
            try:
                await asyncio.wait_for(proc.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                # Force kill if graceful termination fails
                if hasattr(signal, 'SIGKILL'):
                    proc.send_signal(signal.SIGKILL)
                else:
                    # Windows doesn't have SIGKILL, use kill() method
                    proc.kill()
                await proc.wait()
        except Exception:
            # Ensure process is terminated even if cleanup fails
            try:
                proc.kill()
                await proc.wait()
            except Exception:
                pass
