"""Debug version of conftest.py with enhanced logging to diagnose hanging issues."""

import asyncio
import logging
import signal
import tempfile
import time
from collections.abc import AsyncGenerator, Callable, Generator
from contextlib import asynccontextmanager

import httpx
import pytest
import pytest_asyncio

from dive_mcp_host.host.tools import ServerConfig

# Enable debug logging for this module
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)


@pytest_asyncio.fixture
@asynccontextmanager
async def debug_echo_tool_sse_server(
    unused_tcp_port_factory: Callable[[], int],
) -> AsyncGenerator[tuple[int, dict[str, ServerConfig]], None]:
    """Debug version of echo_tool_sse_server with enhanced logging."""
    port = unused_tcp_port_factory()
    logger.debug(f"DEBUG: Starting SSE server on port {port}")
    
    start_time = time.time()
    proc = await asyncio.create_subprocess_exec(
        "python3",
        "-m",
        "dive_mcp_host.host.tools.echo",
        "--transport=sse",
        "--host=localhost",
        f"--port={port}",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    logger.debug(f"DEBUG: Subprocess created with PID: {proc.pid}")
    
    # Add timeout to the waiting loop to prevent infinite hanging
    MAX_WAIT_TIME = 30  # 30 seconds max
    wait_start = time.time()
    attempt = 0
    
    while True:
        elapsed = time.time() - wait_start
        if elapsed > MAX_WAIT_TIME:
            logger.error(f"DEBUG: Timeout after {elapsed:.1f}s waiting for server to start")
            break
            
        attempt += 1
        logger.debug(f"DEBUG: Connection attempt {attempt} (elapsed: {elapsed:.1f}s)")
        
        try:
            async with asyncio.timeout(2):  # 2-second timeout per attempt
                response = await httpx.AsyncClient().get(f"http://localhost:{port}/xxxx")
                logger.debug(f"DEBUG: Got response: {response.status_code}")
            break
        except httpx.HTTPStatusError as e:
            logger.debug(f"DEBUG: Got HTTP status error (expected): {e.response.status_code}")
            break
        except asyncio.TimeoutError:
            logger.debug(f"DEBUG: Timeout on connection attempt {attempt}")
        except httpx.ConnectError as e:
            logger.debug(f"DEBUG: Connection error (server not ready): {e}")
        except Exception as e:
            logger.debug(f"DEBUG: Unexpected error: {type(e).__name__}: {e}")
        
        await asyncio.sleep(0.2)
    
    logger.debug(f"DEBUG: Server startup completed in {time.time() - start_time:.1f}s")
    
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
        logger.debug(f"DEBUG: Starting cleanup for PID {proc.pid}")
        
        # Try graceful termination first
        try:
            if hasattr(signal, 'SIGTERM'):
                logger.debug("DEBUG: Sending SIGTERM")
                proc.send_signal(signal.SIGTERM)
            else:
                logger.debug("DEBUG: SIGTERM not available, using terminate()")
                proc.terminate()
            
            # Wait for graceful shutdown
            try:
                await asyncio.wait_for(proc.wait(), timeout=5.0)
                logger.debug("DEBUG: Process terminated gracefully")
            except asyncio.TimeoutError:
                logger.debug("DEBUG: Graceful termination timeout, forcing kill")
                
                # Force kill if graceful termination fails
                if hasattr(signal, 'SIGKILL'):
                    logger.debug("DEBUG: Sending SIGKILL")
                    proc.send_signal(signal.SIGKILL)
                else:
                    logger.debug("DEBUG: SIGKILL not available (Windows), using kill()")
                    proc.kill()
                
                await asyncio.wait_for(proc.wait(), timeout=5.0)
                logger.debug("DEBUG: Process killed successfully")
                
        except Exception as e:
            logger.error(f"DEBUG: Error during cleanup: {type(e).__name__}: {e}")
            # Get subprocess output for debugging
            if proc.stdout and proc.stderr:
                try:
                    stdout, stderr = await proc.communicate()
                    logger.error(f"DEBUG: Subprocess stdout: {stdout.decode()}")
                    logger.error(f"DEBUG: Subprocess stderr: {stderr.decode()}")
                except Exception:
                    pass


@pytest.mark.asyncio
async def test_debug_tool_manager_sse(
    unused_tcp_port_factory: Callable[[], int],
) -> None:
    """Debug version of test_tool_manager_sse with enhanced logging."""
    logger.debug("DEBUG: Starting test_debug_tool_manager_sse")
    
    try:
        async with debug_echo_tool_sse_server(unused_tcp_port_factory) as (port, configs):
            logger.debug(f"DEBUG: SSE server started on port {port}")
            
            from dive_mcp_host.host.tools import ToolManager
            
            logger.debug("DEBUG: Creating ToolManager")
            async with ToolManager(configs) as tool_manager:
                logger.debug("DEBUG: Waiting for tool_manager initialization...")
                
                # Add timeout to prevent infinite waiting
                try:
                    await asyncio.wait_for(tool_manager.initialized_event.wait(), timeout=30)
                    logger.debug("DEBUG: ToolManager initialized successfully")
                except asyncio.TimeoutError:
                    logger.error("DEBUG: ToolManager initialization timeout after 30s")
                    raise
                
                tools = tool_manager.langchain_tools()
                logger.debug(f"DEBUG: Got {len(tools)} tools: {[t.name for t in tools]}")
                
                if len(tools) == 0:
                    logger.error("DEBUG: No tools available - checking server info")
                    for name, info in tool_manager.mcp_server_info.items():
                        logger.error(f"DEBUG: Server {name}: status={info.client_status}, error={info.error}")
                    return
                
                # Test tool execution
                for tool in tools:
                    logger.debug(f"DEBUG: Testing tool {tool.name}")
                    from langchain_core.messages import ToolCall
                    result = await tool.ainvoke(
                        ToolCall(
                            name=tool.name,
                            id="123",
                            args={"message": "Hello, world!"},
                            type="tool_call",
                        ),
                    )
                    logger.debug(f"DEBUG: Tool {tool.name} result: {result}")
                
                logger.debug("DEBUG: Test completed successfully")
                
    except Exception as e:
        logger.error(f"DEBUG: Test failed with error: {type(e).__name__}: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    # Allow running this debug test directly
    import pytest
    pytest.main([__file__, "-v", "-s"])