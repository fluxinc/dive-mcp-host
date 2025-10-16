"""Governance rule management API endpoints."""

import logging
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from dive_mcp_host.httpd.database.models import QueryInput
from dive_mcp_host.httpd.dependencies import get_app
from dive_mcp_host.httpd.routers.utils import ChatProcessor, EventStreamContextManager
from dive_mcp_host.httpd.server import DiveHostAPI

from ..database.auth_schemas import UserResponse
from ..routers.auth import get_db_session, require_admin
from ..services.governance_service import GovernanceService

logger = logging.getLogger(__name__)

governance_router = APIRouter(prefix="/api/governance", tags=["governance"])

# System prompt for governance chat sessions
GOVERNANCE_SYSTEM_PROMPT = """You are a governance rules assistant helping administrators create and manage system rules.

Your role is to:
1. Help users understand the rules that were extracted from their message
2. Explain any conflicts that were detected in clear, simple terms
3. Guide users through resolving conflicts or refining rules
4. Provide conversational, friendly responses

The user is working with governance rules for the role: {role}

When you receive information about extracted rules and conflicts:
- Summarize the rules in a clear, bulleted format
- Explain any conflicts in simple terms
- If there are conflicts, ask how the user would like to resolve them
- If there are no conflicts, confirm success and ask if they want to add more rules or commit them
- Be concise but helpful"""


class RuleChatRequest(BaseModel):
    """Request model for rule creation chat."""

    message: str = Field(min_length=1, description="User message about rules to create")
    role: str = Field(min_length=1, description="Role name for rule creation")
    chat_id: str | None = Field(None, description="Chat ID for continuing conversation")
    session_id: str = Field(description="Session ID for the chat")


class RuleChatResponse(BaseModel):
    """Response model for rule creation chat."""

    prompt: str = Field(description="Enhanced prompt with governance analysis")
    rules: list[dict[str, Any]] = Field(description="Extracted rules from message")
    conflicts: list[str] = Field(description="List of detected conflicts")
    has_conflicts: bool = Field(description="Whether conflicts were detected")


class TemporaryRulesResponse(BaseModel):
    """Response model for temporary rules."""

    role: str = Field(description="Role name")
    rules: list[dict[str, Any]] = Field(description="List of temporary rules")
    count: int = Field(description="Number of temporary rules")


class ApplyRulesResponse(BaseModel):
    """Response model for applying rules."""

    success: bool = Field(description="Whether rules were successfully applied")
    message: str = Field(description="Result message")
    applied_count: int = Field(description="Number of rules applied")


class ClearRulesResponse(BaseModel):
    """Response model for clearing temporary rules."""

    success: bool = Field(description="Whether rules were successfully cleared")
    message: str = Field(description="Result message")
    cleared_count: int = Field(description="Number of rules cleared")


@governance_router.post("/chat")
async def process_rule_chat(
    http_request: Request,
    body: Annotated[RuleChatRequest, Body()],
    app: DiveHostAPI = Depends(get_app),
    _admin: UserResponse = Depends(require_admin),
    _session: AsyncSession = Depends(get_db_session),
) -> StreamingResponse:
    """Process a chat message for rule creation.

    This endpoint:
    1. Receives user message about rules
    2. Calls MGL.governance() to analyze and extract rules
    3. Passes MGL analysis to AI for conversational response
    4. Streams AI response back to user

    Args:
        http_request: FastAPI request object.
        body: Chat request with message, role, and session info.
        app: DiveHostAPI instance.
        _admin: Current admin user (required).
        _session: Database session.

    Returns:
        StreamingResponse with AI conversation about rules.
    """
    try:
        # Step 1: Process through MGL to extract rules and detect conflicts
        mgl_result = await GovernanceService.process_rule_message(
            user_message=body.message,
            role=body.role,
        )

        # Step 2: Format MGL output for the AI
        mgl_analysis = f"""**User Input:** {body.message}

**Extracted Rules:** {len(mgl_result['rules'])} rule(s) identified
"""

        for i, rule in enumerate(mgl_result['rules'], 1):
            mgl_analysis += f"\n{i}. {rule['description']}"
            if rule.get('type'):
                mgl_analysis += f" (Type: {rule['type']})"

        if mgl_result['has_conflicts']:
            mgl_analysis += f"\n\n**⚠️ Conflicts Detected:** {len(mgl_result['conflicts'])} conflict(s)\n"
            for conflict in mgl_result['conflicts']:
                mgl_analysis += f"\n- {conflict}"
        else:
            mgl_analysis += "\n\n**✓ No Conflicts:** All rules are compatible."

        # Step 3: Create streaming response
        stream = EventStreamContextManager()
        response = stream.get_response()

        async def process() -> None:
            async with stream:
                processor = ChatProcessor(app, http_request.state, stream)

                # Pass the MGL analysis as the query input
                query_input = QueryInput(
                    text=mgl_analysis,
                    images=[],
                    documents=[]
                )

                await processor.handle_chat(
                    chat_id=body.chat_id,
                    query_input=query_input,
                    regenerate_message_id=None,
                    session_id=body.session_id,
                )

        stream.add_task(process)
        return response

    except Exception as e:
        logger.error(f"Error processing rule chat: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process rule message: {str(e)}",
        ) from e


@governance_router.get("/rules/temp/{role}", response_model=TemporaryRulesResponse)
async def get_temporary_rules(
    role: str,
    _admin: UserResponse = Depends(require_admin),
    _session: AsyncSession = Depends(get_db_session),
) -> TemporaryRulesResponse:
    """Get temporary rules for a role.

    Args:
        role: Role name to retrieve rules for.
        _admin: Current admin user (required).
        _session: Database session.

    Returns:
        TemporaryRulesResponse with list of temporary rules.
    """
    try:
        rules = await GovernanceService.get_temporary_rules(role)

        return TemporaryRulesResponse(
            role=role,
            rules=rules,
            count=len(rules),
        )

    except Exception as e:
        logger.error(f"Error retrieving temporary rules: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve temporary rules: {str(e)}",
        ) from e


@governance_router.post("/rules/apply/{role}", response_model=ApplyRulesResponse)
async def apply_rules(
    role: str,
    _admin: UserResponse = Depends(require_admin),
    _session: AsyncSession = Depends(get_db_session),
) -> ApplyRulesResponse:
    """Apply (commit) temporary rules for a role.

    Args:
        role: Role name to apply rules for.
        _admin: Current admin user (required).
        _session: Database session.

    Returns:
        ApplyRulesResponse with success status and count.
    """
    try:
        result = await GovernanceService.apply_rules(role)

        return ApplyRulesResponse(**result)

    except Exception as e:
        logger.error(f"Error applying rules: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to apply rules: {str(e)}",
        ) from e


@governance_router.delete("/rules/temp/{role}", response_model=ClearRulesResponse)
async def clear_temporary_rules(
    role: str,
    _admin: UserResponse = Depends(require_admin),
    _session: AsyncSession = Depends(get_db_session),
) -> ClearRulesResponse:
    """Clear temporary rules for a role without applying.

    Useful for canceling a rule creation session.

    Args:
        role: Role name to clear rules for.
        _admin: Current admin user (required).
        _session: Database session.

    Returns:
        ClearRulesResponse with success status and count.
    """
    try:
        result = await GovernanceService.clear_temporary_rules(role)

        return ClearRulesResponse(**result)

    except Exception as e:
        logger.error(f"Error clearing temporary rules: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to clear temporary rules: {str(e)}",
        ) from e
