"""Audit logging service for tracking user management activities."""

import logging
import uuid
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..database.auth_models import AuditLog

logger = logging.getLogger(__name__)


class AuditService:
    """Service for audit logging operations."""

    @staticmethod
    async def log_action(
        session: AsyncSession,
        admin_id: str,
        action: str,
        target_user_id: str | None = None,
        target_email: str | None = None,
        details: dict | None = None,
        ip_address: str | None = None,
    ) -> AuditLog:
        """Log an audit action.

        Args:
            session: Database session.
            admin_id: User ID of admin performing the action.
            action: Action type (e.g., 'user_invited', 'user_created').
            target_user_id: User ID being acted upon (optional).
            target_email: Email of user being acted upon (optional).
            details: Additional details in JSON format (optional).
            ip_address: IP address of the admin (optional).

        Returns:
            Created AuditLog instance.
        """
        audit_log = AuditLog(
            id=str(uuid.uuid4()),
            admin_id=admin_id,
            action=action,
            target_user_id=target_user_id,
            target_email=target_email,
            details=details or {},
            ip_address=ip_address,
            created_at=datetime.now(UTC),
        )
        session.add(audit_log)
        await session.commit()
        await session.refresh(audit_log)

        logger.info(
            f"Audit log created: action={action}, admin_id={admin_id}, "
            f"target_email={target_email}"
        )

        return audit_log

    @staticmethod
    async def get_logs(
        session: AsyncSession,
        admin_id: str | None = None,
        action: str | None = None,
        target_email: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[AuditLog]:
        """Retrieve audit logs with optional filtering.

        Args:
            session: Database session.
            admin_id: Filter by admin ID (optional).
            action: Filter by action type (optional).
            target_email: Filter by target email (optional).
            limit: Maximum number of logs to return.
            offset: Number of logs to skip.

        Returns:
            List of AuditLog instances.
        """
        query = select(AuditLog).order_by(AuditLog.created_at.desc())

        if admin_id:
            query = query.where(AuditLog.admin_id == admin_id)
        if action:
            query = query.where(AuditLog.action == action)
        if target_email:
            query = query.where(AuditLog.target_email == target_email)

        query = query.limit(limit).offset(offset)

        result = await session.execute(query)
        return list(result.scalars().all())

    @staticmethod
    async def count_logs(
        session: AsyncSession,
        admin_id: str | None = None,
        action: str | None = None,
        target_email: str | None = None,
    ) -> int:
        """Count audit logs with optional filtering.

        Args:
            session: Database session.
            admin_id: Filter by admin ID (optional).
            action: Filter by action type (optional).
            target_email: Filter by target email (optional).

        Returns:
            Total count of matching audit logs.
        """
        query = select(AuditLog)

        if admin_id:
            query = query.where(AuditLog.admin_id == admin_id)
        if action:
            query = query.where(AuditLog.action == action)
        if target_email:
            query = query.where(AuditLog.target_email == target_email)

        result = await session.execute(query)
        return len(result.scalars().all())
