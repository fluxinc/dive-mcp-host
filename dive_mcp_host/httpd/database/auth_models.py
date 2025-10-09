"""Authentication and authorization models for Dive."""

from datetime import datetime
from enum import Enum

from sqlalchemy import CHAR, DateTime, ForeignKey, Index, Text
from sqlalchemy.dialects.postgresql import JSONB as PGJSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.dialects.sqlite import JSON as SQLiteJSON  # noqa: N811
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .orm_models import Base


class AccountType(str, Enum):
    """User account type enumeration."""

    ADMIN = "admin"
    DOCUMENT_MANAGER = "document_manager"
    MEMBER = "member"


class User(Base):
    """User account model.

    Attributes:
        id: User UUID.
        email: User email address (unique).
        password_hash: Bcrypt hashed password.
        account_type: User's account type (admin, document_manager, member).
        roles: List of role names assigned to this user.
        is_temporary_password: Whether user must change password on next login.
        created_at: Account creation timestamp.
        updated_at: Account last updated timestamp.
    """

    __tablename__ = "auth_users"
    __table_args__ = (
        Index("idx_auth_users_email", "email", unique=True),
        Index("idx_auth_users_account_type", "account_type"),
    )

    id: Mapped[str] = mapped_column(
        PGUUID(as_uuid=False).with_variant(Text(), "sqlite"),
        primary_key=True,
    )
    email: Mapped[str] = mapped_column(Text(), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(Text(), nullable=False)
    account_type: Mapped[str] = mapped_column(
        CHAR(20),
        nullable=False,
        default=AccountType.MEMBER.value,
    )
    roles: Mapped[list[str]] = mapped_column(
        PGJSONB().with_variant(SQLiteJSON(), "sqlite"),
        nullable=False,
        default=list,
    )
    is_temporary_password: Mapped[bool] = mapped_column(
        nullable=False,
        default=True,
    )
    password_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True).with_variant(Text(), "sqlite"),
        nullable=True,
    )
    email_delivery_status: Mapped[str | None] = mapped_column(
        CHAR(20),
        nullable=True,
        default=None,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True).with_variant(Text(), "sqlite"),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True).with_variant(Text(), "sqlite"),
        nullable=False,
    )

    # Relationships
    sessions: Mapped[list["Session"]] = relationship(
        back_populates="user",
        passive_deletes=True,
        uselist=True,
    )
    created_roles: Mapped[list["Role"]] = relationship(
        back_populates="creator",
        passive_deletes=True,
        uselist=True,
    )


class Role(Base):
    """Role model for organizational knowledge domains.

    Attributes:
        id: Role UUID.
        name: Role name (unique).
        description: Optional role description.
        created_by: User ID who created this role.
        created_at: Role creation timestamp.
    """

    __tablename__ = "auth_roles"
    __table_args__ = (Index("idx_auth_roles_name", "name", unique=True),)

    id: Mapped[str] = mapped_column(
        PGUUID(as_uuid=False).with_variant(Text(), "sqlite"),
        primary_key=True,
    )
    name: Mapped[str] = mapped_column(Text(), unique=True, nullable=False, index=True)
    description: Mapped[str | None] = mapped_column(Text(), nullable=True)
    created_by: Mapped[str] = mapped_column(
        ForeignKey("auth_users.id", ondelete="CASCADE"),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True).with_variant(Text(), "sqlite"),
        nullable=False,
    )

    # Relationships
    creator: Mapped["User"] = relationship(
        foreign_keys=created_by,
        back_populates="created_roles",
        passive_deletes=True,
    )


class Session(Base):
    """User session model for JWT token management.

    Attributes:
        id: Session UUID.
        user_id: User ID (foreign key).
        token: JWT token string.
        expires_at: Session expiration timestamp.
        created_at: Session creation timestamp.
    """

    __tablename__ = "auth_sessions"
    __table_args__ = (
        Index("idx_auth_sessions_token", "token", unique=True),
        Index("idx_auth_sessions_user_id", "user_id", postgresql_using="hash"),
        Index("idx_auth_sessions_expires_at", "expires_at"),
    )

    id: Mapped[str] = mapped_column(
        PGUUID(as_uuid=False).with_variant(Text(), "sqlite"),
        primary_key=True,
    )
    user_id: Mapped[str] = mapped_column(
        ForeignKey("auth_users.id", ondelete="CASCADE"),
        nullable=False,
    )
    token: Mapped[str] = mapped_column(Text(), unique=True, nullable=False, index=True)
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True).with_variant(Text(), "sqlite"),
        nullable=False,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True).with_variant(Text(), "sqlite"),
        nullable=False,
    )

    # Relationships
    user: Mapped["User"] = relationship(
        foreign_keys=user_id,
        back_populates="sessions",
        passive_deletes=True,
    )


class AuditLog(Base):
    """Audit log model for tracking user management activities.

    Attributes:
        id: Audit log UUID.
        admin_id: User ID of admin who performed the action.
        action: Action type (user_invited, user_created, user_updated, etc.).
        target_user_id: User ID being acted upon (optional).
        target_email: Email of user being acted upon (optional).
        details: Additional details in JSON format.
        ip_address: IP address of the admin.
        created_at: Timestamp of the action.
    """

    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("idx_audit_logs_admin_id", "admin_id"),
        Index("idx_audit_logs_action", "action"),
        Index("idx_audit_logs_created_at", "created_at"),
    )

    id: Mapped[str] = mapped_column(
        PGUUID(as_uuid=False).with_variant(Text(), "sqlite"),
        primary_key=True,
    )
    admin_id: Mapped[str] = mapped_column(
        ForeignKey("auth_users.id", ondelete="SET NULL"),
        nullable=True,
    )
    action: Mapped[str] = mapped_column(
        CHAR(50),
        nullable=False,
        index=True,
    )
    target_user_id: Mapped[str | None] = mapped_column(
        Text(),
        nullable=True,
    )
    target_email: Mapped[str | None] = mapped_column(
        Text(),
        nullable=True,
    )
    details: Mapped[dict | None] = mapped_column(
        PGJSONB().with_variant(SQLiteJSON(), "sqlite"),
        nullable=True,
    )
    ip_address: Mapped[str | None] = mapped_column(
        Text(),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True).with_variant(Text(), "sqlite"),
        nullable=False,
        index=True,
    )


class EmailQueue(Base):
    """Email queue model for managing email delivery and retries.

    Attributes:
        id: Email queue UUID.
        recipient_email: Email address of recipient.
        subject: Email subject line.
        body_html: HTML version of email body.
        body_text: Plain text version of email body.
        status: Email delivery status (pending, sent, failed, retrying).
        retry_count: Number of retry attempts.
        max_retries: Maximum number of retries allowed.
        error_message: Error message if delivery failed.
        sent_at: Timestamp when email was successfully sent.
        created_at: Timestamp when email was queued.
        updated_at: Timestamp of last update.
    """

    __tablename__ = "email_queue"
    __table_args__ = (
        Index("idx_email_queue_status", "status"),
        Index("idx_email_queue_created_at", "created_at"),
    )

    id: Mapped[str] = mapped_column(
        PGUUID(as_uuid=False).with_variant(Text(), "sqlite"),
        primary_key=True,
    )
    recipient_email: Mapped[str] = mapped_column(
        Text(),
        nullable=False,
    )
    subject: Mapped[str] = mapped_column(
        Text(),
        nullable=False,
    )
    body_html: Mapped[str] = mapped_column(
        Text(),
        nullable=False,
    )
    body_text: Mapped[str] = mapped_column(
        Text(),
        nullable=False,
    )
    status: Mapped[str] = mapped_column(
        CHAR(20),
        nullable=False,
        default="pending",
        index=True,
    )
    retry_count: Mapped[int] = mapped_column(
        nullable=False,
        default=0,
    )
    max_retries: Mapped[int] = mapped_column(
        nullable=False,
        default=3,
    )
    error_message: Mapped[str | None] = mapped_column(
        Text(),
        nullable=True,
    )
    sent_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True).with_variant(Text(), "sqlite"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True).with_variant(Text(), "sqlite"),
        nullable=False,
        index=True,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True).with_variant(Text(), "sqlite"),
        nullable=False,
    )
