"""add_invitation_system.

Revision ID: f7g8h9i0j1k2
Revises: a1b2c3d4e5f6
Create Date: 2025-10-09 18:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql, sqlite

# revision identifiers, used by Alembic.
revision: str = "f7g8h9i0j1k2"
down_revision: str | None = "a1b2c3d4e5f6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema to add invitation system features."""
    # Determine if we're using PostgreSQL or SQLite
    bind = op.get_bind()
    is_postgres = bind.dialect.name == "postgresql"

    # Add password_expires_at column to auth_users
    op.add_column(
        "auth_users",
        sa.Column(
            "password_expires_at",
            sa.DateTime(timezone=True).with_variant(sa.Text(), "sqlite"),
            nullable=True,
        ),
    )

    # Add email_delivery_status column to auth_users
    op.add_column(
        "auth_users",
        sa.Column(
            "email_delivery_status",
            sa.CHAR(length=20),
            nullable=True,
        ),
    )

    # Create audit_logs table
    op.create_table(
        "audit_logs",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=False) if is_postgres else sa.Text(),
            nullable=False,
        ),
        sa.Column("admin_id", sa.Text(), nullable=True),
        sa.Column("action", sa.CHAR(length=50), nullable=False),
        sa.Column("target_user_id", sa.Text(), nullable=True),
        sa.Column("target_email", sa.Text(), nullable=True),
        sa.Column(
            "details",
            postgresql.JSONB() if is_postgres else sqlite.JSON(),
            nullable=True,
        ),
        sa.Column("ip_address", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True).with_variant(sa.Text(), "sqlite"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["admin_id"],
            ["auth_users.id"],
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id"),
        if_not_exists=True,
    )
    op.create_index(
        "idx_audit_logs_admin_id",
        "audit_logs",
        ["admin_id"],
        unique=False,
        if_not_exists=True,
    )
    op.create_index(
        "idx_audit_logs_action",
        "audit_logs",
        ["action"],
        unique=False,
        if_not_exists=True,
    )
    op.create_index(
        "idx_audit_logs_created_at",
        "audit_logs",
        ["created_at"],
        unique=False,
        if_not_exists=True,
    )

    # Create email_queue table
    op.create_table(
        "email_queue",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=False) if is_postgres else sa.Text(),
            nullable=False,
        ),
        sa.Column("recipient_email", sa.Text(), nullable=False),
        sa.Column("subject", sa.Text(), nullable=False),
        sa.Column("body_html", sa.Text(), nullable=False),
        sa.Column("body_text", sa.Text(), nullable=False),
        sa.Column("status", sa.CHAR(length=20), nullable=False),
        sa.Column("retry_count", sa.Integer(), nullable=False),
        sa.Column("max_retries", sa.Integer(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column(
            "sent_at",
            sa.DateTime(timezone=True).with_variant(sa.Text(), "sqlite"),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True).with_variant(sa.Text(), "sqlite"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True).with_variant(sa.Text(), "sqlite"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        if_not_exists=True,
    )
    op.create_index(
        "idx_email_queue_status",
        "email_queue",
        ["status"],
        unique=False,
        if_not_exists=True,
    )
    op.create_index(
        "idx_email_queue_created_at",
        "email_queue",
        ["created_at"],
        unique=False,
        if_not_exists=True,
    )


def downgrade() -> None:
    """Downgrade schema to remove invitation system features."""
    # Drop email_queue table
    op.drop_index(
        "idx_email_queue_created_at",
        table_name="email_queue",
        if_exists=True,
    )
    op.drop_index(
        "idx_email_queue_status",
        table_name="email_queue",
        if_exists=True,
    )
    op.drop_table("email_queue", if_exists=True)

    # Drop audit_logs table
    op.drop_index(
        "idx_audit_logs_created_at",
        table_name="audit_logs",
        if_exists=True,
    )
    op.drop_index(
        "idx_audit_logs_action",
        table_name="audit_logs",
        if_exists=True,
    )
    op.drop_index(
        "idx_audit_logs_admin_id",
        table_name="audit_logs",
        if_exists=True,
    )
    op.drop_table("audit_logs", if_exists=True)

    # Remove columns from auth_users
    op.drop_column("auth_users", "email_delivery_status")
    op.drop_column("auth_users", "password_expires_at")
