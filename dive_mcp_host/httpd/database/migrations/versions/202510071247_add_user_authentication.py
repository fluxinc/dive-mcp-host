"""add_user_authentication.

Revision ID: a1b2c3d4e5f6
Revises: d5d689d507f3
Create Date: 2025-10-07 12:47:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql, sqlite

# revision identifiers, used by Alembic.
revision: str = "a1b2c3d4e5f6"
down_revision: str | None = "d5d689d507f3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema to add authentication tables and default admin user."""
    # Determine if we're using PostgreSQL or SQLite
    bind = op.get_bind()
    is_postgres = bind.dialect.name == "postgresql"

    # Create auth_users table
    op.create_table(
        "auth_users",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=False) if is_postgres else sa.Text(),
            nullable=False,
        ),
        sa.Column("email", sa.Text(), nullable=False),
        sa.Column("password_hash", sa.Text(), nullable=False),
        sa.Column("account_type", sa.CHAR(length=20), nullable=False),
        sa.Column(
            "roles",
            postgresql.JSONB() if is_postgres else sqlite.JSON(),
            nullable=False,
        ),
        sa.Column("is_temporary_password", sa.Boolean(), nullable=False),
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
        "idx_auth_users_email",
        "auth_users",
        ["email"],
        unique=True,
        if_not_exists=True,
    )
    op.create_index(
        "idx_auth_users_account_type",
        "auth_users",
        ["account_type"],
        unique=False,
        if_not_exists=True,
    )

    # Create auth_roles table
    op.create_table(
        "auth_roles",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=False) if is_postgres else sa.Text(),
            nullable=False,
        ),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("created_by", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True).with_variant(sa.Text(), "sqlite"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["created_by"],
            ["auth_users.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        if_not_exists=True,
    )
    op.create_index(
        "idx_auth_roles_name",
        "auth_roles",
        ["name"],
        unique=True,
        if_not_exists=True,
    )

    # Create auth_sessions table
    op.create_table(
        "auth_sessions",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=False) if is_postgres else sa.Text(),
            nullable=False,
        ),
        sa.Column("user_id", sa.Text(), nullable=False),
        sa.Column("token", sa.Text(), nullable=False),
        sa.Column(
            "expires_at",
            sa.DateTime(timezone=True).with_variant(sa.Text(), "sqlite"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True).with_variant(sa.Text(), "sqlite"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["auth_users.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        if_not_exists=True,
    )
    op.create_index(
        "idx_auth_sessions_token",
        "auth_sessions",
        ["token"],
        unique=True,
        if_not_exists=True,
    )
    op.create_index(
        "idx_auth_sessions_user_id",
        "auth_sessions",
        ["user_id"],
        unique=False,
        postgresql_using="hash",
        if_not_exists=True,
    )
    op.create_index(
        "idx_auth_sessions_expires_at",
        "auth_sessions",
        ["expires_at"],
        unique=False,
        if_not_exists=True,
    )

    # No default admin user - first user is created via /api/auth/first-user-signup
    # using temporary admin password generated at startup


def downgrade() -> None:
    """Downgrade schema to remove authentication tables."""
    op.drop_index(
        "idx_auth_sessions_expires_at",
        table_name="auth_sessions",
        if_exists=True,
    )
    op.drop_index(
        "idx_auth_sessions_user_id",
        table_name="auth_sessions",
        postgresql_using="hash",
        if_exists=True,
    )
    op.drop_index(
        "idx_auth_sessions_token",
        table_name="auth_sessions",
        if_exists=True,
    )
    op.drop_table("auth_sessions", if_exists=True)

    op.drop_index(
        "idx_auth_roles_name",
        table_name="auth_roles",
        if_exists=True,
    )
    op.drop_table("auth_roles", if_exists=True)

    op.drop_index(
        "idx_auth_users_account_type",
        table_name="auth_users",
        if_exists=True,
    )
    op.drop_index(
        "idx_auth_users_email",
        table_name="auth_users",
        if_exists=True,
    )
    op.drop_table("auth_users", if_exists=True)
