"""remove_role_creation_fields

Revision ID: 11ad40cf887d
Revises: f7g8h9i0j1k2
Create Date: 2025-10-09 18:33:20.070825

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '11ad40cf887d'
down_revision: Union[str, None] = 'f7g8h9i0j1k2'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema to remove created_by and created_at from auth_roles."""
    # Determine if we're using PostgreSQL or SQLite
    bind = op.get_bind()
    is_postgres = bind.dialect.name == "postgresql"
    
    if is_postgres:
        # Drop the foreign key constraint first
        op.drop_constraint('auth_roles_created_by_fkey', 'auth_roles', type_='foreignkey')
        
        # Drop the created_by column
        op.drop_column('auth_roles', 'created_by')
        
        # Drop the created_at column
        op.drop_column('auth_roles', 'created_at')
    else:
        # SQLite requires batch mode for column operations
        with op.batch_alter_table('auth_roles') as batch_op:
            batch_op.drop_column('created_by')
            batch_op.drop_column('created_at')


def downgrade() -> None:
    """Downgrade schema to add back created_by and created_at to auth_roles."""
    # Determine if we're using PostgreSQL or SQLite
    bind = op.get_bind()
    is_postgres = bind.dialect.name == "postgresql"
    
    # Add back created_at column
    op.add_column(
        'auth_roles',
        sa.Column(
            'created_at',
            sa.DateTime(timezone=True).with_variant(sa.Text(), "sqlite"),
            nullable=False,
        ),
    )
    
    # Add back created_by column
    op.add_column(
        'auth_roles',
        sa.Column('created_by', sa.Text(), nullable=False),
    )
    
    # Add back the foreign key constraint
    op.create_foreign_key(
        'auth_roles_created_by_fkey',
        'auth_roles',
        'auth_users',
        ['created_by'],
        ['id'],
        ondelete='CASCADE',
    )
