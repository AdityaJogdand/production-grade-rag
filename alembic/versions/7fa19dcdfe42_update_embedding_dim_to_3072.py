"""update embedding dim to 3072

Revision ID: 7fa19dcdfe42
Revises: bcf7658e5d95
Create Date: 2026-07-19 22:12:51.022713

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector


# revision identifiers, used by Alembic.
revision: str = '7fa19dcdfe42'
down_revision: Union[str, Sequence[str], None] = 'bcf7658e5d95'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.alter_column(
        "chunks",
        "embedding",
        type_=Vector(3072),
        existing_nullable=True,
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.alter_column(
        "chunks",
        "embedding",
        type_=Vector(768),
        existing_nullable=True,
    )
