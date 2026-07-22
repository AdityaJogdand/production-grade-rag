"""add tsvector column for hybrid search

Revision ID: d1ffb4f5b1bc
Revises: 7fa19dcdfe42
Create Date: 2026-07-22 22:09:28.514397

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import TSVECTOR


# revision identifiers, used by Alembic.
revision: str = 'd1ffb4f5b1bc'
down_revision: Union[str, Sequence[str], None] = '7fa19dcdfe42'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # Add tsvector column for full-text keyword search
    op.add_column("chunks", sa.Column("content_tsv", TSVECTOR, nullable=True))

    # GIN index for fast full-text queries
    op.create_index(
        "ix_chunks_content_tsv",
        "chunks",
        ["content_tsv"],
        postgresql_using="gin",
    )

    # Backfill tsvector for existing chunks
    op.execute(
        "UPDATE chunks SET content_tsv = to_tsvector('english', content)"
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_chunks_content_tsv", table_name="chunks")
    op.drop_column("chunks", "content_tsv")
