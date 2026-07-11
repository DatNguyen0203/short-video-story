from __future__ import annotations

import datetime as dt

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Script(Base):
    __tablename__ = "scripts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    content_guidelines: Mapped[str] = mapped_column(Text, nullable=False)

    # YouTube metadata
    description: Mapped[str] = mapped_column(Text, nullable=False)
    hashtags: Mapped[str] = mapped_column(Text, nullable=False)  # store as '#a #b'
    tags: Mapped[str] = mapped_column(Text, nullable=False)  # store as 'a, b, c'

    # Optional: raw model JSON for debugging
    raw_model_output: Mapped[str] = mapped_column(Text, nullable=True)

    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=lambda: dt.datetime.utcnow(), nullable=False)

    sections: Mapped[list["Section"]] = relationship(back_populates="script", cascade="all, delete-orphan")


class Section(Base):
    __tablename__ = "sections"
    __table_args__ = (UniqueConstraint("script_id", "section_number", name="uq_script_section_number"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    script_id: Mapped[int] = mapped_column(ForeignKey("scripts.id", ondelete="CASCADE"), nullable=False, index=True)

    section_number: Mapped[int] = mapped_column(Integer, nullable=False)
    vo_line: Mapped[str] = mapped_column(Text, nullable=False)
    image_prompt: Mapped[str] = mapped_column(Text, nullable=False)

    script: Mapped[Script] = relationship(back_populates="sections")
