"""Response models for the paper library endpoints (`/api/v1/papers`)."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class PaperSummary(BaseModel):
    """One row in the library list. No full text, so a page stays small."""

    model_config = ConfigDict(from_attributes=True)

    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    published_date: datetime
    pdf_url: str
    pdf_processed: bool = False
    parser_used: str | None = None
    created_at: datetime | None = None


class PaperSection(BaseModel):
    title: str
    preview: str = Field("", description="First few hundred characters of the section")


class PaperDetail(PaperSummary):
    """One paper with its parsed structure (section titles + previews)."""

    sections: list[PaperSection] = Field(default_factory=list)
    reference_count: int = 0
    text_length: int = 0


class PaperListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[PaperSummary]


class LibraryStats(BaseModel):
    total_papers: int
    processed_papers: int
    categories: dict[str, int] = Field(default_factory=dict, description="arXiv category → paper count")
    latest_published: datetime | None = None
    extra: dict[str, Any] = Field(default_factory=dict)
