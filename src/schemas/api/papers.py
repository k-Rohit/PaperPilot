from datetime import datetime

from pydantic import BaseModel, ConfigDict


class PaperSummary(BaseModel):
    """One row of the library list. Field names match what web/lib/api.ts expects."""

    model_config = ConfigDict(from_attributes=True)

    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    published_date: datetime
    pdf_url: str
    pdf_processed: bool


class PaperListResponse(BaseModel):
    items: list[PaperSummary]
    total: int


class SectionPreview(BaseModel):
    title: str
    preview: str


class PaperDetailResponse(PaperSummary):
    sections: list[SectionPreview]
    parser_used: str | None
    reference_count: int
    text_length: int
    created_at: datetime


class LibraryStatsResponse(BaseModel):
    total_papers: int
    processed_papers: int
    # {category: count}, busiest first — the UI renders "cs.AI 541" chips and
    # keeps the top 14, so it needs counts and order, not just names.
    categories: dict[str, int]
    latest_published: datetime | None
