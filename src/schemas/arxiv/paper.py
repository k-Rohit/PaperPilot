from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ArxivPaper(BaseModel):
    """
    Schema for the Arxiv API response
    """

    arxiv_id: str = Field(..., description="Arxiv Paper Id")
    title: str = Field(..., description="Paper title")
    authors: list[str] = Field(..., description="Paper abstract")
    abstract: str = Field(..., description="Paper abstract")
    published_date: str = Field(..., description="Date published on arXiv (ISO format)")
    categories: list[str] = Field(..., description="Paper categories")
    pdf_url: str = Field(..., description="URL to PDF")


class PaperBase(BaseModel):
    # Core arXiv metadata
    arxiv_id: str = Field(..., description="arXiv paper ID")
    title: str = Field(..., description="Paper title")
    authors: list[str] = Field(..., description="List of author names")
    abstract: str = Field(..., description="Paper abstract")
    categories: list[str] = Field(..., description="Paper categories")
    published_date: datetime = Field(..., description="Date published on arXiv")
    pdf_url: str = Field(..., description="URL to PDF")


class PaperCreate(PaperBase):
    """Schema for creating a paper with optional parsed content."""

    # Parsed PDF content (optional - added when PDF is processed)
    raw_text: str | None = Field(None, description="Full raw text extracted from PDF")
    sections: list[dict[str, Any]] | None = Field(None, description="List of sections with titles and content")
    references: list[dict[str, Any]] | None = Field(None, description="List of references if extracted")

    # PDF processing metadata (optional)
    parser_used: str | None = Field(None, description="Which parser was used (DOCLING, etc.)")
    parser_metadata: dict[str, Any] | None = Field(None, description="Additional parser metadata")
    pdf_processed: bool | None = Field(False, description="Whether PDF was successfully processed")
    pdf_processing_date: datetime | None = Field(None, description="When PDF was processed")
