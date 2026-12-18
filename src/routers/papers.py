"""Library browsing endpoints — list, stats and detail for ingested papers.

Read-only, and deliberately NOT behind CurrentUserDep or RateLimitDep:
  * the public landing page calls /papers and /papers/stats with no session, so
    requiring auth would break it;
  * the daily quota exists to cap OpenAI spend, and browsing costs nothing —
    counting a page view against 3 requests/day would be plainly wrong.
"""

import logging

from fastapi import APIRouter, HTTPException, Query, Response

from src.dependencies import SessionDep
from src.repositories.paper import PaperRepository
from src.schemas.api.papers import (
    LibraryStatsResponse,
    PaperDetailResponse,
    PaperListResponse,
    PaperSummary,
    SectionPreview,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["papers"])

#: Section bodies are full paper text; the UI only renders an outline, so send
#: a preview. A 40-section paper would otherwise be hundreds of KB per request.
SECTION_PREVIEW_CHARS = 200

LIST_CACHE = "public, max-age=60, stale-while-revalidate=300"
STATS_CACHE = "public, max-age=300, stale-while-revalidate=3600"
DETAIL_CACHE = "public, max-age=3600, stale-while-revalidate=86400"


@router.get("/papers", response_model=PaperListResponse)
def list_papers(
    session: SessionDep,
    response: Response,
    q: str | None = Query(None, description="Case-insensitive match on title or abstract."),
    category: str | None = Query(None, description="Exact arXiv category, e.g. cs.AI."),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
) -> PaperListResponse:
    """One page of the library, newest first."""
    response.headers["Cache-Control"] = LIST_CACHE
    repo = PaperRepository(session)
    papers = repo.search(q=q, category=category, limit=limit, offset=offset)
    # Separate COUNT over the same filters: the UI pages off `total`, so it must
    # be the full match count, not len(items).
    total = repo.search_count(q=q, category=category)
    return PaperListResponse(items=[PaperSummary.model_validate(p) for p in papers], total=total)


# Declared BEFORE /papers/{arxiv_id}: that route's wildcard would otherwise match
# "stats" as an arxiv_id and 404.
@router.get("/papers/stats", response_model=LibraryStatsResponse)
def library_stats(session: SessionDep, response: Response) -> LibraryStatsResponse:
    """Corpus-wide counters for the library header and the landing page."""
    response.headers["Cache-Control"] = STATS_CACHE
    repo = PaperRepository(session)
    stats = repo.get_processing_stats()
    return LibraryStatsResponse(
        total_papers=stats["total_papers"],
        processed_papers=stats["processed_papers"],
        categories=repo.get_category_counts(),
        latest_published=repo.get_latest_published(),
    )


@router.get("/papers/{arxiv_id}", response_model=PaperDetailResponse)
def get_paper(arxiv_id: str, session: SessionDep, response: Response) -> PaperDetailResponse:
    """A single paper with its section outline."""
    response.headers["Cache-Control"] = DETAIL_CACHE
    paper = PaperRepository(session).get_by_arxiv_id(arxiv_id)
    if paper is None:
        raise HTTPException(status_code=404, detail=f"No paper with arxiv_id {arxiv_id!r}.")

    # Stored sections are {title, content, level}; the UI wants {title, preview}.
    sections = [
        SectionPreview(
            title=s.get("title", ""),
            preview=(s.get("content") or "")[:SECTION_PREVIEW_CHARS].strip(),
        )
        for s in (paper.sections or [])
    ]

    return PaperDetailResponse(
        **PaperSummary.model_validate(paper).model_dump(),
        sections=sections,
        parser_used=paper.parser_used,
        reference_count=len(paper.references or []),
        text_length=len(paper.raw_text or ""),
        created_at=paper.created_at,
    )
