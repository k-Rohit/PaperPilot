"""Paper library endpoints — what's been ingested into Postgres.

Read-only. Used by the web UI's library page:
    GET /api/v1/papers               list + search + category filter (paginated)
    GET /api/v1/papers/stats         totals and category counts
    GET /api/v1/papers/{arxiv_id}    one paper with its section outline
"""

from fastapi import APIRouter, HTTPException, Query

from src.dependencies import SessionDep
from src.repositories.paper import PaperRepository
from src.schemas.api.papers import LibraryStats, PaperDetail, PaperListResponse, PaperSection, PaperSummary

router = APIRouter(prefix="/papers", tags=["papers"])

_PREVIEW_CHARS = 280


@router.get("", response_model=PaperListResponse)
def list_papers(
    session: SessionDep,
    q: str | None = Query(None, max_length=200, description="Search title, abstract, authors or arXiv id"),
    category: str | None = Query(None, max_length=40, description="arXiv category, e.g. cs.CL"),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
) -> PaperListResponse:
    papers, total = PaperRepository(session).search(query=q, category=category, limit=limit, offset=offset)
    return PaperListResponse(
        total=total,
        limit=limit,
        offset=offset,
        items=[PaperSummary.model_validate(p) for p in papers],
    )


@router.get("/stats", response_model=LibraryStats)
def library_stats(session: SessionDep) -> LibraryStats:
    repo = PaperRepository(session)
    stats = repo.get_processing_stats()
    latest = repo.get_all(limit=1)
    return LibraryStats(
        total_papers=stats["total_papers"],
        processed_papers=stats["processed_papers"],
        categories=repo.get_category_counts(),
        latest_published=latest[0].published_date if latest else None,
    )


@router.get("/{arxiv_id}", response_model=PaperDetail)
def get_paper(arxiv_id: str, session: SessionDep) -> PaperDetail:
    paper = PaperRepository(session).get_by_arxiv_id(arxiv_id)
    if paper is None:
        raise HTTPException(status_code=404, detail=f"Paper {arxiv_id} is not in the library")

    sections = []
    for section in paper.sections or []:
        if not isinstance(section, dict):
            continue
        content = str(section.get("content", "") or "").strip()
        sections.append(
            PaperSection(
                title=str(section.get("title", "") or "Untitled section"),
                preview=content[:_PREVIEW_CHARS] + ("…" if len(content) > _PREVIEW_CHARS else ""),
            )
        )

    summary = PaperSummary.model_validate(paper)
    return PaperDetail(
        **summary.model_dump(),
        sections=sections,
        reference_count=len(paper.references or []),
        text_length=len(paper.raw_text or ""),
    )
