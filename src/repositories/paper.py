import warnings
from datetime import datetime
from uuid import UUID

from sqlalchemy import cast, func, or_, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import SAWarning
from sqlalchemy.orm import Session

from src.models.paper import Paper
from src.schemas.arxiv.paper import PaperCreate


class PaperRepository:
    def __init__(self, session: Session):
        self.session = session

    def create(self, paper: PaperCreate) -> Paper:
        # Convert the Pydantic schema (PaperCreate) into a SQLAlchemy model (Paper).
        # model_dump() turns the schema into a plain dict; **dict unpacks it as kwargs.
        db_paper = Paper(**paper.model_dump())

        # Stage the new row in the session. Nothing is sent to Postgres yet —
        # this just adds it to the session's "pending changes" list.
        self.session.add(db_paper)

        # Flush the staged changes and commit the transaction. This is when
        # the actual INSERT SQL hits Postgres.
        self.session.commit()

        # Re-read the row from Postgres so server-generated fields (id UUID,
        # created_at, updated_at) get populated on the Python object.
        self.session.refresh(db_paper)

        # Return the fully-populated row to the caller.
        return db_paper

    def get_by_arxiv_id(self, arxiv_id: str) -> Paper | None:
        stmt = select(Paper).where(Paper.arxiv_id == arxiv_id)
        # scalar() is a SQLAlchemy shortcut that returns a single value from a query, not a row of multiple values.
        return self.session.scalar(stmt)

    def get_by_id(self, paper_id: UUID) -> Paper | None:
        stmt = select(Paper).where(Paper.id == paper_id)
        return self.session.scalar(stmt)

    def get_all(self, limit: int = 100, offset: int = 0) -> list[Paper]:
        stmt = select(Paper).order_by(Paper.published_date.desc()).limit(limit).offset(offset)
        return list(self.session.scalars(stmt))

    def get_count(self) -> int:
        stmt = select(func.count(Paper.id))
        return self.session.scalar(stmt) or 0

    def get_processed_papers(self, limit: int = 100, offset: int = 0) -> list[Paper]:
        """Get papers that have been successfully processed with PDF content."""
        stmt = select(Paper).where(Paper.pdf_processed).order_by(Paper.pdf_processing_date.desc()).limit(limit).offset(offset)
        return list(self.session.scalars(stmt))

    def get_unprocessed_papers(self, limit: int = 100, offset: int = 0) -> list[Paper]:
        """Get papers that haven't been processed for PDF content yet."""
        stmt = select(Paper).where(not Paper.pdf_processed).order_by(Paper.published_date.desc()).limit(limit).offset(offset)
        return list(self.session.scalars(stmt))

    def get_papers_with_raw_text(self, limit: int = 100, offset: int = 0) -> list[Paper]:
        """Get papers that have raw text content stored."""
        stmt = (
            select(Paper).where(Paper.raw_text is not None).order_by(Paper.pdf_processing_date.desc()).limit(limit).offset(offset)
        )
        return list(self.session.scalars(stmt))

    def get_processing_stats(self) -> dict:
        """Get statistics about PDF processing status."""
        total_papers = self.get_count()

        # count processed papers
        processed_stmt = select(func.count(Paper.id)).where(Paper.pdf_processed == True)
        processed_papers = self.session.scalar(processed_stmt) or 0

        # Count papers with text
        text_ext_stmt = select(func.count(Paper.id)).where(Paper.raw_text != None)
        papers_with_text = self.session.scalar(text_ext_stmt) or 0

        return {
            "total_papers": total_papers,
            "processed_papers": processed_papers,
            "papers_with_text": papers_with_text,
            "processing_rate": (processed_papers / total_papers * 100) if total_papers > 0 else 0,
            "text_extraction_rate": (papers_with_text / processed_papers * 100) if processed_papers > 0 else 0,
        }

    def _library_filters(self, q: str | None, category: str | None) -> list:
        """Shared WHERE clauses for search() and search_count().

        One helper on purpose: if the two built their filters separately they
        would drift, and `total` would stop agreeing with `items`.
        """
        filters = []
        if q:
            like = f"%{q}%"
            filters.append(or_(Paper.title.ilike(like), Paper.abstract.ilike(like)))
        if category:
            filters.append(cast(Paper.categories, JSONB).contains([category]))
        return filters

    def search(self, q: str | None = None, category: str | None = None, limit: int = 20, offset: int = 0) -> list[Paper]:
        """One page of the library, newest first."""
        stmt = (
            select(Paper)
            .where(*self._library_filters(q, category))
            .order_by(Paper.published_date.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(self.session.scalars(stmt))

    def search_count(self, q: str | None = None, category: str | None = None) -> int:
        """How many papers match, ignoring limit/offset — drives UI pagination."""
        stmt = select(func.count(Paper.id)).where(*self._library_filters(q, category))
        return self.session.scalar(stmt) or 0

    def get_categories(self) -> list[str]:
        """Every distinct arXiv category in the corpus, sorted.

        categories is a JSON array per row, so it's unnested into one row per
        value before DISTINCT — again via a JSONB cast.
        """
        element = func.jsonb_array_elements_text(cast(Paper.categories, JSONB)).column_valued("category")
        stmt = select(element).select_from(Paper).distinct().order_by(element)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", r".*cartesian product.*", SAWarning)
            return list(self.session.scalars(stmt))

    def get_latest_published(self) -> datetime | None:
        """Publication date of the newest paper, for the library header."""
        return self.session.scalar(select(func.max(Paper.published_date)))

    def update(self, paper: Paper) -> Paper:
        self.session.add(paper)
        self.session.commit()
        self.session.refresh(paper)
        return paper

    def upsert(self, paper_create: PaperCreate) -> Paper:
        existing_paper = self.get_by_arxiv_id(paper_create.arxiv_id)

        if existing_paper:
            for key, value in paper_create.model_dump(exclude_unset=True).items():
                setattr(existing_paper, key, value)
            return self.update(existing_paper)
        return self.create(paper_create)
