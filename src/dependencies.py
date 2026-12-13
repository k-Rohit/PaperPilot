"""FastAPI dependency injection helpers.

Services are constructed once at app startup (see main.py's lifespan) and
stored on `app.state`. Each request gets them via FastAPI's DI system.

Routes import the `*Dep` aliases below and use them as type-annotated
parameters. FastAPI auto-injects the dependency at call time.

"""

from collections.abc import Generator
from functools import lru_cache
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from src.config import Settings
from src.db.interfaces.base import BaseDatabase
from src.services.agents.agentic_rag import AgenticRag
from src.services.arxiv.client import ArxivClient
from src.services.auth.models import CurrentUser
from src.services.auth.verifier import TokenVerifier
from src.services.embeddings.openai_client import OpenAIEmbeddingsClient
from src.services.openai_.client import OpenAIClient
from src.services.pdf_parser.parser import PDFParserService
from src.services.pinecone_.client import PineconeClient

# ─── Settings


@lru_cache
def get_settings() -> Settings:
    """Get cached application settings."""
    return Settings()


def get_request_settings(request: Request) -> Settings:
    """Get settings from the request's app state."""
    return request.app.state.settings


# ─── Database


def get_database(request: Request) -> BaseDatabase:
    """Get the database instance from app state."""
    return request.app.state.database


def get_db_session(
    database: Annotated[BaseDatabase, Depends(get_database)],
) -> Generator[Session, None, None]:
    """Yield a SQLAlchemy session, committing on success and rolling back on error."""
    with database.get_session() as session:
        yield session


# ─── Services (singletons stored on app.state at startup) ───────────────


def get_pinecone_client(request: Request) -> PineconeClient:
    """Get the shared Pinecone client."""
    return request.app.state.pinecone_client


def get_arxiv_client(request: Request) -> ArxivClient:
    """Get the shared arXiv client."""
    return request.app.state.arxiv_client


def get_pdf_parser(request: Request) -> PDFParserService:
    """Get the shared PDF parser service."""
    return request.app.state.pdf_parser


def get_embeddings_service(request: Request) -> OpenAIEmbeddingsClient:
    """Get the shared OpenAI embeddings client."""
    return request.app.state.embeddings_service


def get_llm_client(request: Request) -> OpenAIClient:
    """Get the shared OpenAI LLM (chat-completion) client."""
    return request.app.state.llm_client


def get_agentic_rag(request: Request) -> AgenticRag:
    return request.app.state.agentic_rag


# ─── Auth ───────────────────────────────────────────────────────────────

# Pulls the token out of the `Authorization: Bearer <token>` header and 403s when
# the header is absent. It validates nothing — that's get_current_user's job.
bearer_schema = HTTPBearer()


def get_token_verifier(request: Request) -> TokenVerifier:
    """Get the shared Supabase token verifier."""
    return request.app.state.token_verifier


async def get_current_user(
    creds: Annotated[HTTPAuthorizationCredentials, Depends(bearer_schema)],
    verifier: Annotated[TokenVerifier, Depends(get_token_verifier)],
) -> CurrentUser:
    """Authenticate the caller from their bearer token.

    Authentication only: this says *who* is calling, never what they may touch.
    Per-resource checks (does this user own this thread?) belong in the routes.
    """
    try:
        return verifier.verify(creds.credentials)
    except jwt.PyJWTError as e:
        raise HTTPException(status_code=401, detail=f"Invalid token: {e}") from e


# ─── Annotated type aliases (what routes actually use) ──────────────────

SettingsDep = Annotated[Settings, Depends(get_request_settings)]
DatabaseDep = Annotated[BaseDatabase, Depends(get_database)]
SessionDep = Annotated[Session, Depends(get_db_session)]
ArxivDep = Annotated[ArxivClient, Depends(get_arxiv_client)]
PDFParserDep = Annotated[PDFParserService, Depends(get_pdf_parser)]
EmbeddingsDep = Annotated[OpenAIEmbeddingsClient, Depends(get_embeddings_service)]
LLMDep = Annotated[OpenAIClient, Depends(get_llm_client)]
AgenticRagDep = Annotated[AgenticRag, Depends(get_agentic_rag)]
PineconeDep = Annotated[PineconeClient, Depends(get_pinecone_client)]
CurrentUserDep = Annotated[CurrentUser, Depends(get_current_user)]
