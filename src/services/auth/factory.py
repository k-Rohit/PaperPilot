from functools import lru_cache

from src.config import get_settings
from src.services.auth.verifier import TokenVerifier


@lru_cache(maxsize=1)
def make_token_verifier() -> TokenVerifier:
    return TokenVerifier(get_settings().auth)
