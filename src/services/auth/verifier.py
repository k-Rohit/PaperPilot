import jwt
from jwt import PyJWKClient

from src.config import AuthSettings
from src.services.auth.models import CurrentUser


class TokenVerifier:
    """Verifies Supabase access tokens against the project's public JWKS."""

    def __init__(self, settings: AuthSettings):
        self.settings = settings
        self.jwks_client = PyJWKClient(settings.jwks_url, cache_keys=True)

    def verify(self, token: str) -> CurrentUser:
        """raises jwt.PyJWTError: if the token is forged, expired or malformed."""
        signing_key = self.jwks_client.get_signing_key_from_jwt(token)
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=self.settings.algorithms,
            audience=self.settings.audience,
            issuer=self.settings.issuer,
        )
        return CurrentUser(id=claims["sub"], email=claims.get("email", ""), role=claims.get("role", "authenticated"))
