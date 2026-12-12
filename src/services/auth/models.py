from pydantic import BaseModel


class CurrentUser(BaseModel):
    """who is making the request"""

    id: str
    email: str
    role: str = "authenticated"
