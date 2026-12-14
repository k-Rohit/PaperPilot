from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from src.models.usage import ApiUsage


def _utc_today():
    """Today's date in UTC — the quota window. Not the server's local date."""
    return datetime.now(UTC).date()


class UsageRepository:
    def __init__(self, session: Session):
        self.session = session

    def try_consume(self, user_id: str, limit: int) -> bool:
        """Count one request against today's quota.

        Returns True if the request is allowed (the counter was incremented),
        False if the user has already used all `limit` requests today.

        The check and the increment happen in ONE statement so two concurrent
        requests can't both read the same count and both pass. Postgres holds a
        row lock for the duration of the UPDATE, so there is no gap to race in.
        """
        stmt = (
            # First request of the day: no row exists yet, so insert count=1.
            insert(ApiUsage)
            .values(user_id=user_id, day=_utc_today(), count=1)
            # A row already exists for (user_id, day) — the composite primary
            # key collides, so increment instead of inserting a duplicate...
            .on_conflict_do_update(
                index_elements=["user_id", "day"],
                set_={"count": ApiUsage.count + 1},  # ApiUsage.count = the existing row's value
                where=ApiUsage.count < limit,  # ...but ONLY while still under the limit
            )
            # No row comes back when `where` fails, and that absence is the
            # "quota exhausted" signal — we never SELECT the count separately.
            .returning(ApiUsage.count)
        )

        new_count = self.session.execute(stmt).scalar_one_or_none()
        self.session.commit()
        return new_count is not None

    def used_today(self, user_id: str) -> int:
        """How many requests the user has spent today — for display only.

        Deliberately NOT used by try_consume: a read-then-write check is exactly
        the race that try_consume's single statement avoids. Slightly stale
        values are fine for "2 of 3 left" in a UI.
        """
        stmt = select(ApiUsage.count).where(
            ApiUsage.user_id == user_id,
            ApiUsage.day == _utc_today(),
        )
        return self.session.execute(stmt).scalar_one_or_none() or 0
