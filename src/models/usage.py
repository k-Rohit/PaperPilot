from sqlalchemy import Column, Date, Integer, String

from src.db.interfaces.postgresql import Base


class ApiUsage(Base):
    __tablename__ = "api_usage"

    user_id = Column(String, primary_key=True)  # composite PK:
    day = Column(
        Date, primary_key=True
    )  # (user_id, day) Two primary_key=True columns make a composite primary key — the pair is the key.
    count = Column(Integer, nullable=False, default=0)
