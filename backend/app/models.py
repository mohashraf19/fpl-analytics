from sqlalchemy import Column, Integer, String, Float
from app.db import Base

class Player(Base):
    __tablename__ = "players"

    id = Column(Integer, primary_key=True, index=True)
    web_name = Column(String, index=True)
    team = Column(Integer)
    element_type = Column(Integer)     # 1=GK, 2=DEF, 3=MID, 4=FWD
    now_cost = Column(Float)
    total_points = Column(Integer)
    form = Column(Float)