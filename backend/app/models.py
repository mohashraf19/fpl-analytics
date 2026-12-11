from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime
from app.db import Base


class Team(Base):
    __tablename__ = "teams"

    id = Column(Integer, primary_key=True)
    code = Column(Integer, unique=True, nullable=False)
    name = Column(String, nullable=False)
    short_name = Column(String, nullable=False)
    pulse_id = Column(Integer)
    # Phase 2: our model's ratings, not the API's strength_* junk
    attack_rating = Column(Float, nullable=True)
    defence_rating = Column(Float, nullable=True)


class Event(Base):
    __tablename__ = "events"

    id = Column(Integer, primary_key=True)
    name = Column(String, nullable=False)
    deadline_time = Column(DateTime, nullable=False)
    finished = Column(Boolean, default=False)
    data_checked = Column(Boolean, default=False)
    average_entry_score = Column(Integer, nullable=True)
    highest_score = Column(Integer, nullable=True)
    most_selected = Column(Integer, nullable=True)
    most_captained = Column(Integer, nullable=True)


class Player(Base):
    __tablename__ = "players"

    id = Column(Integer, primary_key=True, index=True)
    code = Column(Integer, unique=True, nullable=False)
    first_name = Column(String)
    second_name = Column(String)
    web_name = Column(String, index=True)
    team = Column(Integer, nullable=False)
    element_type = Column(Integer, nullable=False)
    now_cost = Column(Integer)
    status = Column(String)
    chance_of_playing_next_round = Column(Integer, nullable=True)
    chance_of_playing_this_round = Column(Integer, nullable=True)
    news = Column(String, nullable=True)
    selected_by_percent = Column(Float, nullable=True)
    total_points = Column(Integer)
    minutes = Column(Integer)
    starts = Column(Integer)
    expected_goals = Column(Float, nullable=True)
    expected_assists = Column(Float, nullable=True)
    expected_goal_involvements = Column(Float, nullable=True)
    expected_goals_conceded = Column(Float, nullable=True)
    goals_scored = Column(Integer, default=0)
    assists = Column(Integer, default=0)
    clean_sheets = Column(Integer, default=0)
    goals_conceded = Column(Integer, default=0)
    own_goals = Column(Integer, default=0)
    penalties_saved = Column(Integer, default=0)
    penalties_missed = Column(Integer, default=0)
    yellow_cards = Column(Integer, default=0)
    red_cards = Column(Integer, default=0)
    saves = Column(Integer, default=0)
    bonus = Column(Integer, default=0)
    bps = Column(Integer, default=0)
    penalties_order = Column(Integer, nullable=True)
    direct_freekicks_order = Column(Integer, nullable=True)
    corners_and_indirect_freekicks_order = Column(Integer, nullable=True)


class Fixture(Base):
    __tablename__ = "fixtures"

    id = Column(Integer, primary_key=True)
    event = Column(Integer, nullable=True, index=True)
    team_h = Column(Integer, nullable=False, index=True)
    team_a = Column(Integer, nullable=False, index=True)
    team_h_score = Column(Integer, nullable=True)
    team_a_score = Column(Integer, nullable=True)
    kickoff_time = Column(DateTime, nullable=True)
    finished = Column(Boolean, default=False)
    finished_provisional = Column(Boolean, default=False)
    fdr_home = Column(Integer, nullable=True)
    fdr_away = Column(Integer, nullable=True)


class PlayerFixture(Base):
    __tablename__ = "player_fixtures"

    player_id = Column(Integer, primary_key=True)
    fixture_id = Column(Integer, primary_key=True)
    event = Column(Integer, nullable=True, index=True)
    was_home = Column(Boolean)
    minutes = Column(Integer, default=0)
    goals_scored = Column(Integer, default=0)
    assists = Column(Integer, default=0)
    clean_sheets = Column(Integer, default=0)
    goals_conceded = Column(Integer, default=0)
    own_goals = Column(Integer, default=0)
    penalties_saved = Column(Integer, default=0)
    penalties_missed = Column(Integer, default=0)
    yellow_cards = Column(Integer, default=0)
    red_cards = Column(Integer, default=0)
    saves = Column(Integer, default=0)
    bonus = Column(Integer, default=0)
    bps = Column(Integer, default=0)
    total_points = Column(Integer, default=0)
    expected_goals = Column(Float, nullable=True)
    expected_assists = Column(Float, nullable=True)
    expected_goal_involvements = Column(Float, nullable=True)
    expected_goals_conceded = Column(Float, nullable=True)
    # ICT components (Opta per-match metrics) — within-starter quality signal.
    # Scoring-rule-independent, so safe to pool across seasons.
    influence = Column(Float, nullable=True)
    creativity = Column(Float, nullable=True)
    threat = Column(Float, nullable=True)
    ict_index = Column(Float, nullable=True)
    starts = Column(Integer, default=0)
    selected = Column(Integer, nullable=True)
    defensive_contribution = Column(Integer, default=0)
    transfers_in = Column(Integer, default=0)
    transfers_out = Column(Integer, default=0)
    # Phase 5-6: LiveFPL differential engine
    effective_ownership = Column(Float, nullable=True)
    differential_impact = Column(Float, nullable=True)


class ManualTransfer(Base):
    __tablename__ = "manual_transfers"

    id = Column(Integer, primary_key=True, autoincrement=True)
    manager_id = Column(Integer, nullable=False, index=True)
    out_player_id = Column(Integer, nullable=False)
    in_player_id = Column(Integer, nullable=False)


class NonPLFixture(Base):
    """Non-Premier League matches (CL, EL, ECL, FA Cup, League Cup) —
    used only for fatigue calculation (kickoff dates per PL team)."""
    __tablename__ = "non_pl_fixtures"

    id = Column(Integer, primary_key=True, autoincrement=True)
    team_id = Column(Integer, nullable=False, index=True)
    competition = Column(String, nullable=False)
    kickoff_time = Column(DateTime, nullable=False)
    opponent_name = Column(String, nullable=True)
    is_home = Column(Boolean, nullable=True)