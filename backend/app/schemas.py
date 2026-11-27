from datetime import datetime

from pydantic import BaseModel


class TeamResponse(BaseModel):
    id: int
    code: int
    name: str
    short_name: str
    pulse_id: int | None
    attack_rating: float | None
    defence_rating: float | None

    model_config = {"from_attributes": True}


class EventResponse(BaseModel):
    id: int
    name: str
    deadline_time: datetime
    finished: bool
    data_checked: bool
    average_entry_score: int | None
    highest_score: int | None
    most_selected: int | None
    most_captained: int | None

    model_config = {"from_attributes": True}


class PlayerResponse(BaseModel):
    id: int
    code: int
    first_name: str | None
    second_name: str | None
    web_name: str
    team: int
    element_type: int
    now_cost: int
    status: str | None
    chance_of_playing_next_round: int | None
    chance_of_playing_this_round: int | None
    news: str | None
    selected_by_percent: float | None
    total_points: int
    minutes: int
    starts: int
    expected_goals: float | None
    expected_assists: float | None
    expected_goal_involvements: float | None
    expected_goals_conceded: float | None
    goals_scored: int
    assists: int
    clean_sheets: int
    goals_conceded: int
    own_goals: int
    penalties_saved: int
    penalties_missed: int
    yellow_cards: int
    red_cards: int
    saves: int
    bonus: int
    bps: int

    model_config = {"from_attributes": True}


class FixtureResponse(BaseModel):
    id: int
    event: int | None
    team_h: int
    team_a: int
    team_h_score: int | None
    team_a_score: int | None
    kickoff_time: datetime | None
    finished: bool
    finished_provisional: bool

    model_config = {"from_attributes": True}


class PlayerFixtureResponse(BaseModel):
    player_id: int
    fixture_id: int
    event: int | None
    was_home: bool | None
    minutes: int
    goals_scored: int
    assists: int
    clean_sheets: int
    goals_conceded: int
    own_goals: int
    penalties_saved: int
    penalties_missed: int
    yellow_cards: int
    red_cards: int
    saves: int
    bonus: int
    bps: int
    total_points: int
    expected_goals: float | None
    expected_assists: float | None
    expected_goal_involvements: float | None
    expected_goals_conceded: float | None
    starts: int
    defensive_contribution: int
    selected: int | None
    transfers_in: int
    transfers_out: int
    effective_ownership: float | None
    differential_impact: float | None

    model_config = {"from_attributes": True}


class SyncResponse(BaseModel):
    teams: int
    events: int
    players: int


class FixtureSyncResponse(BaseModel):
    fixtures: int


class HistorySyncResponse(BaseModel):
    players_synced: int
    fixture_rows: int
