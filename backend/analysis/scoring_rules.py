"""
FPL scoring rules for 2026-27 season, verified against actual data.
Used to compose component predictions into expected points (xP).
"""

MINUTES_POINTS = {
    "full": 2,   # 60+ minutes
    "sub": 1,    # 1-59 minutes
}

GOALS_POINTS = {
    1: 10,  # GK
    2: 6,   # DEF
    3: 5,   # MID
    4: 4,   # FWD
}

ASSISTS_POINTS = 3  # all positions

CLEAN_SHEET_POINTS = {
    1: 4,   # GK
    2: 4,   # DEF
    3: 1,   # MID
    4: 0,   # FWD
}

DEFENSIVE_CONTRIBUTION_POINTS = 2  # all positions, threshold varies
DEFENSIVE_CONTRIBUTION_THRESHOLD = {
    1: 10,  # GK: defcon >= 10 with CS
    2: 10,  # DEF: defcon >= 10 with CS
    3: 12,  # MID: defcon >= 12 with CS
    4: 12,  # FWD: defcon >= 12 (CS not required for FWD — they get 0 CS pts but still get defcon)
}

GOALS_CONCEDED_PENALTY = {
    1: -1,  # GK: every 2 goals conceded
    2: -1,  # DEF: every 2 goals conceded
    3: 0,
    4: 0,
}
GOALS_CONCEDED_DIVISOR = 2

SAVES_POINTS_PER = 1   # GK only
SAVES_DIVISOR = 3

PENALTY_SAVE_POINTS = 5
PENALTY_MISS_POINTS = -2
OWN_GOAL_POINTS = -2
YELLOW_CARD_POINTS = -1
RED_CARD_POINTS = -3

# Bonus: 1-3 points, awarded by BPS ranking per fixture


def compute_expected_points(
    element_type: int,
    expected_minutes: float,
    expected_goals: float,
    expected_assists: float,
    expected_cs_prob: float,
    expected_goals_conceded: float,
    expected_saves: float,
    expected_bonus: float,
    expected_yellow: float,
    expected_red: float,
    expected_own_goals: float,
    expected_pen_save: float,
    expected_pen_miss: float,
    expected_defcon_prob: float,
) -> dict:
    """
    Compose component expectations into xP through scoring rules.
    Returns breakdown + total.

    expected_defcon_prob: probability of hitting 10+ defensive contributions
    AND keeping a clean sheet (joint probability). Only applies to GK/DEF.
    """
    # Minutes: probability of 60+ vs 1-59 vs 0
    if expected_minutes >= 60:
        p_full = min(expected_minutes / 90.0, 1.0)
        p_sub = (1.0 - p_full) * 0.5
        p_absent = 1.0 - p_full - p_sub
    else:
        p_full = expected_minutes / 90.0
        p_sub = min((expected_minutes / 45.0), 1.0) - p_full
        p_absent = 1.0 - p_full - p_sub

    minutes_xp = p_full * MINUTES_POINTS["full"] + p_sub * MINUTES_POINTS["sub"]

    goals_xp = expected_goals * GOALS_POINTS[element_type]
    assists_xp = expected_assists * ASSISTS_POINTS
    cs_xp = expected_cs_prob * CLEAN_SHEET_POINTS[element_type]

    defcon_xp = expected_defcon_prob * DEFENSIVE_CONTRIBUTION_POINTS

    gc_xp = 0.0
    if element_type in (1, 2):
        gc_xp = (expected_goals_conceded / GOALS_CONCEDED_DIVISOR) * GOALS_CONCEDED_PENALTY[element_type]

    saves_xp = 0.0
    if element_type == 1:
        saves_xp = (expected_saves / SAVES_DIVISOR) * SAVES_POINTS_PER

    bonus_xp = expected_bonus
    cards_xp = expected_yellow * YELLOW_CARD_POINTS + expected_red * RED_CARD_POINTS
    og_xp = expected_own_goals * OWN_GOAL_POINTS
    pen_xp = expected_pen_save * PENALTY_SAVE_POINTS + expected_pen_miss * PENALTY_MISS_POINTS

    total = (
        minutes_xp + goals_xp + assists_xp + cs_xp + defcon_xp
        + gc_xp + saves_xp + bonus_xp + cards_xp + og_xp + pen_xp
    )

    return {
        "minutes": round(minutes_xp, 3),
        "goals": round(goals_xp, 3),
        "assists": round(assists_xp, 3),
        "clean_sheet": round(cs_xp, 3),
        "defensive_contribution": round(defcon_xp, 3),
        "goals_conceded": round(gc_xp, 3),
        "saves": round(saves_xp, 3),
        "bonus": round(bonus_xp, 3),
        "cards": round(cards_xp, 3),
        "own_goals": round(og_xp, 3),
        "penalties": round(pen_xp, 3),
        "total_xp": round(total, 3),
    }
