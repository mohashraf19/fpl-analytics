"""
FPL scoring rules for 2026-27 season, verified against actual data.
Used to compose component predictions into expected points (xP).
"""

import numpy as np
from scipy.stats import poisson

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

# Defensive contribution: 2 pts for hitting a per-match stat threshold. Verified
# 2026-12 vs LiveFPL: it is INDEPENDENT of clean sheets (a defender earns it whether
# the team keeps a CS or concedes five) and awarded to all outfield positions. DEF
# counts CBIT (clearances+blocks+interceptions+tackles); MID/FWD count CBIRT (adds
# ball recoveries), hence the higher threshold. No minutes minimum is documented.
DEFENSIVE_CONTRIBUTION_POINTS = 2
DEFENSIVE_CONTRIBUTION_THRESHOLD = {
    1: 10,  # GK: nominal; GKs effectively never qualify (no official GK threshold)
    2: 10,  # DEF: 10 CBIT
    3: 12,  # MID: 12 CBIRT
    4: 12,  # FWD: 12 CBIRT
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


def minutes_state_probs(expected_minutes: float, p_60: float | None = None) -> tuple[float, float, float]:
    """Return (p_full, p_sub, p_absent) for a fixture.

    `p_60` is the calibrated P(60+ minutes) from the minutes classifier. When
    supplied it is used directly; the expected_minutes-derived ratio below is a
    heuristic kept only for callers that have no classifier output.
    """
    if p_60 is not None:
        p_full = min(max(p_60, 0.0), 1.0)
        # Remaining mass splits between a cameo and not playing, weighted by how
        # many minutes are expected beyond what p_full already accounts for.
        residual = 1.0 - p_full
        if residual <= 0:
            return p_full, 0.0, 0.0
        leftover_minutes = max(expected_minutes - p_full * 75.0, 0.0)
        p_sub = min(residual, leftover_minutes / 30.0)
        return p_full, p_sub, max(residual - p_sub, 0.0)

    if expected_minutes >= 60:
        p_full = min(expected_minutes / 90.0, 1.0)
        p_sub = (1.0 - p_full) * 0.5
    else:
        p_full = expected_minutes / 90.0
        p_sub = min((expected_minutes / 45.0), 1.0) - p_full
    return p_full, p_sub, max(1.0 - p_full - p_sub, 0.0)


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
    availability: float = 1.0,
    p_60: float | None = None,
) -> dict:
    """
    Compose component expectations into xP through scoring rules.
    Returns breakdown + total.

    expected_defcon_prob: probability of hitting the player's position defensive-
    contribution threshold (DEF 10 CBIT, MID/FWD 12 CBIRT) in the match. Independent
    of clean sheets, and awarded to all outfield positions — NOT a joint-with-CS or
    GK/DEF-only quantity (the feature `defcon_rate` is the plain per-position hit rate).

    availability: 0-1 news-based multiplier (injury, suspension, rotation risk
    from chance_of_playing). Scales EVERY component, because a player who does
    not take the pitch scores nothing at all — not goals, not bonus, not a clean
    sheet. The component models cannot know this themselves: they are trained
    without cop/status (those have no point-in-time history and leaked), so they
    still project healthy returns for a player who is suspended today. Keeping
    the correction here, outside the learned models, is also what lets xP be
    overridden by hand when press-conference news lands.

    p_60: calibrated P(60+ minutes) from the minutes classifier, if available.
    """
    p_full, p_sub, p_absent = minutes_state_probs(expected_minutes, p_60)

    minutes_xp = p_full * MINUTES_POINTS["full"] + p_sub * MINUTES_POINTS["sub"]

    goals_xp = expected_goals * GOALS_POINTS[element_type]
    assists_xp = expected_assists * ASSISTS_POINTS

    # Clean sheets require 60+ minutes. The CS model is trained on a target that
    # only fires at 60+ (verified: 0 rows have clean_sheets>0 with minutes<60),
    # so expected_cs_prob ALREADY encodes the chance of playing the full match.
    # Do NOT multiply by p_full again — that double-counts and quietly docks every
    # nailed defender/keeper. (Removed a bad gate added earlier this session.)
    cs_xp = expected_cs_prob * CLEAN_SHEET_POINTS[element_type]
    defcon_xp = expected_defcon_prob * DEFENSIVE_CONTRIBUTION_POINTS

    gc_xp = 0.0
    if element_type in (1, 2):
        # The goals-conceded penalty only applies when the player reaches 60+ minutes
        # (FPL rule), so gate by p_full. expected_goals_conceded is a goals MAGNITUDE
        # (~1.2 goals/match), not a 60+-encoded probability like expected_cs_prob, so
        # this adds the missing minutes gate rather than double-counting it.
        gc_xp = p_full * (expected_goals_conceded / GOALS_CONCEDED_DIVISOR) * GOALS_CONCEDED_PENALTY[element_type]

    saves_xp = 0.0
    if element_type == 1:
        saves_xp = (expected_saves / SAVES_DIVISOR) * SAVES_POINTS_PER

    bonus_xp = expected_bonus
    cards_xp = expected_yellow * YELLOW_CARD_POINTS + expected_red * RED_CARD_POINTS
    og_xp = expected_own_goals * OWN_GOAL_POINTS
    pen_xp = expected_pen_save * PENALTY_SAVE_POINTS + expected_pen_miss * PENALTY_MISS_POINTS

    a = min(max(availability, 0.0), 1.0)
    minutes_xp *= a
    goals_xp *= a
    assists_xp *= a
    cs_xp *= a
    defcon_xp *= a
    gc_xp *= a
    saves_xp *= a
    bonus_xp *= a
    cards_xp *= a
    og_xp *= a
    pen_xp *= a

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
        "p_full": round(p_full, 3),
        "p_sub": round(p_sub, 3),
        "p_absent": round(p_absent, 3),
        "availability": round(a, 3),
        "total_xp": round(total, 3),
    }


# ---------------------------------------------------------------------------
# Distributional composition (Phase 4 → distributional upgrade)
# ---------------------------------------------------------------------------
#
# The point-estimate composition above gives the MEAN xP, which is correct for
# linear scoring terms (goals/assists points are linear in the count). What it
# cannot give is the SHAPE of the return: P(haul), the ceiling, the variance.
# Those are what decisions actually need — captaincy wants a high ceiling, a
# differential wants upside, and ranking premium starters needs more than a
# mean that is dominated by appearance points.
#
# We model each component as a distribution and convolve them into a total
# points pmf. By construction its mean equals total_xp (minus small negative
# terms we omit for speed), so calibration is preserved while P(haul) and the
# ceiling fall out natively — replacing the separate haul classifier and the
# HAUL_UPLIFT_SCALE hack.

_POINT_OFFSET = 10   # grid runs from -_POINT_OFFSET upward (cards/GC go negative)
_MAX_POINTS = 35     # a 3-goal + bonus GK haul tops out well under this

# Caps on the CONDITIONAL (per-appearance) scoring rate used to shape the
# distribution. The marginal expectation is divided by p_played to get the rate
# "when he actually plays"; for a fringe player (p_played ~ 0.3) a modest model
# over-prediction explodes into an impossible rate (e.g. 2.6 goals/appearance),
# producing a fat tail and a nonsense ceiling. No player realistically exceeds
# these in expectation (elite strikers sit ~0.8-0.9 goals/appearance), so the
# caps clamp only pathological cases and leave genuine premiums untouched. They
# shape the distribution ONLY — the ranking mean (total_xp) is computed elsewhere.
_MAX_GOAL_RATE = 1.25
_MAX_ASSIST_RATE = 0.75


def _delta(points_grid_len: int, value: int, prob: float) -> np.ndarray:
    v = np.zeros(points_grid_len)
    idx = value + _POINT_OFFSET
    if 0 <= idx < points_grid_len:
        v[idx] = prob
    return v


def _poisson_points_pmf(grid_len: int, lam: float, pts_per: int, kmax: int = 6) -> np.ndarray:
    """pmf over points contributed by a Poisson(lam) count scored pts_per each."""
    v = np.zeros(grid_len)
    lam = max(lam, 0.0)
    for k in range(kmax + 1):
        p = poisson.pmf(k, lam) if lam > 0 else (1.0 if k == 0 else 0.0)
        idx = k * pts_per + _POINT_OFFSET
        if 0 <= idx < grid_len:
            v[idx] += p
    # dump tail mass into the last modelled k so probabilities sum ~1
    tail = max(1.0 - v.sum(), 0.0)
    idx = kmax * pts_per + _POINT_OFFSET
    if 0 <= idx < grid_len:
        v[idx] += tail
    return v


def _bonus_pmf(grid_len: int, expected_bonus: float) -> np.ndarray:
    """DEPRECATED. Spread the bonus mean across two adjacent integers.

    Kept only for reference. This understated the tail badly: for a striker
    whose marginal E[bonus] is ~0.3 it puts all mass at 0/1 and NEVER at 2/3,
    so a bonus-driven haul was impossible. Replaced by the returns-conditioned
    table below (bonus is overwhelmingly triggered by goals/assists).
    """
    b = min(max(expected_bonus, 0.0), 3.0)
    lo = int(np.floor(b))
    hi = min(lo + 1, 3)
    frac = b - lo
    v = np.zeros(grid_len)
    v[lo + _POINT_OFFSET] += (1.0 - frac)
    if hi != lo:
        v[hi + _POINT_OFFSET] += frac
    return v


# Empirical P(bonus | attacking returns), from player_fixtures (minutes>0, n=4314
# as of 2026-12-06). Bonus is driven by returns, not modelled independently.
# At r>=1 it is position-independent (a goal is a goal); at r=0 only DEF/GK pick
# up clean-sheet-driven bonus, so r=0 is split by position.
_BONUS_GIVEN_RETURNS = {
    1: {0: 0.542, 1: 0.148, 2: 0.157, 3: 0.153},
    2: {0: 0.092, 1: 0.118, 2: 0.289, 3: 0.500},
    3: {0: 0.000, 1: 0.091, 2: 0.182, 3: 0.727},
}
_BONUS_R0_BY_POS = {
    1: {0: 0.875, 1: 0.032, 2: 0.043, 3: 0.050},
    2: {0: 0.944, 1: 0.031, 2: 0.017, 3: 0.007},
    3: {0: 0.993, 1: 0.005, 2: 0.001, 3: 0.001},
    4: {0: 0.997, 1: 0.003, 2: 0.000, 3: 0.000},
}


def _bonus_table(returns: int, element_type: int) -> dict:
    """P(bonus=0..3 | attacking returns, position). Returns capped at 3."""
    if returns <= 0:
        return _BONUS_R0_BY_POS.get(element_type, _BONUS_R0_BY_POS[4])
    return _BONUS_GIVEN_RETURNS.get(min(returns, 3), _BONUS_GIVEN_RETURNS[3])


def _poisson_vec(lam: float, kmax: int) -> list[float]:
    """Poisson pmf for k=0..kmax with the tail absorbed into the top bucket."""
    lam = max(lam, 0.0)
    v = [poisson.pmf(k, lam) if lam > 0 else (1.0 if k == 0 else 0.0) for k in range(kmax + 1)]
    s = sum(v)
    if s < 1.0:
        v[kmax] += 1.0 - s
    return v


def _saves_points_pmf(grid_len: int, lam: float, kmax: int = 15) -> np.ndarray:
    """pmf over GK save points: saves ~ Poisson(lam), points = floor(saves/3)."""
    v = np.zeros(grid_len)
    for ks, p in enumerate(_poisson_vec(lam, kmax)):
        idx = (ks // SAVES_DIVISOR) * SAVES_POINTS_PER + _POINT_OFFSET
        if 0 <= idx < grid_len:
            v[idx] += p
    return v


def _gc_penalty_pmf_given_conceded(grid_len: int, lam: float, element_type: int, kmax: int = 9) -> np.ndarray:
    """pmf over GK/DEF goals-conceded penalty GIVEN at least one conceded.

    Used only in the no-clean-sheet branch (a clean sheet means gc==0, no
    penalty), so we condition on gc>=1. penalty = -(gc // 2).
    """
    pen = GOALS_CONCEDED_PENALTY[element_type]
    v = np.zeros(grid_len)
    lam = max(lam, 1e-9)
    p0 = poisson.pmf(0, lam)
    denom = max(1.0 - p0, 1e-9)
    acc = 0.0
    for gc in range(1, kmax + 1):
        p = poisson.pmf(gc, lam) / denom
        idx = (gc // GOALS_CONCEDED_DIVISOR) * pen + _POINT_OFFSET
        if 0 <= idx < grid_len:
            v[idx] += p
        acc += p
    if acc < 1.0:
        idx = (kmax // GOALS_CONCEDED_DIVISOR) * pen + _POINT_OFFSET
        if 0 <= idx < grid_len:
            v[idx] += 1.0 - acc
    return v


def compute_points_distribution(
    element_type: int,
    expected_minutes: float,
    expected_goals: float,
    expected_assists: float,
    expected_cs_prob: float,
    expected_bonus: float,
    expected_defcon_prob: float,
    expected_goals_conceded: float = 0.0,
    expected_saves: float = 0.0,
    availability: float = 1.0,
    p_60: float | None = None,
    haul_threshold: int = 5,
    return_pmf: bool = False,
) -> dict:
    """Convolve component distributions into a total-points pmf.

    Returns mean (≈ total_xp from compute_expected_points), p_haul, ceiling
    (p90), floor (p10) and std. Negative-only terms (cards, own goals) are
    omitted — they barely shift the mean and never create a haul — so the
    returned mean is the positive-return mean, used for the decision score,
    not as a replacement for total_xp.
    """
    grid_len = _POINT_OFFSET + _MAX_POINTS + 1
    p_full, p_sub, p_absent = minutes_state_probs(expected_minutes, p_60)
    a = min(max(availability, 0.0), 1.0)
    p_played = p_full + p_sub

    def conv(a_pmf, b_pmf):
        full = np.convolve(a_pmf, b_pmf)
        out = np.zeros(grid_len)
        seg = full[_POINT_OFFSET:_POINT_OFFSET + grid_len]
        out[:len(seg)] = seg
        return out

    if p_played <= 1e-9:
        # Never plays: all mass at 0.
        total_pmf = _delta(grid_len, 0, 1.0)
    else:
        # The component means (goals, assists, bonus) and expected_cs_prob are
        # MARGINAL — they already fold in the chance of not playing. To avoid
        # double-counting minutes (the same bug removed from xP), convert them to
        # rates GIVEN the player is on the pitch: λ' = λ / p_played. CS fires only
        # at 60+, so its conditional rate is p_cs / p_full and it enters the full
        # branch alone. The mix below then restores the marginal mean exactly.
        g_rate = min(expected_goals / p_played, _MAX_GOAL_RATE)
        a_rate = min(expected_assists / p_played, _MAX_ASSIST_RATE)
        d_rate = min(max(expected_defcon_prob / p_played, 0.0), 1.0)
        gc_rate = max(expected_goals_conceded / p_played, 0.0)
        saves_rate = max(expected_saves / p_played, 0.0)
        cs_full_rate = min(max(expected_cs_prob / p_full, 0.0), 1.0) if p_full > 1e-9 else 0.0

        # Joint goals + assists + bonus, with bonus conditioned on the number of
        # attacking returns (r = goals + assists). This is the key fix: bonus is
        # not independent of returns — a returning attacker gets 2-3 bonus 30-50%
        # of the time, which is where the haul tail comes from. Enumerate small
        # goal/assist counts (tail absorbed) and look the bonus pmf up per r.
        gpts, apts = GOALS_POINTS[element_type], ASSISTS_POINTS
        gp = _poisson_vec(g_rate, 5)
        ap = _poisson_vec(a_rate, 4)
        returns_pmf = np.zeros(grid_len)
        for kg, pg in enumerate(gp):
            for ka, pa in enumerate(ap):
                att = kg * gpts + ka * apts
                btab = _bonus_table(kg + ka, element_type)
                pga = pg * pa
                for b, pb in btab.items():
                    idx = att + b + _POINT_OFFSET
                    if 0 <= idx < grid_len:
                        returns_pmf[idx] += pga * pb

        defcon = (
            _delta(grid_len, DEFENSIVE_CONTRIBUTION_POINTS, d_rate)
            + _delta(grid_len, 0, 1 - d_rate)
        )
        # Base attacking return (goals+assists+bonus+defcon), no minutes/CS/GC/saves.
        returns_base = conv(returns_pmf, defcon)

        cs_pts = CLEAN_SHEET_POINTS[element_type]

        # Full (60+) branch. For GK/DEF, clean sheet and goals-conceded penalty are
        # mutually exclusive (a CS means 0 conceded), so split instead of treating
        # them as independent terms: CS -> +cs_pts, no GC penalty; no-CS -> GC
        # penalty conditioned on >=1 conceded. GK saves go in the full branch.
        full_core = returns_base
        if element_type == 1 and saves_rate > 0:
            full_core = conv(full_core, _saves_points_pmf(grid_len, saves_rate))
        if element_type in (1, 2):
            cs_part = conv(full_core, _delta(grid_len, cs_pts, 1.0))
            nocs_part = conv(full_core, _gc_penalty_pmf_given_conceded(grid_len, gc_rate, element_type))
            full_core = cs_full_rate * cs_part + (1 - cs_full_rate) * nocs_part
        else:
            # MID get +1 CS, FWD get 0; no GC penalty either way.
            full_core = (
                cs_full_rate * conv(full_core, _delta(grid_len, cs_pts, 1.0))
                + (1 - cs_full_rate) * full_core
            )
        full_branch = conv(_delta(grid_len, 2, 1.0), full_core)

        # Sub (1-59) branch: no clean sheet possible, saves/GC negligible at short
        # minutes — kept out for simplicity.
        sub_branch = conv(_delta(grid_len, 1, 1.0), returns_base)

        total_pmf = (
            _delta(grid_len, 0, p_absent)
            + p_sub * sub_branch
            + p_full * full_branch
        )

    # Availability thins surviving mass toward "absent"
    if a < 1.0:
        total_pmf = a * total_pmf + (1 - a) * _delta(grid_len, 0, 1.0)

    s = total_pmf.sum()
    if s > 0:
        total_pmf = total_pmf / s

    points = np.arange(grid_len) - _POINT_OFFSET
    mean = float((points * total_pmf).sum())
    var = float((points ** 2 * total_pmf).sum() - mean ** 2)
    cdf = np.cumsum(total_pmf)
    ceiling = float(points[np.searchsorted(cdf, 0.90)]) if s > 0 else mean
    floor = float(points[np.searchsorted(cdf, 0.10)]) if s > 0 else mean
    haul_idx = haul_threshold + _POINT_OFFSET
    p_haul = float(total_pmf[haul_idx:].sum()) if haul_idx < grid_len else 0.0

    # Conditional mean given the player appears — strips out minutes dilution,
    # so ranking by it isolates "how good is he when he plays" (the quality
    # signal the blend tries to supply). Absent mass contributes 0, so this is
    # just the marginal mean scaled up by 1/p_played.
    p_appear = p_played * a
    mean_if_played = float(mean / p_appear) if p_appear > 1e-6 else mean

    out = {
        "mean": round(mean, 3),
        "mean_if_played": round(mean_if_played, 3),
        "p_haul": round(p_haul, 4),
        "ceiling": ceiling,
        "floor": floor,
        "std": round(var ** 0.5, 3),
    }
    if return_pmf:
        # The full points pmf over `points` (= np.arange(grid_len) - _POINT_OFFSET),
        # i.e. outcomes from -_POINT_OFFSET upward. The Monte Carlo rank engine draws
        # from this directly; everyone else reads the scalar summaries above. Not
        # rounded (draws need the exact normalised mass). points[0] == -_POINT_OFFSET.
        out["pmf"] = total_pmf
        out["points"] = points
    return out
