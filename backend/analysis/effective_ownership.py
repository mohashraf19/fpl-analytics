"""
Phase 5-6: Effective ownership (EO) + the flat "move my rank" scorer.

EO is NOT in the FPL API. The API gives overall `selected_by_percent` only — no
captaincy, no rank bracket. We compute real bracket EO ourselves by sampling K actual
manager teams (see `services.fpl_client.compute_effective_ownership`) and aggregating
here.

Key identity: a manager's `multiplier` for a player is 0 (bench) / 1 (starting) /
2 (captain) / 3 (triple-captain). Averaging the multiplier across a bracket of managers
captures ownership AND captaincy in a single number:

    EO[p] = 100 * mean_over_managers( multiplier of p )

A benched copy scores nothing and contributes 0, exactly as it should.

This module is pure (no network) so it is unit-testable and runnable as a script against
cached picks. Network fetching lives in services.fpl_client.

Usage:
    cd backend
    venv/Scripts/python -m analysis.effective_ownership <manager_id>
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


EO_LEAGUE_ID = 314  # FPL's "Overall" classic league — every entry, ranked
PAGE_SIZE = 50      # managers per standings page


def aggregate_eo(picks_by_manager: dict[int, list[dict]]) -> dict[int, float]:
    """Compute effective ownership from a set of sampled manager teams.

    `picks_by_manager`: {manager_id: picks}, where picks is the FPL
    `entry/{id}/event/{gw}/picks/` -> "picks" list of
    {"element": pid, "multiplier": 0|1|2|3, ...}.

    Returns {player_id: eo_percent}. A player absent from every sampled team
    simply never appears (EO 0)."""
    n = len(picks_by_manager)
    if n == 0:
        return {}
    totals: dict[int, float] = {}
    for picks in picks_by_manager.values():
        for pk in picks:
            pid = pk["element"]
            totals[pid] = totals.get(pid, 0.0) + float(pk.get("multiplier", 0))
    return {pid: 100.0 * t / n for pid, t in totals.items()}


def your_multipliers(picks: list[dict]) -> dict[int, int]:
    """Your own team's multiplier per player (0 bench / 1 start / 2 cap / 3 TC).
    This is what we compare against the field's EO."""
    return {pk["element"]: int(pk.get("multiplier", 0)) for pk in picks}


def rank_swing(
    your_mult: dict[int, int],
    eo: dict[int, float],
    xp: dict[int, float],
    player_ids: set[int] | None = None,
) -> dict[int, float]:
    """Flat analytic expected rank movement, per player, per expected point.

        swing[p] = (your_mult[p] - eo[p]/100) * xp[p]

    Reading:
      - your_mult[p] is YOUR copies of p that score (0/1/2/3).
      - eo[p]/100 is the field's average copies of p that score.
      - (your - field) is your net exposure to p relative to the bracket.
      - times xp[p] -> expected points gained (+) or lost (-) on the field from p.

    Positive => owning/captaining p pulls you UP the bracket in expectation.
    Negative => p is a rank risk: the field scores more from p than you do, so if p
    returns you bleed rank (classic "template player you don't own").

    The sum over all players is your expected score minus the field's expected score —
    i.e. E[D], your expected rank drift for the GW, decomposed by player. The Monte
    Carlo engine (simulate_player_scores / rank_stats) reproduces this mean exactly
    but adds the distribution shape and your actual rank among the K sampled teams,
    which this flat form cannot see."""
    pids = player_ids if player_ids is not None else (set(eo) | set(your_mult) | set(xp))
    out: dict[int, float] = {}
    for p in pids:
        ym = your_mult.get(p, 0)
        e = eo.get(p, 0.0) / 100.0
        x = xp.get(p, 0.0)
        out[p] = (ym - e) * x
    return out


# ---------------------------------------------------------------------------
# Variance-aware "move my rank" scorer
# ---------------------------------------------------------------------------
# WHY variance: maximizing E[rank gain] == maximizing xP (EO cancels from any
# expected-value decision — proven). EO changes a DECISION only through the
# variance of your score relative to the field:
#
#   D = Σ_p (your_mult_p − EO_p/100) · S_p         (S_p = player p's GW points)
#   E[D]   = Σ (your_mult_p − EO_p/100) · xP_p     (net rank drift, = the flat form)
#   Var[D] = Σ (your_mult_p − EO_p/100)² · Var[S_p]  (ignores cross-player corr —
#                                                     the analytic approximation;
#                                                     Monte Carlo adds correlation)
#
# Chasing rank wants UPSIDE in D (take variance: own what the field doesn't, so a
# haul vaults you). Protecting rank wants to cap DOWNSIDE (shed variance: track the
# template, move with the pack). We score every option by both an upper and a lower
# quantile of D and show them side by side.

Z_QUANTILE = 1.0  # ~84th/16th percentile band on D; the chase/protect aggressiveness


def relative_score_moments(
    your_mult: dict[int, int],
    eo: dict[int, float],
    xp: dict[int, float],
    var: dict[int, float],
) -> tuple[float, float]:
    """(mean, std) of D = your score minus the field's, in points.

    `var[p]` is Var[S_p] (= pred_std**2). Only players appearing in any input
    contribute; everyone else has weight 0 (not owned by you or the field)."""
    mu = 0.0
    v = 0.0
    pids = set(eo) | set(your_mult) | set(xp)
    for p in pids:
        w = your_mult.get(p, 0) - eo.get(p, 0.0) / 100.0
        mu += w * xp.get(p, 0.0)
        v += w * w * var.get(p, 0.0)
    return mu, v ** 0.5


def chase_protect_utils(mu: float, sigma: float, z: float = Z_QUANTILE) -> tuple[float, float]:
    """Upper and lower quantile of D: (chase, protect).

    chase  = mu + z*sigma : the rank you'd reach on a good-variance outcome —
             what a rank-chaser is playing for.
    protect= mu - z*sigma : your downside floor — what a rank-defender wants to lift.

    Note the field term in mu is constant across the options of a single decision,
    so the chase/protect ORDERING of options is driven by your own mean (xP) traded
    against the spread each option carries. A low-xP punt still has to overcome its
    mean deficit to win the chase ranking — this is a tradeoff, not a low-EO bias."""
    return mu + z * sigma, mu - z * sigma


# ---------------------------------------------------------------------------
# Monte Carlo rank engine
# ---------------------------------------------------------------------------
# WHY Monte Carlo when the analytic form exists: under independent per-player
# draws, the MEAN and VARIANCE of (your score − field-average score) are exactly
# `relative_score_moments` — MC adds nothing there (it's a correctness check, not
# new information). What MC adds is (1) the real distribution SHAPE (skew + the
# discrete haul tail the pmf carries) and (2) your RANK among the K individual
# sampled managers, which the EO-average throws away. Decisions rank on the rank
# distribution: chase = a good-case rank (high quantile of the field you beat),
# protect = the bad-case floor (low quantile).
#
# Architecture: draw the player-outcome matrix S (n_draws × players) ONCE; the
# field score matrix (n_draws × K) is one matmul, also once. A decision (swap the
# captain, start a differential) only changes YOUR multiplier vector, so it's a
# cheap re-score against the fixed S and fixed field matrix — paired on identical
# draws, which is the right (low-variance) way to compare two choices.

import numpy as np


def simulate_player_scores(
    player_ids: list[int],
    player_pmfs: dict[int, list],
    shift: dict[int, float],
    points_grid,
    n_draws: int = 5000,
    seed: int | None = 0,
):
    """Draw an (n_draws × len(player_ids)) matrix of simulated GW points.

    Each player's points = Σ over their fixtures of a draw from that fixture's pmf,
    plus `shift[pid]` (the served-xP alignment). A DGW player has >1 pmf (sampling
    the convolution). A player with no pmf (no fixture / not scored) contributes 0.
    Returns (S, pid_index) where pid_index maps player_id -> column."""
    rng = np.random.default_rng(seed)
    pid_index = {pid: j for j, pid in enumerate(player_ids)}
    S = np.zeros((n_draws, len(player_ids)))
    grid = np.asarray(points_grid) if points_grid is not None else None
    for pid in player_ids:
        pmfs = player_pmfs.get(pid)
        if not pmfs or grid is None:
            continue  # stays 0 (blank / unscored)
        col = pid_index[pid]
        acc = np.zeros(n_draws)
        for pmf in pmfs:
            p = np.asarray(pmf, dtype=float)
            p = p / p.sum() if p.sum() > 0 else p
            acc += rng.choice(grid, size=n_draws, p=p)
        S[:, col] = acc + shift.get(pid, 0.0)
    return S, pid_index


def field_score_matrix(
    field_picks: dict[int, list[dict]], pid_index: dict[int, int], S
):
    """(n_draws × K) matrix: each sampled manager's total GW points per draw.

    M[p, j] = manager j's multiplier for player p; field_scores = S @ M. A player a
    manager owns that isn't in pid_index (no draws) contributes 0, exactly as S does."""
    managers = list(field_picks.keys())
    n_players = S.shape[1]
    M = np.zeros((n_players, len(managers)))
    for j, mid in enumerate(managers):
        for pk in field_picks[mid]:
            col = pid_index.get(pk["element"])
            if col is not None:
                M[col, j] += float(pk.get("multiplier", 0))
    return S @ M  # (n_draws, K)


def rank_stats(
    your_mult: dict[int, int],
    pid_index: dict[int, int],
    S,
    field_scores,
    q: float = 0.10,
) -> dict:
    """Score YOUR team against the fixed field, draw by draw, and summarise rank.

    Returns:
      beat_frac   : per-draw fraction of the K field you outscore (the array, so
                    callers can pair two choices on identical draws)
      e_beat      : E[beat_frac] — expected position in the bracket (higher better)
      chase       : tail MEAN of beat_frac over the best q of draws (CVaR). Your
                    good-case bracket position — what a rank-chaser plays for.
      protect     : tail mean over the WORST q of draws — your bad-case floor.
      your_mean   : E[your score]  (for the analytic correctness check)
      field_mean  : E[field-average score]

    chase/protect are tail means, NOT point quantiles: beat_frac only takes K+1
    discrete values, so a p90/p10 quantile lands on a tied level and ranking
    decisions by it degenerates to pick-slot order. A tail mean is continuous and
    separates ties cleanly.
    """
    n_players = S.shape[1]
    yv = np.zeros(n_players)
    for pid, m in your_mult.items():
        col = pid_index.get(pid)
        if col is not None:
            yv[col] = m
    your_scores = S @ yv                      # (n_draws,)
    # fraction of field strictly beaten, per draw
    beat_frac = (your_scores[:, None] > field_scores).mean(axis=1)  # (n_draws,)
    sb = np.sort(beat_frac)
    tail = max(1, int(np.ceil(q * len(sb))))
    return {
        "beat_frac": beat_frac,
        "e_beat": float(beat_frac.mean()),
        "chase": float(sb[-tail:].mean()),    # mean over best q of draws (CVaR)
        "protect": float(sb[:tail].mean()),   # mean over worst q of draws (CVaR)
        "your_mean": float(your_scores.mean()),
        "field_mean": float(field_scores.mean()),
    }


if __name__ == "__main__":
    import asyncio
    from app.db import engine
    from sqlalchemy.orm import Session
    from app.models import Player
    from app.services.fpl_client import (
        compute_effective_ownership, get_manager_picks, get_manager_info,
    )

    manager_id = int(sys.argv[1]) if len(sys.argv) > 1 else None

    async def _run():
        db = Session(bind=engine)
        players = {p.id: p for p in db.query(Player).all()}

        from app.models import Event
        latest = (
            db.query(Event.id)
            .filter(Event.finished == True)
            .order_by(Event.id.desc())
            .first()
        )
        gw = (latest[0] + 1) if latest else 1

        print(f"Sampling elite (top-k) EO for GW{gw}...")
        eo_elite, _ = await compute_effective_ownership(gw, k=100, around_rank=None)

        around = None
        your_mult: dict[int, int] = {}
        if manager_id:
            info = await get_manager_info(manager_id)
            around = info.get("summary_overall_rank")
            picks = (await get_manager_picks(manager_id, gw - 1)).get("picks", [])
            your_mult = your_multipliers(picks)
            print(f"Manager {manager_id} rank {around:,}; sampling your-bracket EO...")

        eo_mine = (
            (await compute_effective_ownership(gw, k=100, around_rank=around))[0]
            if around else eo_elite
        )

        top = sorted(eo_elite.items(), key=lambda kv: kv[1], reverse=True)[:25]
        print(f"\n{'Player':<18}{'EO elite':>10}{'EO mine':>10}{'yours':>7}")
        print("-" * 45)
        for pid, e in top:
            p = players.get(pid)
            nm = p.web_name if p else str(pid)
            print(f"{nm:<18}{e:>9.1f}%{eo_mine.get(pid, 0):>9.1f}%{your_mult.get(pid, 0):>7}")
        db.close()

    asyncio.run(_run())
