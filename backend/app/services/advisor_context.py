"""Step 2 of the advisor bot: the grounded advice-context assembler.

Given the saved manager id, compose ONE structured snapshot for the upcoming GW that
the step-3 agent loop will narrate and (per the blend) may override. This is the
deterministic / optimiser half of the blend — every number here comes from the model
via the step-1 tools, and the small "recommendation" fields are explicit heuristics the
LLM is free to override (each carries the rule + threshold it used).

No LLM, no API key. Fully testable on its own. Rank-agnostic for now (no EO weighting).
"""
from __future__ import annotations

from typing import Optional

from sqlalchemy.orm import Session

from app.services import advisor_tools as tools

# Heuristic: a single transfer churns a player (and risks a price/ownership swing) for a
# one-GW gain. Below this xP uplift, default to HOLDING — but say so, so the LLM can
# override when fixtures/injuries justify it. Not a hard rule.
HOLD_THRESHOLD_XP = 1.0

# A "differential" captain: the best upside pick leaguewide that you don't own, or own
# at low ownership. Flagged so the agent can weigh a rank-mover against the safe pick.
DIFFERENTIAL_OWNERSHIP_PCT = 15.0


async def build_advice_context(db: Session) -> dict:
    """Assemble the single-GW grounded advice snapshot for the saved manager."""
    mid = tools._manager_id()  # raises ToolError if unset

    profile = await tools.get_manager_profile(db)
    team = await tools.get_my_team(db)
    free_transfers = team.get("free_transfers", 1)

    # captaincy: one leaguewide p_haul ranking (no FPL call); derive owned from the squad
    all_caps = tools.get_captaincy_options(db, top_n=100, owned_only=False)["captains"]
    owned_ids = {s["player_id"] for s in team.get("squad", [])}
    owned_caps = [c for c in all_caps if c["player_id"] in owned_ids]
    best_owned = owned_caps[0] if owned_caps else None
    best_overall = all_caps[0] if all_caps else None

    transfers = await tools.suggest_transfers(db, free_transfers=free_transfers, top_n=8)
    lineup = await tools.plan_bench(db)

    gw = team.get("gameweek") or lineup.get("gameweek") or transfers.get("gameweek")

    # --- derived (optimiser-side) signals, each labelled with its rule ---

    # transfer recommendation: hold vs best single swap
    suggestions = transfers.get("suggestions", [])
    best_single = suggestions[0] if suggestions else None
    best_net = best_single["net_uplift"] if best_single else 0.0
    recommend_hold = (best_single is None) or (best_net < HOLD_THRESHOLD_XP)
    transfer_rec = {
        "action": "hold" if recommend_hold else "transfer",
        "rule": f"hold unless best single net xP uplift >= {HOLD_THRESHOLD_XP} (heuristic, override-able)",
        "best_single": best_single,
        "best_net_uplift": best_net,
        "package": transfers.get("package", []),
        "package_uplift": transfers.get("package_uplift"),
        "note": transfers.get("hold_option", {}).get("note"),
    }

    # captaincy recommendation: safe (best owned) + the differential angle
    diff_is_notable = bool(
        best_overall
        and best_owned
        and best_overall["player_id"] != best_owned["player_id"]
    )
    captaincy = {
        "ranked_by": "p_haul",
        "recommended_owned": best_owned,
        "best_leaguewide": best_overall,
        "differential_available": diff_is_notable,
        "differential_note": (
            f"{best_overall['web_name']} has the leaguewide-best p_haul "
            f"({best_overall['p_haul']}) and you {'own' if best_overall['player_id'] in owned_ids else 'do NOT own'} him."
            if best_overall else None
        ),
        "owned_options": owned_caps[:5],
    }

    # lineup / bench: where the optimal XI differs from what's currently set
    lineup_changes = []
    for row in lineup.get("squad", []):
        if not isinstance(row, dict):
            continue
        cur = row.get("current_starting")
        rec = row.get("recommended_starting")
        if cur is not None and rec is not None and cur != rec:
            lineup_changes.append({
                "player_id": row.get("player_id"),
                "web_name": row.get("web_name"),
                "position": row.get("position"),
                "xp": row.get("xp"),
                "move": "bench" if cur and not rec else "start",
            })
    bench = {
        "recommended_captain": lineup.get("captain"),
        "recommended_vice": lineup.get("vice_captain"),
        "optimal_starting_xp": lineup.get("starting_xp"),
        "changes_vs_current": lineup_changes,
        "bench_alert": bool(lineup_changes),
    }

    # squad watch: the lowest-xP players you're currently starting (transfer-out candidates)
    starters = [s for s in team.get("squad", []) if s.get("starting")]
    squad_watch = sorted(starters, key=lambda s: s.get("xp", 0))[:3]

    return {
        "gameweek": gw,
        "manager_id": mid,
        "manager": {
            "name": profile.get("manager_name"),
            "team_name": profile.get("team_name"),
            "overall_rank": profile.get("overall_rank"),
            "overall_points": profile.get("overall_points"),
        },
        "squad": {
            "bank_m": team.get("bank_m"),
            "total_value_m": team.get("total_value_m"),
            "free_transfers": free_transfers,
            "free_transfers_source": team.get("free_transfers_source"),
            "players": team.get("squad", []),
            "watch_lowest_xp_starters": squad_watch,
        },
        "captaincy": captaincy,
        "transfers": transfer_rec,
        "transfer_alternatives": suggestions,
        "lineup": bench,
        "assumptions": [
            f"free transfers = {free_transfers} ({team.get('free_transfers_source')})",
            "single-GW horizon",
            "rank-agnostic: no effective-ownership / EO weighting yet",
            f"recommendations are optimiser heuristics the advisor may override "
            f"(hold threshold {HOLD_THRESHOLD_XP} xP)",
        ],
    }


# convenience sync wrapper (step-3 endpoint is async and will call build_advice_context
# directly; this is for scripts/tests)
def build_advice_context_sync(db: Optional[Session] = None) -> dict:
    from app.db import SessionLocal
    own = db is None
    db = db or SessionLocal()
    try:
        return tools._run(build_advice_context(db))
    finally:
        if own:
            db.close()
