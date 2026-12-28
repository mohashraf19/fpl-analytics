"""Tool layer for the FPL advisor chatbot (Phase B — the agentic "move my rank" engine).

STEP 1: the deterministic tool surface. No LLM, no API key. Each function is a
"tool" the agent loop (step 3) will expose to Claude. They wrap the existing
analytics handlers — reusing their logic directly, never via HTTP self-calls —
and return small, JSON-serialisable, *grounded* output: the agent answers only
from what these return.

Design rules (see CLAUDE.md + the step-1 design notes):
- `now_cost` is tenths of a million in the DB. We convert to £m HERE, at the
  tool boundary, exactly once. Nothing downstream converts again.
- Decision tools (`suggest_transfers`, `optimise_squad`) return the top-N ranked
  options WITH their xP deltas, not a single winner — that's what lets the agent
  override the optimiser and explain why.
- `xp` (the served/blended ranking value) and `total_xp` (the raw distributional
  mean) are NOT equal for MID/FWD by design (position-aware served xP, v10). Both
  are returned, labelled, so the agent never presents arithmetic that doesn't add.
- `p_haul` is a *ranking score* for upside, not a quotable calibrated probability
  — its calibration hasn't been re-checked at face value. Tool descriptions say so.
- Rank-agnostic for now: no EO weighting (effective_ownership isn't populated).
  `get_rank_movers` etc. are deferred until EO lands.

Manager ID: read from the FPL_MANAGER_ID env var, falling back to the owner's id.
"""
from __future__ import annotations

import os
import unicodedata
from typing import Any, Optional

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.orm import Session

from app.db import SessionLocal
from app.models import Player, Team
from app.routers import analytics as A

# --- configuration ---------------------------------------------------------

class ToolError(Exception):
    """Raised for a clean, structured tool failure (bad input, missing data)."""


# Persisted target team. Manual entry is saved here and used until changed — it wins
# over the FPL_MANAGER_ID env var (which is only a fallback for fresh/dev setups). No
# hardcoded default: 1897938 ('Omar Shady / mount everest') was never confirmed as the
# owner's team, so the id must be entered explicitly.
import json as _json

_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "advisor_config.json")


def _load_config() -> dict:
    try:
        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            return _json.load(f)
    except (FileNotFoundError, ValueError, OSError):
        return {}


def set_manager_id(manager_id: int) -> dict:
    """Save the FPL entry id to advise on. Persists to disk until changed again
    (the UI's manual-entry field calls this via the step-3 endpoint)."""
    try:
        mid = int(manager_id)
    except (TypeError, ValueError):
        raise ToolError(f"manager_id {manager_id!r} is not a valid integer FPL entry id.")
    if mid <= 0:
        raise ToolError("manager_id must be a positive FPL entry id.")
    cfg = _load_config()
    cfg["manager_id"] = mid
    os.makedirs(os.path.dirname(_CONFIG_PATH), exist_ok=True)
    with open(_CONFIG_PATH, "w", encoding="utf-8") as f:
        _json.dump(cfg, f)
    return {"manager_id": mid, "saved": True}


def get_saved_manager_id() -> Optional[int]:
    """The currently-saved manager id, or None if none has been entered."""
    cfg = _load_config()
    try:
        return int(cfg["manager_id"]) if cfg.get("manager_id") else None
    except (TypeError, ValueError):
        return None


def _manager_id() -> int:
    """The FPL entry id to advise on: saved value first (manual entry, until changed),
    then the FPL_MANAGER_ID env var, else a clear 'enter it' error."""
    saved = get_saved_manager_id()
    if saved:
        return saved
    raw = os.environ.get("FPL_MANAGER_ID")
    if raw:
        try:
            return int(raw)
        except (TypeError, ValueError):
            raise ToolError(f"FPL_MANAGER_ID={raw!r} is not a valid integer FPL entry id.")
    raise ToolError(
        "No FPL manager id set. Enter the entry id of the team to advise on (the number "
        "in your points URL, fantasy.premierleague.com/entry/<id>/) — it's saved until changed."
    )


# --- unit conversion -------------------------------------------------------

def _to_millions(now_cost) -> Optional[float]:
    """Tenths-of-a-million -> £m. The single conversion point."""
    if now_cost is None or not isinstance(now_cost, (int, float)):
        return None
    return round(now_cost / 10.0, 1)


# money keys stored in tenths-of-a-million across the handlers' nested payloads
_MONEY_KEYS = {
    "now_cost", "cost", "bank", "sell_price", "selling_price", "purchase_price",
    "in_cost", "out_cost", "cost_change", "total_cost", "total_value",
    "budget_remaining", "last_deadline_bank",
}


def _moneyize(obj):
    """Recursively convert known money keys from tenths to £m. Used for pass-through
    handlers (plan_bench, optimise_squad, the transfer package) so no raw-tenths value
    reaches the agent and gets quoted 10x wrong."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in _MONEY_KEYS and isinstance(v, (int, float)):
                out[k + "_m"] = _to_millions(v)
            else:
                out[k] = _moneyize(v)
        return out
    if isinstance(obj, list):
        return [_moneyize(x) for x in obj]
    return obj


# --- async retry (FPL API has no timeout set -> transient 5s timeouts) -----

async def _aretry(make_coro, tries: int = 3, base_delay: float = 0.4):
    """Retry a flaky FPL-API coroutine a few times. make_coro() must build a FRESH
    coroutine each call. Raises the last error (with a non-empty message) on failure."""
    import asyncio as _aio
    last = None
    for i in range(tries):
        try:
            return await make_coro()
        except Exception as e:  # noqa: BLE001 — bounded retry over transient network errors
            last = e
            await _aio.sleep(base_delay * (i + 1))
    raise ToolError(f"FPL API call failed after {tries} tries: {type(last).__name__}: {last or 'timeout'}")


# --- grounding helpers -----------------------------------------------------

def _fold(s: str) -> str:
    """Accent-fold + casefold so 'Gross' matches 'Groß', 'Odegaard' -> 'Ødegaard'."""
    nfkd = unicodedata.normalize("NFKD", s)
    stripped = "".join(c for c in nfkd if not unicodedata.combining(c))
    return stripped.casefold().replace("ø", "o").replace("ß", "ss")


def _compact_xp_row(pid: int, players: dict, teams: dict,
                    player_xps: dict, breakdowns: dict) -> dict:
    """One trimmed, labelled xP row. Keeps the numbers the agent must cite and
    drops the 18-field component breakdown (that's what `explain_player` is for)."""
    p = players.get(pid)
    if not p:
        return {}
    bd = breakdowns.get(pid, {})
    xp = round(player_xps.get(pid, 0.0), 3)
    own = float(p.selected_by_percent or 0)
    return {
        "player_id": pid,
        "web_name": p.web_name,
        "team": teams.get(p.team, "?"),
        "position": A.POS_NAMES.get(p.element_type, "?"),
        "cost_m": _to_millions(p.now_cost),
        "ownership_pct": round(own, 1),
        # ranking value (served/blended) vs raw distributional mean. These are NOT
        # equal for MID/FWD and the reason is currently unexplained (CLAUDE.md implies
        # they should match) — surface both, label them, never do arithmetic on them.
        "xp": xp,
        "total_xp": round(bd.get("total_xp", xp), 3),
        "p_haul_score": round(bd.get("p_haul", 0.0), 3),  # upside ranking score, NOT a face-value probability
        "ceiling": round(bd.get("ceiling", xp), 1),
        "floor": round(bd.get("floor", xp), 1),
        # NB breakdown["minutes"] is EXPECTED APPEARANCE POINTS (0-2), not minutes.
        "exp_appearance_pts": round(bd.get("minutes", 0.0), 2),
        "p_start": round(bd.get("p_full", 0.0), 3),
        "p_sub": round(bd.get("p_sub", 0.0), 3),
        "p_absent": round(bd.get("p_absent", 0.0), 3),
    }


# ===========================================================================
# INPUT MODELS (Pydantic) — step 3 generates the Anthropic tool JSON schema
# from these via `.model_json_schema()`.
# ===========================================================================

class SearchPlayerIn(BaseModel):
    name: str = Field(..., description="Player name or fragment, e.g. 'Gross', 'Haaland'.")
    limit: int = Field(5, ge=1, le=20)


class EmptyIn(BaseModel):
    pass


class PlayerXPIn(BaseModel):
    position: Optional[str] = Field(None, description="Filter: GK, DEF, MID or FWD.")
    max_cost_m: Optional[float] = Field(None, description="Max price in £m, e.g. 8.0.")
    team: Optional[str] = Field(None, description="Filter by team short name, e.g. 'ARS'.")
    sort_by: str = Field("xp", description="xp | p_haul | ceiling | differential")
    limit: int = Field(15, ge=1, le=50)


class PlayerIdIn(BaseModel):
    player_id: int


class FixturesIn(BaseModel):
    team: Optional[str] = Field(None, description="Team short name to filter, e.g. 'MCI'.")
    gw: Optional[int] = Field(None, description="Gameweek number to filter.")


class TopNIn(BaseModel):
    top_n: int = Field(10, ge=1, le=50)
    owned_only: bool = Field(False, description="Captaincy: restrict to players in your squad.")


class SuggestTransfersIn(BaseModel):
    free_transfers: int = Field(1, ge=0, le=5, description="Free transfers available (assumed if unknown).")
    top_n: int = Field(10, ge=1, le=30)


class OptimiseSquadIn(BaseModel):
    horizon: int = Field(1, ge=1, le=10, description="GWs to plan over (1 = next GW only).")


# ===========================================================================
# CORE TOOLS
# ===========================================================================

def search_player(db: Session, name: str, limit: int = 5) -> dict:
    """Resolve a name/fragment to player_id(s) so the agent never guesses an id."""
    q = _fold(name.strip())
    if not q:
        raise ToolError("Empty search name.")
    teams = {t.id: t.short_name for t in db.query(Team).all()}
    hits = []
    for p in db.query(Player).all():
        hay = _fold(f"{p.first_name} {p.second_name} {p.web_name}")
        if q in hay:
            hits.append({
                "player_id": p.id,
                "web_name": p.web_name,
                "full_name": f"{p.first_name} {p.second_name}".strip(),
                "team": teams.get(p.team, "?"),
                "position": A.POS_NAMES.get(p.element_type, "?"),
                "cost_m": _to_millions(p.now_cost),
            })
    # exact web_name matches first, then shorter names (closer matches)
    hits.sort(key=lambda h: (_fold(h["web_name"]) != q, len(h["web_name"])))
    return {"query": name, "matches": hits[:limit], "total_matches": len(hits)}


async def get_manager_profile(db: Session) -> dict:
    """Your rank, total points and season start — so the agent can pitch to your situation."""
    mid = _manager_id()
    prof = await _aretry(lambda: A.get_manager_profile(mid))
    if "error" in prof:
        raise ToolError(f"Could not fetch manager {mid}: {prof['error']}")
    prof["manager_id"] = mid
    return prof


async def get_my_team(db: Session) -> dict:
    """Your current squad for the UPCOMING GW, bank, and (assumed) free transfers.

    Built from `_get_current_squad`, which reverts Free Hit and applies pending API
    + manual transfers — so it agrees with suggest_transfers/plan_bench on who you own
    (plain my-team endpoint shows the last GW fielded and would disagree)."""
    mid = _manager_id()
    info, picks = await _aretry(lambda: A._get_current_squad(mid, db))

    players_db = {p.id: p for p in db.query(Player).all()}
    teams_map = {t.id: t.short_name for t in db.query(Team).all()}
    _, player_xps, _ = A._compute_all_xp(db)

    squad = []
    for pick in picks:
        p = players_db.get(pick["element"])
        if not p:
            continue
        own = float(p.selected_by_percent or 0)
        squad.append({
            "player_id": p.id,
            "web_name": p.web_name,
            "position": A.POS_NAMES.get(p.element_type, "?"),
            "element_type": p.element_type,
            "team": teams_map.get(p.team, "?"),
            "cost_m": _to_millions(p.now_cost),
            "xp": round(player_xps.get(p.id, 0.0), 2),
            "ownership_pct": round(own, 1),
            "is_captain": pick.get("is_captain", False),
            "is_vice_captain": pick.get("is_vice_captain", False),
            "multiplier": pick.get("multiplier", 1),
            "starting": pick.get("position", 99) <= 11,
        })
    squad.sort(key=lambda s: (not s["starting"], s["element_type"], -s["xp"]))

    ft, ft_src = _assumed_free_transfers()
    return {
        "manager_id": mid,
        "manager_name": f"{info.get('player_first_name', '')} {info.get('player_last_name', '')}".strip(),
        "team_name": info.get("name", ""),
        "overall_rank": info.get("summary_overall_rank"),
        "overall_points": info.get("summary_overall_points"),
        "bank_m": _to_millions(info.get("last_deadline_bank", 0)),
        "bank_note": "from last deadline; does not reflect pending/manual moves",
        "total_value_m": round(sum(s["cost_m"] for s in squad), 1) if squad else 0.0,
        "free_transfers": ft,
        "free_transfers_source": ft_src,  # 'assumed' — backend can't read the real banked count yet
        "squad_size": len(squad),
        "squad": squad,
    }


def get_player_xp(db: Session, position: Optional[str] = None,
                  max_cost_m: Optional[float] = None, team: Optional[str] = None,
                  sort_by: str = "xp", limit: int = 15) -> dict:
    """Projected xP for the next GW, filterable and sorted. The agent's workhorse lookup."""
    _, player_xps, breakdowns = A._compute_all_xp(db)
    if not player_xps:
        raise ToolError("No xP data available — the model may still be training. Retry shortly.")
    players = {p.id: p for p in db.query(Player).all()}
    teams = {t.id: t.short_name for t in db.query(Team).all()}

    pos = position.upper() if position else None
    if pos and pos not in ("GK", "DEF", "MID", "FWD"):
        raise ToolError(f"position must be GK/DEF/MID/FWD, got {position!r}.")
    max_cost_tenths = int(round(max_cost_m * 10)) if max_cost_m is not None else None

    rows = []
    for pid in player_xps:
        p = players.get(pid)
        if not p:
            continue
        if pos and A.POS_NAMES.get(p.element_type) != pos:
            continue
        if team and teams.get(p.team, "").upper() != team.upper():
            continue
        if max_cost_tenths is not None and p.now_cost > max_cost_tenths:
            continue
        rows.append(_compact_xp_row(pid, players, teams, player_xps, breakdowns))

    keymap = {
        "xp": lambda r: r["xp"],
        "p_haul": lambda r: r["p_haul_score"],
        "ceiling": lambda r: r["ceiling"],
        "differential": lambda r: r["xp"] * (1 - r["ownership_pct"] / 100),
    }
    if sort_by not in keymap:
        raise ToolError(f"sort_by must be one of {list(keymap)}, got {sort_by!r}.")
    rows.sort(key=keymap[sort_by], reverse=True)
    return {"sort_by": sort_by, "count": len(rows), "players": rows[:limit]}


def explain_player(db: Session, player_id: int) -> dict:
    """Deep dive on one player: full xP component breakdown, upside range, and form-vs-luck signal."""
    next_rows, player_xps, breakdowns = A._compute_all_xp(db)
    p = db.query(Player).filter(Player.id == player_id).first()
    if not p:
        raise ToolError(f"No player with id {player_id}. Use search_player first.")
    teams = {t.id: t.short_name for t in db.query(Team).all()}
    bd = breakdowns.get(player_id, {})
    row = next((r for r in next_rows if r["player_id"] == player_id), {})
    signals = A._compute_player_signals(db, player_xps)
    sig = signals.get(player_id) or {}
    return {
        "player_id": player_id,
        "web_name": p.web_name,
        "team": teams.get(p.team, "?"),
        "position": A.POS_NAMES.get(p.element_type, "?"),
        "cost_m": _to_millions(p.now_cost),
        "ownership_pct": round(float(p.selected_by_percent or 0), 1),
        "status": p.status,
        "news": p.news or "",
        "xp": round(player_xps.get(player_id, 0.0), 3),
        "opponent": row.get("opponent", ""),
        "is_home": row.get("is_home", 0) > 0.5,
        "event": row.get("event"),
        "breakdown": bd,  # full component expectations (minutes, goals, assists, CS, bonus, p_haul, ceiling, floor...)
        "signal": sig.get("signal"),
        "signal_detail": sig.get("detail"),
    }


def get_fixtures(db: Session, team: Optional[str] = None, gw: Optional[int] = None) -> dict:
    """Upcoming fixtures with estimated difficulty (our team-strength ratings, not FPL's stale FDR)."""
    rows = A.get_fixture_difficulty(db)  # flat list: team_h_name/team_a_name/event/fdr_home/fdr_away/...
    if team:
        t = team.upper()
        rows = [r for r in rows if t in (str(r.get("team_h_name", "")).upper(),
                                         str(r.get("team_a_name", "")).upper())]
    if gw is not None:
        rows = [r for r in rows if r.get("event") == gw]
    return {"team": team, "gw": gw, "fixtures": rows[:40]}


def get_captaincy_options(db: Session, top_n: int = 10, owned_only: bool = False) -> dict:
    """Captain picks ranked on p_haul (upside / haul probability score), as agreed —
    NOT the endpoint's default captain_value. owned_only restricts to your squad."""
    # pull the full pool (handler caps top_n<=100) so owned_only filters from everyone
    out = A.get_captaincy_picks(db=db, top_n=100)
    if owned_only:
        team = _run(get_my_team(db))
        owned = {s["player_id"] for s in team.get("squad", [])}
        out = [r for r in out if r["player_id"] in owned]
    # re-rank on p_haul (the handler sorted on captain_value); drop its head-to-head
    # confidence fields, which were computed against the captain_value ordering.
    out.sort(key=lambda r: r.get("p_haul", 0.0), reverse=True)
    for r in out:
        for k in ("confidence_vs_next", "beats_next_name", "confidence_label"):
            r.pop(k, None)
    return {"top_n": top_n, "owned_only": owned_only, "ranked_by": "p_haul", "captains": out[:top_n]}


async def suggest_transfers(db: Session, free_transfers: int = 1, top_n: int = 10) -> dict:
    """Single-GW transfer options (each a SINGLE swap), ranked by net xP uplift, PLUS the
    optimiser's recommended multi-move package, PLUS a 'hold' baseline every option must beat.

    Hit cost is recomputed per alternative (the handler charges -4 by list index, which
    unfairly penalises every option after the first): one free transfer makes any single
    swap free, so hit = 0 if free_transfers >= 1 else 4."""
    mid = _manager_id()
    res = await _aretry(lambda: A.get_transfer_suggestions(mid, db=db, free_transfers=free_transfers, top_n=top_n))
    if "error" in res:
        raise ToolError(f"Could not build transfers for manager {mid}: {res['error']}")

    hit = 0 if free_transfers >= 1 else 4
    for s in res.get("suggestions", []):
        s["hit_cost"] = hit
        s["net_uplift"] = round(s.get("xp_uplift", 0.0) - hit, 2)
        s["is_free"] = free_transfers >= 1
    res["suggestions"] = sorted(res.get("suggestions", []), key=lambda s: s["net_uplift"], reverse=True)

    res = _moneyize(res)  # package, cost_change, out/in costs, bank -> £m
    res["hold_option"] = {"net_uplift": 0.0, "note": "Make no transfer — the baseline every option must beat."}
    res["free_transfers_source"] = "caller_supplied" if free_transfers != 1 else "assumed"
    res["horizon"] = 1
    return res


async def plan_bench(db: Session) -> dict:
    """Optimal starting XI vs bench order and captain pick for the upcoming GW."""
    mid = _manager_id()
    ft, _ = _assumed_free_transfers()
    res = await _aretry(lambda: A.get_pick_team(mid, db=db, free_transfers=ft))
    if isinstance(res, dict) and "error" in res:
        raise ToolError(f"Could not plan bench for manager {mid}: {res['error']}")
    return _moneyize(res)  # bank/cost -> £m


def optimise_squad(db: Session, horizon: int = 1) -> dict:
    """MILP optimal 15 under budget/formation/max-3-per-club (wildcard / from-scratch).
    Hard constraints are solved exactly here — the agent should not re-derive them in tokens.
    NOTE: returns the SINGLE optimal squad, not top-N alternatives (no-good-cut re-solve
    is a deferred refinement; the top-N contract is honoured by suggest_transfers)."""
    return _moneyize(A.get_optimal_squad(db=db, horizon=horizon))  # cost/total_cost/budget_remaining -> £m


# --- free-transfer handling (honest about the unknown) ---------------------

def _assumed_free_transfers() -> tuple[int, str]:
    """The backend can't yet read the real banked-FT count (it depends on each GW's
    transfers + chips). Return an explicit assumption, never a silent 1."""
    return 1, "assumed"


# --- registry (step 3 wires this to the Anthropic tool-use loop) -----------

class ToolSpec(BaseModel):
    name: str
    description: str
    input_model: type[BaseModel]
    is_async: bool

    class Config:
        arbitrary_types_allowed = True


CORE_TOOLS: dict[str, Any] = {
    "search_player": (search_player, SearchPlayerIn, False,
        "Resolve a player name/fragment to player_id(s), team, position and price. "
        "Accent- and case-insensitive. Call before any tool that needs a player_id."),
    "get_manager_profile": (get_manager_profile, EmptyIn, True,
        "Your overall rank, total points and season start."),
    "get_my_team": (get_my_team, EmptyIn, True,
        "Your current 15-man squad (XI/bench), bank in £m, and assumed free transfers."),
    "get_player_xp": (get_player_xp, PlayerXPIn, False,
        "Projected next-GW xP, filterable by position/price/team and sortable by "
        "xp, p_haul (upside score), ceiling or differential. p_haul is a ranking "
        "score for upside, NOT a calibrated probability."),
    "explain_player": (explain_player, PlayerIdIn, False,
        "Full xP component breakdown, upside range (ceiling/floor), minutes, fixture "
        "and form-vs-luck signal for one player."),
    "get_fixtures": (get_fixtures, FixturesIn, False,
        "Upcoming fixtures with our estimated difficulty (attack/defence ratings), "
        "optionally filtered by team or gameweek."),
    "get_captaincy_options": (get_captaincy_options, TopNIn, False,
        "Captain picks ranked on upside (p_haul + ceiling), not just mean xP. "
        "Set owned_only=true to restrict to your squad."),
    "suggest_transfers": (suggest_transfers, SuggestTransfersIn, True,
        "Single-GW transfer options ranked by net xP uplift after hits, plus the "
        "optimiser's recommended package and a 'hold' baseline. horizon=1."),
    "plan_bench": (plan_bench, EmptyIn, True,
        "Optimal starting XI, bench order and captain for the upcoming GW."),
    "optimise_squad": (optimise_squad, OptimiseSquadIn, False,
        "MILP optimal 15-man squad under budget/formation/3-per-club (wildcard / "
        "from scratch). Returns the single optimal squad (not top-N). horizon>1 for "
        "multi-GW wildcard planning."),
}


def anthropic_tool_schemas() -> list[dict]:
    """Anthropic Messages-API tool definitions, generated from the Pydantic input
    models. Consumed by the step-3 agent loop."""
    out = []
    for name, (_fn, model, _is_async, desc) in CORE_TOOLS.items():
        out.append({
            "name": name,
            "description": desc,
            "input_schema": model.model_json_schema(),
        })
    return out


# --- dispatch --------------------------------------------------------------

import asyncio


def _run(coro):
    """Run an async tool to completion from sync code. Safe whether or not an event
    loop is already running (step 3's FastAPI endpoint is async — if a loop is live
    we run the coroutine in a worker thread so we never nest run_until_complete)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        return ex.submit(lambda: asyncio.run(coro)).result()


def call_tool(name: str, args: dict, db: Optional[Session] = None) -> Any:
    """Validate args against the tool's input model and invoke it. Converts any
    ToolError into a structured {'error': ...} dict so a loop never crashes on one."""
    if name not in CORE_TOOLS:
        return {"error": f"Unknown tool {name!r}. Available: {list(CORE_TOOLS)}"}
    fn, model, is_async, _desc = CORE_TOOLS[name]
    try:
        parsed = model(**(args or {}))
    except ValidationError as e:
        return {"error": f"Invalid arguments for {name!r}: {e.errors()}"}
    kwargs = parsed.model_dump(exclude_none=True) if not isinstance(parsed, EmptyIn) else {}

    own_db = db is None
    db = db or SessionLocal()
    try:
        result = fn(db=db, **kwargs)
        if is_async:
            result = _run(result)
        return result
    except ToolError as e:
        return {"error": str(e)}
    except Exception as e:  # noqa: BLE001 — a tool must never crash the agent loop
        return {"error": f"{name} failed: {type(e).__name__}: {e}"}
    finally:
        if own_db:
            db.close()
