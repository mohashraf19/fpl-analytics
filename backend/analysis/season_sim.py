"""
Season simulation — backtest our entire FPL decision pipeline from GW1.

For each GW:
1. GW1-2: use a heuristic squad (top xP from prior season totals)
2. GW3+: walk-forward model picks starting XI, captain, and 1 free transfer
3. Track actual points scored vs average manager and most-captained (template)

Usage:
    cd backend
    venv/Scripts/python -m analysis.season_sim
"""

import sys
import os
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sqlalchemy.orm import Session

from app.db import engine
from app.models import Player, Team, Event, Fixture, PlayerFixture
from analysis.scoring_rules import compute_expected_points, DEFENSIVE_CONTRIBUTION_THRESHOLD
from analysis.captaincy import HAUL_FEATURES, HAUL_THRESHOLD, _captain_value

BUDGET = 1000
MAX_PER_TEAM = 3
SQUAD_SIZE = 15
FORMATION_LIMITS = {1: (2, 1), 2: (5, 3), 3: (5, 2), 4: (3, 1)}  # (squad, min_start)

ROLLING_WINDOW = 5


def _pick_initial_squad(players: dict, player_fixtures: dict, budget: int = BUDGET) -> list[int]:
    """Pick a GW1 squad using value-based selection (points per cost)."""
    candidates = []
    for pid, p in players.items():
        if p.status in ("u", "s"):
            continue
        candidates.append((pid, p))

    pos_min = {1: 2, 2: 5, 3: 5, 4: 3}
    pos_max = {1: 2, 2: 5, 3: 5, 4: 3}

    # Find cheapest player per position to reserve minimum budget
    cheapest = {}
    for pid, p in candidates:
        et = p.element_type
        if et not in cheapest or p.now_cost < cheapest[et]:
            cheapest[et] = p.now_cost

    # Reserve budget for minimum squad fill
    reserved = sum(cheapest.get(pos, 45) * count for pos, count in pos_min.items())

    # Sort by total_points (prior season quality proxy)
    candidates.sort(key=lambda x: x[1].total_points or 0, reverse=True)

    squad = []
    squad_cost = 0
    team_counts = {}
    pos_counts = {1: 0, 2: 0, 3: 0, 4: 0}

    for pid, p in candidates:
        if len(squad) >= SQUAD_SIZE:
            break
        et = p.element_type
        if pos_counts[et] >= pos_max[et]:
            continue
        if team_counts.get(p.team, 0) >= MAX_PER_TEAM:
            continue

        # Check if we can afford this AND still fill remaining slots
        remaining_after = SQUAD_SIZE - len(squad) - 1
        slots_needed = {pos: max(0, pos_min[pos] - pos_counts.get(pos, 0) - (1 if pos == et else 0))
                        for pos in pos_min}
        min_cost_remaining = sum(cheapest.get(pos, 45) * n for pos, n in slots_needed.items())

        if squad_cost + p.now_cost + min_cost_remaining > budget:
            continue

        squad.append(pid)
        squad_cost += p.now_cost
        pos_counts[et] += 1
        team_counts[p.team] = team_counts.get(p.team, 0) + 1

    return squad


def _pick_starting_xi(squad_pids: list[int], player_xps: dict[int, float],
                       players: dict) -> tuple[list[int], list[int]]:
    """Pick optimal starting XI from squad, respecting formation constraints."""
    by_pos = {1: [], 2: [], 3: [], 4: []}
    for pid in squad_pids:
        p = players.get(pid)
        if not p:
            continue
        xp = player_xps.get(pid, 0)
        by_pos[p.element_type].append((pid, xp))

    for pos in by_pos:
        by_pos[pos].sort(key=lambda x: x[1], reverse=True)

    # Start with minimums
    starting = []
    bench = []

    for pos, (_, min_start) in FORMATION_LIMITS.items():
        pos_players = by_pos[pos]
        for i, (pid, xp) in enumerate(pos_players):
            if i < min_start:
                starting.append((pid, xp, pos))
            else:
                bench.append((pid, xp, pos))

    # Fill remaining spots (11 - len(starting)) from bench by xP, respecting max per pos
    remaining = 11 - len(starting)
    bench.sort(key=lambda x: x[1], reverse=True)

    pos_in_starting = {}
    for _, _, pos in starting:
        pos_in_starting[pos] = pos_in_starting.get(pos, 0) + 1

    pos_max_start = {1: 1, 2: 5, 3: 5, 4: 3}
    final_bench = []

    for pid, xp, pos in bench:
        if remaining > 0 and pos_in_starting.get(pos, 0) < pos_max_start[pos]:
            starting.append((pid, xp, pos))
            pos_in_starting[pos] = pos_in_starting.get(pos, 0) + 1
            remaining -= 1
        else:
            final_bench.append(pid)

    return [s[0] for s in starting], final_bench


def _pick_captain(starting_pids: list[int], player_xps: dict, p_hauls: dict,
                   players: dict, goal_threats: dict = None) -> int:
    """Pick captain from starting XI using captain value formula."""
    best_pid = starting_pids[0]
    best_cv = -999
    goal_threats = goal_threats or {}

    for pid in starting_pids:
        p = players.get(pid)
        if not p:
            continue
        xp = player_xps.get(pid, 0)
        p_haul = p_hauls.get(pid, 0)
        ownership = float(p.selected_by_percent or 0)
        gt = goal_threats.get(pid, 0.0)
        cv = _captain_value(xp, p_haul, ownership,
                           element_type=p.element_type, goal_threat=gt)
        if cv > best_cv:
            best_cv = cv
            best_pid = pid

    return best_pid


def _build_xp_for_gw(train_rows: list[dict]) -> dict:
    """Train component models on train_rows, return a function that scores feature rows."""
    from analysis.component_models import (
        MINUTES_FEATURES, GOALS_FEATURES, ASSISTS_FEATURES,
        CS_FEATURES, GC_FEATURES, SAVES_FEATURES, BONUS_FEATURES,
        _extract_X, _blend_xp,
    )

    models = {}

    def _train(name, features, target, model_cls=GradientBoostingRegressor, **kwargs):
        X = _extract_X(train_rows, features)
        y = np.array([r[target] for r in train_rows])
        defaults = dict(n_estimators=80, max_depth=3, learning_rate=0.1, random_state=42)
        defaults.update(kwargs)
        m = model_cls(**defaults)
        m.fit(X, y)
        models[name] = (m, features)

    # Two-stage minutes: classify start/sub/out, then regress per class
    from analysis.component_models import _train_two_stage_minutes, _extract_X as _ex_mins
    X_mins = _ex_mins(train_rows, MINUTES_FEATURES)
    y_class = np.array([r["minutes_class"] for r in train_rows])
    y_mins_target = np.array([r["actual_minutes"] for r in train_rows])
    mins_models = _train_two_stage_minutes(X_mins, y_class, y_mins_target)
    for k, v in mins_models.items():
        models[k] = (v, MINUTES_FEATURES)
    _train("goals", GOALS_FEATURES, "actual_goals")
    _train("assists", ASSISTS_FEATURES, "actual_assists")

    # Q75 models for goals, assists, bonus
    from analysis.component_models import _extract_X as _ex
    for comp_name, comp_feats, comp_target in [
        ("goals_q75", GOALS_FEATURES, "actual_goals"),
        ("assists_q75", ASSISTS_FEATURES, "actual_assists"),
    ]:
        X_q = _ex(train_rows, comp_feats)
        y_q = np.array([r[comp_target] for r in train_rows])
        m_q = GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.1,
                                         loss="quantile", alpha=0.75, random_state=42)
        m_q.fit(X_q, y_q)
        models[comp_name] = (m_q, comp_feats)

    # CS: calibrated classifier
    X_cs = _ex(train_rows, CS_FEATURES)
    y_cs = np.array([r["actual_cs"] for r in train_rows])
    base_cs = GradientBoostingClassifier(n_estimators=120, max_depth=3, learning_rate=0.08, random_state=42)
    cal_cs = CalibratedClassifierCV(base_cs, cv=3, method="sigmoid")
    cal_cs.fit(X_cs, y_cs)
    models["cs"] = (cal_cs, CS_FEATURES)
    _train("bonus", BONUS_FEATURES, "actual_bonus")

    # Q75 for bonus
    X_bq = _ex(train_rows, BONUS_FEATURES)
    y_bq = np.array([r["actual_bonus"] for r in train_rows])
    m_bq = GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.1,
                                      loss="quantile", alpha=0.75, random_state=42)
    m_bq.fit(X_bq, y_bq)
    models["bonus_q75"] = (m_bq, BONUS_FEATURES)

    # Haul classifier for quantile blending + uplift
    from analysis.component_models import HAUL_FEATURES as HF
    y_haul = np.array([1 if r["actual_points"] >= 5 else 0 for r in train_rows])
    haul_clf = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)
    haul_clf.fit(_ex(train_rows, HF), y_haul)
    models["haul_clf"] = (haul_clf, HF)

    from sklearn.linear_model import Ridge
    gk_train = [r for r in train_rows if r["element_type"] == 1]
    if gk_train:
        X = _extract_X(gk_train, SAVES_FEATURES)
        y = np.array([r["actual_saves"] for r in gk_train])
        m = Ridge(alpha=1.0)
        m.fit(X, y)
        models["saves"] = (m, SAVES_FEATURES)

    X_gc = _extract_X(train_rows, GC_FEATURES)
    y_gc = np.array([r["actual_gc"] for r in train_rows])
    m_gc = Ridge(alpha=1.0)
    m_gc.fit(X_gc, y_gc)
    models["gc"] = (m_gc, GC_FEATURES)

    return models


def _score_rows(test_rows: list[dict], models: dict, players: dict) -> dict[int, float]:
    """Score test rows using trained models, return {player_id: served xp}.
    v10: served value is position-aware (MID/FWD unblended dist mean, GK/DEF blend),
    mirroring live serving (component_models._served_xp) so the sim measures the
    policy we actually run."""
    from analysis.component_models import _extract_X, _served_xp
    from analysis.scoring_rules import compute_points_distribution

    n = len(test_rows)
    if n == 0:
        return {}

    def _pred(name, default=0):
        if name not in models:
            return np.full(n, default)
        m, feats = models[name]
        return m.predict(_extract_X(test_rows, feats))

    from analysis.component_models import _predict_two_stage_minutes, MINUTES_FEATURES

    if "minutes_clf" in models:
        mins_clf_model = models["minutes_clf"][0]
        mins_models_dict = {"minutes_clf": mins_clf_model}
        if "minutes_start" in models:
            mins_models_dict["minutes_start"] = models["minutes_start"][0]
        if "minutes_sub" in models:
            mins_models_dict["minutes_sub"] = models["minutes_sub"][0]
        mins, p60 = _predict_two_stage_minutes(mins_models_dict, _extract_X(test_rows, MINUTES_FEATURES))
    else:
        mins = np.clip(_pred("minutes"), 0, 90)
        p60 = None
    goals_mean = np.clip(_pred("goals"), 0, None)
    assists_mean = np.clip(_pred("assists"), 0, None)
    bonus_mean = np.clip(_pred("bonus"), 0, 3)

    # Q75 predictions
    goals_q75 = np.clip(_pred("goals_q75"), 0, None)
    assists_q75 = np.clip(_pred("assists_q75"), 0, None)
    bonus_q75 = np.clip(_pred("bonus_q75"), 0, 3)

    # P(haul) for quantile blending
    p_haul = np.zeros(n)
    if "haul_clf" in models:
        m_h, feats_h = models["haul_clf"]
        haul_proba = m_h.predict_proba(_extract_X(test_rows, feats_h))
        h_idx = list(m_h.classes_).index(1) if 1 in m_h.classes_ else -1
        p_haul = haul_proba[:, h_idx] if h_idx >= 0 else np.zeros(n)

    blend_w = np.clip(p_haul * 2.0, 0, 0.6)
    goals = goals_mean + blend_w * (goals_q75 - goals_mean)
    assists = assists_mean + blend_w * (assists_q75 - assists_mean)
    bonus = np.clip(bonus_mean + blend_w * (bonus_q75 - bonus_mean), 0, 3)

    # CS: calibrated classifier — use predict_proba
    if "cs" in models:
        m_cs, feats_cs = models["cs"]
        cs_proba = m_cs.predict_proba(_extract_X(test_rows, feats_cs))
        cs_idx = list(m_cs.classes_).index(1) if 1 in m_cs.classes_ else -1
        cs_sigmoid = cs_proba[:, cs_idx] if cs_idx >= 0 else np.zeros(n)
        cs_baseline = np.array([r["cs_rate"] for r in test_rows])
        cs = 0.8 * cs_sigmoid + 0.2 * cs_baseline
    else:
        cs = np.zeros(n)
    gc = np.clip(_pred("gc"), 0, None)

    saves = np.zeros(n)
    if "saves" in models:
        m, feats = models["saves"]
        for i, r in enumerate(test_rows):
            if r["element_type"] == 1:
                saves[i] = max(0, m.predict(_extract_X([r], feats))[0])

    player_xps = {}
    for i, r in enumerate(test_rows):
        xp = compute_expected_points(
            element_type=r["element_type"],
            expected_minutes=float(mins[i]),
            expected_goals=float(goals[i]),
            expected_assists=float(assists[i]),
            expected_cs_prob=float(cs[i]),
            expected_goals_conceded=float(gc[i]),
            expected_saves=float(saves[i]),
            expected_bonus=float(bonus[i]),
            expected_yellow=r["yc_per_app"],
            expected_red=r["rc_per_app"],
            expected_own_goals=r["og_per_app"],
            expected_pen_save=r["pen_save_per_app"],
            expected_pen_miss=r["pen_miss_per_app"],
            expected_defcon_prob=r["defcon_rate"],
        )
        pid = r["player_id"]
        # HAUL_UPLIFT_SCALE removed: it inflated the mean for high-P(haul) players,
        # the exact mean-inflation CLAUDE.md forbids (it "cannot measure hauler
        # identification" and hurt calibration). Upside now lives in the distribution
        # (ceiling / native p_haul), not bolted onto the ranking mean.
        dist = compute_points_distribution(
            element_type=r["element_type"],
            expected_minutes=float(mins[i]),
            expected_goals=float(goals[i]),
            expected_assists=float(assists[i]),
            expected_cs_prob=float(cs[i]),
            expected_bonus=float(bonus[i]),
            expected_defcon_prob=r["defcon_rate"],
            expected_goals_conceded=float(gc[i]),
            expected_saves=float(saves[i]),
        )
        served = _served_xp(r["element_type"], xp["total_xp"], r["pts_per_app"], dist["mean"])
        player_xps[pid] = player_xps.get(pid, 0) + served

    return player_xps


def _train_haul_classifier(train_rows: list[dict]):
    """Train haul probability classifier on historical data."""
    if len(train_rows) < 50:
        return None

    X = np.array([[r[f] for f in HAUL_FEATURES] for r in train_rows])
    y = np.array([1 if r["actual_points"] >= HAUL_THRESHOLD else 0 for r in train_rows])

    clf = GradientBoostingClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42,
    )
    clf.fit(X, y)
    return clf


def _get_haul_probs(clf, test_rows: list[dict]) -> dict[int, float]:
    """Get P(haul) per player from classifier."""
    if clf is None or not test_rows:
        return {}

    X = np.array([[r[f] for f in HAUL_FEATURES] for r in test_rows])
    probs = clf.predict_proba(X)
    haul_idx = list(clf.classes_).index(1) if 1 in clf.classes_ else -1

    result = {}
    for j, r in enumerate(test_rows):
        p_haul = float(probs[j][haul_idx]) if haul_idx >= 0 else 0.0
        pid = r["player_id"]
        result[pid] = max(result.get(pid, 0), p_haul)

    return result


def _pick_squad_by_xp(player_xps: dict, players: dict, budget: int) -> list[int]:
    """Build optimal squad from scratch using xP projections (for Wildcard)."""
    pos_min = {1: 2, 2: 5, 3: 5, 4: 3}
    candidates = []
    for pid, xp in player_xps.items():
        p = players.get(pid)
        if not p or p.status in ("u", "s"):
            continue
        candidates.append((pid, p, xp))

    cheapest = {}
    for pid, p, xp in candidates:
        et = p.element_type
        if et not in cheapest or p.now_cost < cheapest[et]:
            cheapest[et] = p.now_cost

    reserved = sum(cheapest.get(pos, 45) * count for pos, count in pos_min.items())

    candidates.sort(key=lambda x: x[2], reverse=True)

    squad = []
    pos_count = {1: 0, 2: 0, 3: 0, 4: 0}
    team_count = {}
    spent = 0

    for pid, p, xp in candidates:
        if len(squad) >= SQUAD_SIZE:
            break
        et = p.element_type
        if pos_count[et] >= pos_min[et]:
            continue
        if team_count.get(p.team, 0) >= MAX_PER_TEAM:
            continue
        remaining_slots = SQUAD_SIZE - len(squad) - 1
        slots_needed = sum(max(0, pos_min[pos] - pos_count[pos]) for pos in pos_min if pos != et)
        future_reserve = sum(cheapest.get(pos, 45) * max(0, pos_min[pos] - pos_count[pos])
                             for pos in pos_min if pos != et)
        if spent + p.now_cost + future_reserve > budget:
            continue
        squad.append(pid)
        pos_count[et] += 1
        team_count[p.team] = team_count.get(p.team, 0) + 1
        spent += p.now_cost

    return squad


def _make_transfer(squad: list[int], player_xps: dict, players: dict,
                    budget_remaining: int, n_transfers: int = 1) -> tuple[list[int], int, str]:
    """Find best transfer(s). Returns (new_squad, cost_change, description)."""
    squad_set = set(squad)
    team_counts = {}
    for pid in squad:
        p = players.get(pid)
        if p:
            team_counts[p.team] = team_counts.get(p.team, 0) + 1

    MIN_TRANSFER_UPLIFT = 3.0
    best_uplift = MIN_TRANSFER_UPLIFT
    best_out = None
    best_in = None

    for out_pid in squad:
        out_p = players.get(out_pid)
        if not out_p:
            continue
        out_xp = player_xps.get(out_pid, 0)
        sell_price = out_p.now_cost
        avail_budget = sell_price + budget_remaining

        for in_pid, in_p in players.items():
            if in_pid in squad_set:
                continue
            if in_p.element_type != out_p.element_type:
                continue
            if in_p.status in ("u", "s"):
                continue
            if in_p.now_cost > avail_budget:
                continue
            if in_p.team != out_p.team and team_counts.get(in_p.team, 0) >= MAX_PER_TEAM:
                continue

            in_xp = player_xps.get(in_pid, 0)
            uplift = in_xp - out_xp

            if uplift > best_uplift:
                best_uplift = uplift
                best_out = out_pid
                best_in = in_pid

    if best_out is None or best_in is None:
        return squad, 0, "No transfer"

    new_squad = [pid if pid != best_out else best_in for pid in squad]
    cost_change = players[best_in].now_cost - players[best_out].now_cost
    desc = f"{players[best_out].web_name} -> {players[best_in].web_name} ({best_uplift:+.1f} xP)"

    # Recursively try more transfers if we have FTs remaining
    if n_transfers >= 2:
        sq2, cost2, desc2 = _make_transfer(new_squad, player_xps, players,
                                            budget_remaining - cost_change,
                                            n_transfers=n_transfers - 1)
        if desc2 != "No transfer":
            return sq2, cost_change + cost2, f"{desc}; {desc2}"

    return new_squad, cost_change, desc


def run_season_simulation(db: Session) -> dict:
    """Full season simulation with walk-forward model decisions."""
    from analysis.component_models import build_feature_rows

    players = {p.id: p for p in db.query(Player).all()}
    teams = {t.id: t.short_name for t in db.query(Team).all()}
    events = {e.id: e for e in db.query(Event).filter(Event.finished == True).order_by(Event.id).all()}
    all_pf = db.query(PlayerFixture).all()

    # Index actual points per player per GW
    actual_pts = {}
    for pf in all_pf:
        actual_pts[(pf.player_id, pf.event)] = pf.total_points

    # Build feature rows for walk-forward
    print("Building feature rows...")
    feature_rows = build_feature_rows(db)
    print(f"  {len(feature_rows)} feature rows")

    # Initialize squad from GW1 using total_points (prior season proxy)
    squad = _pick_initial_squad(players, {})
    budget_remaining = BUDGET - sum(players[pid].now_cost for pid in squad if pid in players)

    print(f"\nInitial squad ({len(squad)} players, budget remaining: {budget_remaining/10:.1f}m):")
    for pid in squad:
        p = players.get(pid)
        if p:
            print(f"  {p.web_name:<18} {teams.get(p.team,'?'):<4} "
                  f"{'GK DEF MID FWD'.split()[p.element_type-1]:<4} £{p.now_cost/10:.1f}m")

    gw_results = []
    total_model_pts = 0
    total_avg_pts = 0
    total_template_pts = 0
    transfers_made = 0
    free_transfers = 1  # start with 1 FT

    # Chip tracking
    chips_available = {"triple_captain": True, "bench_boost": True, "wildcard": True}
    chips_used = {}

    finished_gws = sorted(events.keys())

    for gw in finished_gws:
        event = events[gw]
        avg_score = event.average_entry_score or 0
        most_captained_id = event.most_captained

        # --- Model decisions ---
        train = [r for r in feature_rows if r["event"] < gw]
        test = [r for r in feature_rows if r["event"] == gw]

        if len(train) >= 50 and test:
            # Train models and score
            models = _build_xp_for_gw(train)
            player_xps = _score_rows(test, models, players)

            # Haul classifier
            haul_clf = _train_haul_classifier(train)
            p_hauls = _get_haul_probs(haul_clf, test)

            # Goal threats per player (for captaincy attacking bias)
            goal_threats = {}
            for r in test:
                pid = r["player_id"]
                gt = r.get("xg_per90", 0) + r.get("goals_per90", 0)
                goal_threats[pid] = max(goal_threats.get(pid, 0), gt)

            # Make transfer(s) using banked FTs (from GW2 onwards)
            if gw >= 2:
                squad, cost_change, transfer_desc = _make_transfer(
                    squad, player_xps, players, budget_remaining,
                    n_transfers=free_transfers,
                )
                budget_remaining -= cost_change
                if transfer_desc != "No transfer":
                    n_used = transfer_desc.count("->")
                    transfers_made += n_used
                    free_transfers = max(1, free_transfers - n_used + 1)  # gain 1 FT
                    free_transfers = min(free_transfers, 5)  # cap at 5
                else:
                    free_transfers = min(free_transfers + 1, 5)  # bank the unused FT
            else:
                transfer_desc = "—"

            # Pick starting XI
            starting, bench = _pick_starting_xi(squad, player_xps, players)

            # Pick captain
            captain_id = _pick_captain(starting, player_xps, p_hauls, players, goal_threats)
        else:
            # GW1-2: no model, use total_points as proxy for xP
            player_xps = {pid: (players[pid].total_points or 0) / max(gw, 1)
                          for pid in squad if pid in players}
            starting, bench = _pick_starting_xi(squad, player_xps, players)
            captain_id = max(starting, key=lambda pid: player_xps.get(pid, 0))
            transfer_desc = "—"
            p_hauls = {}

        # --- Chip decisions ---
        chip_used = None
        captain_xp = player_xps.get(captain_id, 0) if captain_id else 0
        bench_xp = sum(player_xps.get(pid, 0) for pid in bench) if 'bench' in dir() else 0

        # Triple Captain: use when captain xP > 8 and it's the best opportunity so far
        if chips_available["triple_captain"] and captain_xp > 8.0 and gw >= 3:
            chip_used = "triple_captain"
            chips_available["triple_captain"] = False
            chips_used[gw] = "TC"

        # Bench Boost: use when bench xP > 12 (strong bench week)
        if chip_used is None and chips_available["bench_boost"] and bench_xp > 12.0 and gw >= 3:
            chip_used = "bench_boost"
            chips_available["bench_boost"] = False
            chips_used[gw] = "BB"

        # Wildcard: rebuild entire squad when underperforming (trailing avg by 20+ pts)
        if chip_used is None and chips_available["wildcard"] and gw >= 5:
            trailing = total_model_pts - total_avg_pts
            if trailing < -20:
                # Rebuild optimal squad from scratch using current xP
                new_squad = _pick_squad_by_xp(player_xps, players, BUDGET)
                if len(new_squad) == SQUAD_SIZE:
                    squad = new_squad
                    budget_remaining = BUDGET - sum(players[pid].now_cost for pid in squad)
                    starting, bench = _pick_starting_xi(squad, player_xps, players)
                    captain_id = _pick_captain(starting, player_xps, p_hauls, players, goal_threats)
                    chip_used = "wildcard"
                    chips_available["wildcard"] = False
                    chips_used[gw] = "WC"
                    free_transfers = 1

        # --- Score the GW with auto-sub ---
        gw_points = 0
        captain_pts = 0
        auto_subbed = []

        # Check for 0-minute starters and auto-sub from bench
        final_xi = list(starting)
        bench_ordered = list(bench)
        pos_in_xi = {}
        for pid in final_xi:
            p = players.get(pid)
            if p:
                pos_in_xi[p.element_type] = pos_in_xi.get(p.element_type, 0) + 1

        for i, pid in enumerate(list(final_xi)):
            actual = actual_pts.get((pid, gw))
            # Auto-sub if player didn't play (0 minutes = no entry or 0 pts with 0 mins)
            pf_key = (pid, gw)
            did_play = pf_key in actual_pts
            if not did_play or actual_pts[pf_key] == 0:
                # Check if any bench player can come on
                p_out = players.get(pid)
                for bench_pid in list(bench_ordered):
                    p_in = players.get(bench_pid)
                    if not p_in or not p_out:
                        continue
                    if (bench_pid, gw) not in actual_pts:
                        continue
                    # Formation check: removing p_out and adding p_in must keep valid formation
                    test_pos = dict(pos_in_xi)
                    test_pos[p_out.element_type] -= 1
                    test_pos[p_in.element_type] = test_pos.get(p_in.element_type, 0) + 1
                    # Must have at least 1 GK, 3 DEF, 1 FWD
                    if test_pos.get(1, 0) < 1 or test_pos.get(2, 0) < 3 or test_pos.get(4, 0) < 1:
                        continue
                    final_xi[i] = bench_pid
                    bench_ordered.remove(bench_pid)
                    pos_in_xi = test_pos
                    auto_subbed.append(f"{p_out.web_name}->{p_in.web_name}")
                    break

        captain_multiplier = 3 if chip_used == "triple_captain" else 2

        for pid in final_xi:
            pts = actual_pts.get((pid, gw), 0)
            if pid == captain_id:
                gw_points += pts * captain_multiplier
                captain_pts = pts * captain_multiplier
            else:
                gw_points += pts

        # Bench Boost: bench players also score
        if chip_used == "bench_boost":
            for pid in bench_ordered:
                gw_points += actual_pts.get((pid, gw), 0)

        # Template captain: most-captained player's actual points × 2
        template_captain_pts = actual_pts.get((most_captained_id, gw), 0) * 2 if most_captained_id else 0

        total_model_pts += gw_points
        total_avg_pts += avg_score

        captain_p = players.get(captain_id)
        captain_name = captain_p.web_name if captain_p else "?"

        gw_results.append({
            "gw": gw,
            "points": gw_points,
            "avg_score": avg_score,
            "captain": captain_name,
            "captain_pts": captain_pts,
            "captain_actual": actual_pts.get((captain_id, gw), 0),
            "template_captain": players.get(most_captained_id, type('', (), {'web_name': '?'})).web_name,
            "template_captain_pts": template_captain_pts,
            "transfer": transfer_desc,
            "chip": chips_used.get(gw, ""),
            "squad_size": len(squad),
            "starting_count": len(starting),
        })

    return {
        "gw_results": gw_results,
        "total_model_pts": total_model_pts,
        "total_avg_pts": total_avg_pts,
        "total_gws": len(gw_results),
        "transfers_made": transfers_made,
    }


if __name__ == "__main__":
    db = Session(bind=engine)
    result = run_season_simulation(db)

    gw_results = result["gw_results"]
    total = result["total_model_pts"]
    avg_total = result["total_avg_pts"]
    n_gws = result["total_gws"]

    print(f"\n{'='*90}")
    print(f"SEASON SIMULATION — walk-forward, GW1-GW{gw_results[-1]['gw'] if gw_results else '?'}")
    print(f"{'='*90}")

    print(f"\n{'GW':>3}  {'Model':>6} {'Avg':>5} {'Diff':>6}  {'Captain':<14} {'C.Pts':>5} "
          f"{'Template Capt':<14} {'T.Pts':>5}  {'Chip':<4} {'Transfer'}")
    print("-" * 95)

    running_model = 0
    running_avg = 0
    for g in gw_results:
        running_model += g["points"]
        running_avg += g["avg_score"]
        diff = g["points"] - g["avg_score"]
        chip_str = g.get("chip", "")
        print(f"GW{g['gw']:>2}  {g['points']:>6} {g['avg_score']:>5} {diff:>+6}  "
              f"{g['captain']:<14} {g['captain_pts']:>5} "
              f"{g['template_captain']:<14} {g['template_captain_pts']:>5}  "
              f"{chip_str:<4} {g['transfer']}")

    print(f"\n{'='*90}")
    print(f"TOTALS after {n_gws} GWs")
    print(f"{'='*90}")
    print(f"  Model points:    {total}")
    print(f"  Average manager: {avg_total}")
    print(f"  Difference:      {total - avg_total:+d} ({(total/max(avg_total,1)-1)*100:+.1f}%)")
    print(f"  Transfers made:  {result['transfers_made']}")
    chips_summary = [g for g in gw_results if g.get("chip")]
    if chips_summary:
        chip_strs = [f"{g['chip']} (GW{g['gw']})" for g in chips_summary]
        print(f"  Chips used:      {', '.join(chip_strs)}")
    else:
        print(f"  Chips used:      None")
    print(f"  Model pts/GW:    {total/n_gws:.1f}")
    print(f"  Average pts/GW:  {avg_total/n_gws:.1f}")
    print()

    db.close()
