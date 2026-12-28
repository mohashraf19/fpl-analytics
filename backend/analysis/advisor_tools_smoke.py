"""Smoke test for app/services/advisor_tools.py (step 1 of the advisor bot).

Run from the backend dir with the venv python:
    cd backend && ./venv/Scripts/python.exe <this file>

Checks, per the step-1 "done" bar:
  - all 10 tools run against the real DB + real manager id
  - every output is JSON-serialisable and small
  - any returned squad/transfer passes INDEPENDENT budget / formation / 3-per-club checks
  - bad-name and missing-id cases return clean {'error': ...}, not a crash
"""
import json
import os
import sys

os.environ.setdefault("FPL_MANAGER_ID", "1897938")  # no hardcoded default in the module now

from app.services import advisor_tools as T

MONEY_LEAK_KEYS = {"now_cost", "cost", "bank", "total_cost", "total_value",
                   "budget_remaining", "last_deadline_bank", "sell_price"}


def assert_no_money_leak(name, obj):
    """No raw-tenths money key should survive (all converted to *_m)."""
    found = []

    def walk(o, path=""):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in MONEY_LEAK_KEYS and isinstance(v, (int, float)):
                    found.append(f"{path}.{k}={v}")
                walk(v, f"{path}.{k}")
        elif isinstance(o, list):
            for i, x in enumerate(o):
                walk(x, f"{path}[{i}]")

    walk(obj)
    record(name + ":money", not found, "no raw tenths" if not found else f"LEAK: {found[:3]}")

FORMATION = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
BUDGET_M = 100.0

results = []  # (name, ok, note)


def record(name, ok, note=""):
    results.append((name, ok, note))
    flag = "PASS" if ok else "FAIL"
    print(f"[{flag}] {name}: {note}")


def sized(obj):
    s = json.dumps(obj, default=str)
    return len(s)


def check_json_small(name, obj, kb_limit=40):
    try:
        n = sized(obj)
    except (TypeError, ValueError) as e:
        record(name + ":json", False, f"not JSON-serialisable: {e}")
        return False
    ok = n <= kb_limit * 1024
    record(name + ":json", ok, f"{n} bytes ({'<=' if ok else '>'} {kb_limit}KB)")
    return ok


def validate_squad(name, squad_rows, teams_by_club, check_budget=True):
    """Independent constraint re-check on a list of squad player rows.
    check_budget=False for an EXISTING team, whose current market value legitimately
    exceeds £100m after in-season price rises (the cap applies only at build time)."""
    if not squad_rows:
        record(name + ":squad", False, "no squad rows to validate")
        return
    # discover the id and cost keys defensively
    sample = squad_rows[0]
    id_key = next((k for k in ("player_id", "id", "element") if k in sample), None)
    if id_key is None:
        record(name + ":squad", False, f"no id key in {list(sample)}")
        return
    from app.models import Player
    from app.db import SessionLocal
    db = SessionLocal()
    try:
        pos_count = {"GK": 0, "DEF": 0, "MID": 0, "FWD": 0}
        club_count = {}
        total_tenths = 0
        for r in squad_rows:
            p = db.query(Player).filter(Player.id == r[id_key]).first()
            if not p:
                record(name + ":squad", False, f"unknown player id {r[id_key]}")
                return
            pos_count[{1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}[p.element_type]] += 1
            club_count[p.team] = club_count.get(p.team, 0) + 1
            total_tenths += p.now_cost
    finally:
        db.close()
    problems = []
    if len(squad_rows) == 15 and pos_count != FORMATION:
        problems.append(f"formation {pos_count} != {FORMATION}")
    over = [c for c, n in club_count.items() if n > 3]
    if over:
        problems.append(f"clubs over 3: {over}")
    if check_budget and len(squad_rows) == 15 and total_tenths / 10.0 > BUDGET_M + 0.01:
        problems.append(f"cost £{total_tenths/10.0}m > {BUDGET_M}")
    record(name + ":squad", not problems,
           "; ".join(problems) if problems else f"{len(squad_rows)} players, £{total_tenths/10.0}m, ok")


def main():
    # isolate persistence to a temp file so running this test never touches the
    # real saved manager id
    import tempfile
    T._CONFIG_PATH = os.path.join(tempfile.gettempdir(), "advisor_smoke_config.json")
    try:
        os.remove(T._CONFIG_PATH)
    except FileNotFoundError:
        pass

    # manager-id persistence: manual entry saved until changed, wins over env
    T.set_manager_id(1897938)
    saved_ok = T.get_saved_manager_id() == 1897938 and T._manager_id() == 1897938
    T.set_manager_id(1897938)  # keep for the API-hitting tools below
    record("manager_id:persist", saved_ok, f"set+saved+resolves = {T.get_saved_manager_id()}")

    print(f"\nmanager id = {T._manager_id()}\n")

    # 1. search_player — accent/case fold
    r = T.call_tool("search_player", {"name": "gross"})
    record("search_player", any("Gro" in m["web_name"] for m in r.get("matches", [])),
           f"{r.get('total_matches')} matches for 'gross' -> {[m['web_name'] for m in r.get('matches', [])][:3]}")
    check_json_small("search_player", r)
    gross_id = next((m["player_id"] for m in r.get("matches", []) if "Gro" in m["web_name"]), None)

    # 2. get_manager_profile
    r = T.call_tool("get_manager_profile", {})
    record("get_manager_profile", "overall_rank" in r and "error" not in r,
           f"rank={r.get('overall_rank')} pts={r.get('overall_points')}")
    check_json_small("get_manager_profile", r)

    # 3. get_my_team
    r = T.call_tool("get_my_team", {})
    sq = r.get("squad", [])
    record("get_my_team", len(sq) == 15 and "error" not in r,
           f"{len(sq)} players, bank £{r.get('bank_m')}m, FT={r.get('free_transfers')}({r.get('free_transfers_source')})")
    check_json_small("get_my_team", r)
    validate_squad("get_my_team", sq, None, check_budget=False)
    assert_no_money_leak("get_my_team", r)
    myteam_ids = {s["player_id"] for s in sq}

    # 4. get_player_xp — filtered + sorted
    r = T.call_tool("get_player_xp", {"position": "MID", "max_cost_m": 8.0, "sort_by": "p_haul", "limit": 5})
    pls = r.get("players", [])
    ok = pls and all(p["position"] == "MID" and p["cost_m"] <= 8.0 for p in pls)
    record("get_player_xp", bool(ok), f"{r.get('count')} MIDs <=£8m, top={pls[0]['web_name'] if pls else None}")
    check_json_small("get_player_xp", r)

    # 5. explain_player
    pid = gross_id or (pls[0]["player_id"] if pls else 411)
    r = T.call_tool("explain_player", {"player_id": pid})
    record("explain_player", "breakdown" in r and "error" not in r,
           f"{r.get('web_name')} xp={r.get('xp')} signal={r.get('signal')}")
    check_json_small("explain_player", r)

    # 6. get_fixtures
    r = T.call_tool("get_fixtures", {"team": "ARS"})
    nf = len(r.get("fixtures", []))
    record("get_fixtures", "fixtures" in r and nf > 0, f"{nf} fixtures for ARS")
    check_json_small("get_fixtures", r)

    # 7. get_captaincy_options — must be ranked by p_haul (as agreed), not captain_value
    r = T.call_tool("get_captaincy_options", {"top_n": 5})
    caps = r.get("captains", [])
    phauls = [c.get("p_haul", 0) for c in caps]
    ranked_ok = phauls == sorted(phauls, reverse=True)
    record("get_captaincy_options", len(caps) == 5 and ranked_ok and r.get("ranked_by") == "p_haul",
           f"top={caps[0]['web_name'] if caps else None} p_haul order={phauls}")
    check_json_small("get_captaincy_options", r)

    # 7b. captaincy owned_only
    r2 = T.call_tool("get_captaincy_options", {"top_n": 3, "owned_only": True})
    record("get_captaincy_options:owned", "captains" in r2 and "error" not in r2,
           f"{len(r2.get('captains', []))} owned captains")

    # 8. suggest_transfers
    r = T.call_tool("suggest_transfers", {"free_transfers": 1, "top_n": 5})
    sugg = r.get("suggestions", [])
    record("suggest_transfers", "package" in r and "error" not in r,
           f"{len(sugg)} ranked, top net={sugg[0]['net_uplift'] if sugg else None}, hold baseline={r.get('hold_option',{}).get('net_uplift')}")
    check_json_small("suggest_transfers", r)
    assert_no_money_leak("suggest_transfers", r)
    # ranked by net_uplift; with 1 FT a single swap is free so net == xp_uplift
    if len(sugg) >= 2:
        order_ok = all(sugg[i]["net_uplift"] >= sugg[i + 1]["net_uplift"] for i in range(len(sugg) - 1))
        free_ok = all(s["hit_cost"] == 0 and abs(s["net_uplift"] - s["xp_uplift"]) < 1e-6 for s in sugg)
        record("suggest_transfers:ranked", order_ok and free_ok,
               f"net {sugg[0]['net_uplift']} -> {sugg[-1]['net_uplift']}, all-free={free_ok}")

    # 9. plan_bench — squad must match get_my_team (both authoritative via _get_current_squad)
    r = T.call_tool("plan_bench", {})
    record("plan_bench", isinstance(r, dict) and "error" not in r, f"keys={list(r)[:6]}")
    check_json_small("plan_bench", r)
    assert_no_money_leak("plan_bench", r)
    bench_ids = {s.get("player_id") for s in r.get("squad", []) if isinstance(s, dict)}
    if bench_ids and myteam_ids:
        record("plan_bench:same_squad", bench_ids == myteam_ids,
               "matches get_my_team" if bench_ids == myteam_ids
               else f"DIFF: only in team={myteam_ids - bench_ids}, only in bench={bench_ids - myteam_ids}")

    # 10. optimise_squad
    r = T.call_tool("optimise_squad", {"horizon": 1})
    osq = r.get("squad", [])
    record("optimise_squad", bool(osq), f"status={r.get('status')} squad={len(osq)}")
    check_json_small("optimise_squad", r, kb_limit=40)
    validate_squad("optimise_squad", osq, None)
    assert_no_money_leak("optimise_squad", r)

    print("\n--- error paths ---")
    # bad name -> empty, not crash
    r = T.call_tool("search_player", {"name": "zzzznotaplayer"})
    record("err:bad_name", r.get("total_matches") == 0 and "error" not in r, "empty matches, no crash")
    # missing id -> clean error
    r = T.call_tool("explain_player", {"player_id": 9999999})
    record("err:bad_id", "error" in r, r.get("error", "")[:60])
    # out-of-range arg -> structured ValidationError, not a crash
    r = T.call_tool("get_player_xp", {"limit": 100})  # model caps at 50
    record("err:validation", "error" in r and "Invalid arguments" in r.get("error", ""), r.get("error", "")[:50])
    # no saved id + bad env -> clean error (saved config would otherwise win)
    try:
        os.remove(T._CONFIG_PATH)
    except FileNotFoundError:
        pass
    os.environ["FPL_MANAGER_ID"] = "notanint"
    r = T.call_tool("get_manager_profile", {})
    record("err:bad_mgr_env", "error" in r, r.get("error", "")[:50])
    # no saved id + no env -> clean "enter it" error
    os.environ.pop("FPL_MANAGER_ID", None)
    r = T.call_tool("get_manager_profile", {})
    record("err:no_id", "error" in r and "No FPL manager id" in r.get("error", ""), r.get("error", "")[:50])
    T.set_manager_id(1897938)  # restore saved target
    # unknown tool
    r = T.call_tool("nope", {})
    record("err:unknown_tool", "error" in r, "handled")

    # schema generation (step 3 dependency)
    try:
        schemas = T.anthropic_tool_schemas()
        record("anthropic_schemas", len(schemas) == 10, f"{len(schemas)} tool schemas generated")
    except Exception as e:
        record("anthropic_schemas", False, str(e))

    print("\n====================")
    fails = [n for n, ok, _ in results if not ok]
    print(f"{len(results)} checks, {len(fails)} failed")
    if fails:
        print("FAILED:", fails)
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
