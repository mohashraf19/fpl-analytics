"""Smoke test + eyeball dump for app/services/advisor_context.py (step 2).

Run from backend:  PYTHONPATH=. ./venv/Scripts/python.exe analysis/advisor_context_smoke.py
Needs a saved manager id (set_manager_id) or FPL_MANAGER_ID env.
"""
import json
import sys

from app.services import advisor_context as C
from app.services import advisor_tools as T

fails = []


def check(name, ok, note=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {note}")
    if not ok:
        fails.append(name)


def main():
    if T.get_saved_manager_id() is None:
        T.set_manager_id(1895686)

    ctx = C.build_advice_context_sync()

    # JSON-serialisable and small
    try:
        blob = json.dumps(ctx, default=str)
        check("json_small", len(blob) <= 60 * 1024, f"{len(blob)} bytes")
    except (TypeError, ValueError) as e:
        check("json_small", False, f"not serialisable: {e}")

    # structure
    for key in ("gameweek", "manager", "squad", "captaincy", "transfers",
                "transfer_alternatives", "lineup", "assumptions"):
        check(f"has:{key}", key in ctx, "")

    # manager grounded
    check("manager", bool(ctx["manager"]["name"]) and ctx["manager"]["overall_rank"],
          f"{ctx['manager']['name']} rank={ctx['manager']['overall_rank']}")

    # squad: 15, bank/FT present
    sq = ctx["squad"]
    check("squad15", len(sq["players"]) == 15, f"{len(sq['players'])} players, bank £{sq['bank_m']}m, FT={sq['free_transfers']}")

    # captaincy grounded: ranked_by p_haul, recommended owned player is actually owned
    cap = ctx["captaincy"]
    owned_ids = {p["player_id"] for p in sq["players"]}
    ro = cap["recommended_owned"]
    check("captain_owned", cap["ranked_by"] == "p_haul" and ro and ro["player_id"] in owned_ids,
          f"owned pick={ro['web_name'] if ro else None} p_haul={ro['p_haul'] if ro else None}")
    # owned options really a subset of the squad
    check("captain_options_owned", all(o["player_id"] in owned_ids for o in cap["owned_options"]),
          f"{len(cap['owned_options'])} owned options")

    # transfer recommendation consistent with its own rule
    tr = ctx["transfers"]
    rule_ok = (tr["action"] == "hold") == (tr["best_net_uplift"] < C.HOLD_THRESHOLD_XP)
    check("transfer_rule", rule_ok, f"action={tr['action']} best_net={tr['best_net_uplift']} thresh={C.HOLD_THRESHOLD_XP}")
    # alternatives ranked by net_uplift
    alts = ctx["transfer_alternatives"]
    if len(alts) >= 2:
        check("alts_ranked", all(alts[i]["net_uplift"] >= alts[i + 1]["net_uplift"] for i in range(len(alts) - 1)),
              f"net {alts[0]['net_uplift']} -> {alts[-1]['net_uplift']}")

    # lineup changes reference real squad players
    ln = ctx["lineup"]
    changes_ok = all(ch["player_id"] in owned_ids for ch in ln["changes_vs_current"])
    check("lineup_changes", changes_ok, f"{len(ln['changes_vs_current'])} changes, bench_alert={ln['bench_alert']}, cap={ln['recommended_captain']}")

    # ---- human-readable eyeball dump ----
    print("\n" + "=" * 60)
    print(f"ADVICE CONTEXT — GW{ctx['gameweek']} — {ctx['manager']['name']} (rank {ctx['manager']['overall_rank']:,})")
    print("=" * 60)
    print(f"Bank £{sq['bank_m']}m | squad £{sq['total_value_m']}m | FT {sq['free_transfers']} ({sq['free_transfers_source']})")
    print(f"\nCAPTAIN (by p_haul): {ro['web_name'] if ro else '?'} "
          f"(p_haul {ro['p_haul'] if ro else '?'}, ceiling {ro.get('ceiling') if ro else '?'})")
    if cap["differential_available"]:
        print(f"  Differential angle: {cap['differential_note']}")
    print(f"\nTRANSFER: {tr['action'].upper()}")
    if tr["best_single"]:
        bs = tr["best_single"]
        print(f"  Best single: {bs['out_name']} -> {bs['in_name']}  "
              f"(net {bs['net_uplift']} xP, cost change £{bs.get('cost_change_m', '?')}m)")
    print(f"  {tr['note']}")
    print("\nLINEUP changes vs your current XI:")
    if ln["changes_vs_current"]:
        for ch in ln["changes_vs_current"]:
            print(f"  {ch['move'].upper():6} {ch['web_name']} ({ch['position']}, {ch['xp']} xP)")
    else:
        print("  none — your current XI is already optimal")
    print("\nWatch (lowest-xP starters):",
          ", ".join(f"{p['web_name']} {p['xp']}" for p in sq["watch_lowest_xp_starters"]))
    print("\nAssumptions:")
    for a in ctx["assumptions"]:
        print(f"  - {a}")

    print("\n" + "=" * 60)
    print(f"{len(fails)} failed" if fails else "ALL PASS")
    if fails:
        print("FAILED:", fails)
        sys.exit(1)


if __name__ == "__main__":
    main()
