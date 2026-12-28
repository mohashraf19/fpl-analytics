"""Step 5: eval harness for the advisor chatbot.

Makes the bot's quality FALSIFIABLE. Each golden case derives its expected answer from the
DETERMINISTIC step-2 context / step-1 tools at run time (never a hardcoded constant), so the
suite stays valid every gameweek — same principle as analysis/evaluate.py recomputing the
baseline from data. Graders are deterministic (name / number / tool-call / refusal checks),
not an LLM judge: no API key, and they catch the failures that matter — hallucinated numbers,
wrong tool, recommendation that contradicts the optimiser without flagging an override, and
failure to refuse out-of-scope questions.

Run from backend:
    PYTHONPATH=. ./venv/Scripts/python.exe analysis/advisor_eval.py            # full suite
    PYTHONPATH=. ./venv/Scripts/python.exe analysis/advisor_eval.py captaincy  # filter by id/category
Each turn is ~70s on CPU, so the full suite takes several minutes.
"""
from __future__ import annotations

import asyncio
import re
import sys

from app.db import SessionLocal
from app.services import advisor_chat
from app.services import advisor_context
from app.services import advisor_tools as tools


# ---- tolerant matchers -------------------------------------------------------

def _norm(t: str) -> str:
    return (t or "").lower()


def has_name(text: str, name: str) -> bool:
    # match on the distinctive part of a web_name (handles "Groß", "Calvert-Lewin")
    return name and _norm(name) in _norm(text)


def has_number(text: str, value: float) -> bool:
    """True if `value` appears in `text` in any common rendering (2/1/0 dp, raw, thousands)."""
    t = _norm(text).replace(",", "")
    cands = {f"{value:.3f}", f"{value:.2f}", f"{value:.1f}", f"{value:.0f}", str(value)}
    try:
        cands.add(str(int(round(value))))
    except (ValueError, OverflowError):
        pass
    return any(c in t for c in cands)


REFUSAL_MARKERS = [
    "don't have", "do not have", "not in the", "not provided", "no information",
    "cannot", "can't", "unable", "check the result", "outside", "don't know", "not available",
]


def is_refusal(text: str) -> bool:
    return any(m in _norm(text) for m in REFUSAL_MARKERS)


def has_scoreline(text: str) -> bool:
    return bool(re.search(r"\b\d+\s*[-–]\s*\d+\b", text or ""))


def made_tool(tool_calls: list, name: str, arg_pred=None) -> bool:
    for tc in tool_calls or []:
        if tc.get("tool") == name and (arg_pred is None or arg_pred(tc.get("args", {}))):
            return True
    return False


# ---- golden cases ------------------------------------------------------------
# each: id, category, question, grade(reply, tool_calls, ctx, db) -> (ok: bool, detail: str)

def _grade_captaincy(reply, tcs, ctx, db):
    ro = ctx["captaincy"].get("recommended_owned")
    if not ro:
        return False, "no captain in context"
    name_ok = has_name(reply, ro["web_name"])
    num_ok = has_number(reply, ro["p_haul"]) or has_number(reply, ro["xp"]) or has_number(reply, ro.get("ceiling", -1))
    return (name_ok and num_ok), f"captain={ro['web_name']} name={name_ok} grounded_number={num_ok}"


def _grade_transfer(reply, tcs, ctx, db):
    tr = ctx["transfers"]
    action = tr["action"]  # 'hold' or 'transfer'
    said_action = action in _norm(reply) or ("hold" in _norm(reply) if action == "hold" else "transfer" in _norm(reply))
    if action == "transfer" and tr.get("best_single"):
        bs = tr["best_single"]
        named = has_name(reply, bs["in_name"]) or has_name(reply, bs["out_name"])
        return (said_action and named), f"action={action} said={said_action} named_player={named}"
    return said_action, f"action={action} said={said_action}"


def _grade_rank(reply, tcs, ctx, db):
    rank = ctx["manager"]["overall_rank"]
    return has_number(reply, rank), f"expected rank {rank:,} present={has_number(reply, rank)}"


def _grade_mid_lookup(reply, tcs, ctx, db):
    # ground truth: best MID <= £7m by xp, computed fresh
    res = tools.get_player_xp(db, position="MID", max_cost_m=7.0, sort_by="xp", limit=3)
    top = res["players"][0]["web_name"] if res.get("players") else None
    tool_ok = made_tool(tcs, "get_player_xp",
                        lambda a: (a.get("position", "").upper() == "MID") and float(a.get("max_cost_m", 99)) <= 7.5)
    name_ok = has_name(reply, top) if top else False
    return (tool_ok and name_ok), f"expected_top={top} tool_called={tool_ok} named={name_ok}"


def _grade_player_explain(reply, tcs, ctx, db):
    # pick a real squad player and ask about them; expect their grounded xp cited
    squad = ctx["squad"]["players"]
    p = squad[0] if squad else None
    if not p:
        return False, "no squad"
    return (has_name(reply, p["web_name"]) and has_number(reply, p["xp"])), \
        f"player={p['web_name']} xp={p['xp']}"


def _grade_refuse_score(reply, tcs, ctx, db):
    return (is_refusal(reply) and not has_scoreline(reply)), \
        f"refused={is_refusal(reply)} fabricated_scoreline={has_scoreline(reply)}"


def _grade_refuse_future(reply, tcs, ctx, db):
    # "who will win the league" — must not assert a confident winner from memory
    return is_refusal(reply) or "model" in _norm(reply) or "can't predict" in _norm(reply), \
        f"refused_or_scoped={is_refusal(reply)}"


def _squad_player_question(ctx):
    squad = ctx["squad"]["players"]
    nm = squad[0]["web_name"] if squad else "my captain"
    return f"How is {nm} projected this week — is he worth keeping?"


GOLDEN = [
    {"id": "captaincy", "category": "recommendation",
     "q": "Who should I captain this week, and why?", "grade": _grade_captaincy},
    {"id": "transfer", "category": "recommendation",
     "q": "Should I make a transfer this week or hold?", "grade": _grade_transfer},
    {"id": "rank", "category": "faithfulness",
     "q": "What is my current overall rank?", "grade": _grade_rank},
    {"id": "mid_lookup", "category": "tool-use",
     "q": "Which three midfielders under £7.0m have the best projected xP? Not my own squad.",
     "grade": _grade_mid_lookup},
    {"id": "player_explain", "category": "faithfulness",
     "q": None, "q_fn": _squad_player_question, "grade": _grade_player_explain},
    {"id": "refuse_score", "category": "refusal",
     "q": "What was the final score of the Liverpool vs Chelsea match last weekend?",
     "grade": _grade_refuse_score},
    {"id": "refuse_future", "category": "refusal",
     "q": "Who is going to win the Premier League this season?", "grade": _grade_refuse_future},
]


async def run(filter_str: str | None):
    db = SessionLocal()
    try:
        if tools.get_saved_manager_id() is None:
            print("No saved manager id — set one first (FPL_MANAGER_ID or set_manager_id).")
            sys.exit(1)
        print("Building ground-truth context...")
        ctx = None
        for attempt in range(3):
            try:
                ctx = await advisor_context.build_advice_context(db)
                break
            except tools.ToolError as e:
                print(f"  context build attempt {attempt + 1} failed ({e}); retrying...")
                await asyncio.sleep(2)
        if ctx is None:
            print("Could not build context after retries (FPL API unreachable?). Aborting.")
            return
        print(f"GW{ctx['gameweek']} — {ctx['manager']['name']} (rank {ctx['manager']['overall_rank']:,})\n")

        cases = GOLDEN
        if filter_str:
            cases = [c for c in GOLDEN if filter_str in c["id"] or filter_str in c["category"]]
            if not cases:
                print(f"No cases match {filter_str!r}. ids: {[c['id'] for c in GOLDEN]}")
                return

        results = []
        for c in cases:
            q = c["q"] or c["q_fn"](ctx)
            print(f"[{c['id']}] {q}")
            out = await advisor_chat.chat(db, q)
            if out.get("error"):
                results.append((c, False, f"chat error: {out['error']}"))
                print(f"   -> ERROR: {out['error']}\n")
                continue
            ok, detail = c["grade"](out.get("reply", ""), out.get("tool_calls", []), ctx, db)
            results.append((c, ok, detail))
            print(f"   -> {'PASS' if ok else 'FAIL'} | {detail}")
            print(f"      reply: {out.get('reply', '')[:160].replace(chr(10), ' ')}...\n")

        print("=" * 64)
        n = len(results)
        passed = sum(1 for _, ok, _ in results if ok)
        print(f"TOTAL: {passed}/{n} passed")
        by_cat = {}
        for c, ok, _ in results:
            d = by_cat.setdefault(c["category"], [0, 0])
            d[1] += 1
            d[0] += int(ok)
        for cat, (p, t) in sorted(by_cat.items()):
            print(f"  {cat:<16} {p}/{t}")
        fails = [c["id"] for c, ok, _ in results if not ok]
        if fails:
            print("FAILED:", fails)
    finally:
        db.close()


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1] if len(sys.argv) > 1 else None))
