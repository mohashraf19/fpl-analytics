"""Step 3 of the advisor bot: the chat loop, running on a LOCAL open model via Ollama
(default qwen2.5:7b-instruct). Free, no API key, self-hosted.

Context-first design: the heavy lifting (xP, optimiser, the single-GW recommendation) is
done deterministically in step 2 and handed to the model as a grounded briefing. The model
NARRATES and lightly reasons over it, and may call a few fast read-only drill-down tools
for follow-ups. It is NOT turned loose to orchestrate the whole tool set — that is fragile
on a 7B model, and unnecessary because the facts are already computed.

Provider is isolated here: swap OLLAMA_* for Groq's free endpoint, or for the Anthropic
SDK, without touching the tools or the context assembler.
"""
from __future__ import annotations

import json
import os
from typing import Optional

import httpx
from sqlalchemy.orm import Session

from app.services import advisor_tools as tools
from app.services.advisor_context import build_advice_context

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b-instruct")
MAX_TOOL_ROUNDS = 4
_TIMEOUT = httpx.Timeout(300.0)  # CPU inference is slow; don't time out mid-generation

# fast, read-only, non-FPL-API drill-down tools (team/transfers/bench are already baked
# into the briefing, so they aren't exposed — keeps the loop fast and avoids FPL flakiness)
_CHAT_TOOLS = ["search_player", "get_player_xp", "explain_player", "get_fixtures"]

SYSTEM_PROMPT = """You are an FPL (Fantasy Premier League) advisor for ONE manager, for the \
upcoming gameweek. You are given a GROUNDED CONTEXT below: the manager's squad, the model's \
expected-points (xP) projections, and an optimiser's recommendations.

Hard rules:
- Base EVERY claim on the grounded context or on a tool result. NEVER invent players, prices, \
fixtures, ownership or numbers from memory — if it isn't in the context or a tool result, say \
you don't have it.
- Quote the actual numbers (xP, £m, p_haul) when you make a point.
- The captain / transfer / lineup recommendations in the context come from an OPTIMISER. You \
may agree or override them, but if you override, SAY you are overriding the optimiser and give \
your reason (fixture run, injury/role news, rotation risk, variance for rank).
- 'p_haul' is an UPSIDE RANKING SCORE, not a calibrated probability. Do not phrase it as "a 63% \
chance". Say "highest haul-upside score" instead.
- You are ADVISORY ONLY: you recommend; the manager makes the moves themselves in the FPL app. \
Never say you have made a transfer or set a captain.
- Be concise and concrete. Lead with the recommendation, then the one-line why.
- You may call the provided tools to look up a specific player, filter projections, or check \
fixtures when the context doesn't already answer the question."""


def _ollama_tool_schemas() -> list[dict]:
    out = []
    for name in _CHAT_TOOLS:
        _fn, model, _is_async, desc = tools.CORE_TOOLS[name]
        out.append({
            "type": "function",
            "function": {"name": name, "description": desc, "parameters": model.model_json_schema()},
        })
    return out


def _fmt_player(p: dict) -> str:
    cap = " (C)" if p.get("is_captain") else (" (VC)" if p.get("is_vice_captain") else "")
    return f"{p.get('web_name')}{cap} [{p.get('position')}, {p.get('team')}, £{p.get('cost_m')}m, {p.get('xp')}xP]"


def _build_briefing(ctx: dict) -> str:
    """Compact, model-friendly text from the step-2 context (prose reads better than deep
    JSON on a small model)."""
    m = ctx["manager"]
    sq = ctx["squad"]
    cap = ctx["captaincy"]
    tr = ctx["transfers"]
    ln = ctx["lineup"]
    lines = [
        f"GAMEWEEK {ctx['gameweek']} — {m['name']} ({m['team_name']}), overall rank {m['overall_rank']:,}, {m['overall_points']} pts.",
        f"Bank £{sq['bank_m']}m, squad value £{sq['total_value_m']}m, free transfers {sq['free_transfers']} ({sq['free_transfers_source']}).",
        "",
        "SQUAD (starters first):",
    ]
    for p in sq["players"]:
        mark = "  XI " if p.get("starting") else "  BN "
        lines.append(mark + _fmt_player(p))
    lines.append("")
    ro = cap.get("recommended_owned")
    if ro:
        lines.append(f"CAPTAIN (optimiser, by haul-upside): {ro['web_name']} — p_haul {ro['p_haul']}, ceiling {ro.get('ceiling')}, {ro['xp']}xP.")
    if cap.get("differential_available") and cap.get("differential_note"):
        lines.append("  Differential angle: " + cap["differential_note"])
    lines.append("")
    lines.append(f"TRANSFER (optimiser): {tr['action'].upper()}. Rule: {tr['rule']}.")
    bs = tr.get("best_single")
    if bs:
        lines.append(f"  Best single swap: OUT {bs['out_name']} ({bs.get('out_xp')}xP) -> IN {bs['in_name']} ({bs.get('in_xp')}xP), "
                     f"net {bs['net_uplift']}xP, cost change £{bs.get('cost_change_m', '?')}m.")
    alts = ctx.get("transfer_alternatives", [])[:4]
    if alts:
        lines.append("  Other options: " + "; ".join(
            f"{a['out_name']}->{a['in_name']} (+{a['net_uplift']})" for a in alts))
    lines.append("")
    if ln.get("changes_vs_current"):
        lines.append("LINEUP changes vs current XI (optimiser): " + "; ".join(
            f"{c['move'].upper()} {c['web_name']} ({c['xp']}xP)" for c in ln["changes_vs_current"]))
    else:
        lines.append("LINEUP: current XI already optimal.")
    lines.append("ASSUMPTIONS: " + "; ".join(ctx.get("assumptions", [])))
    return "\n".join(lines)


async def _post_chat(client: httpx.AsyncClient, messages: list[dict], use_tools: bool) -> dict:
    payload = {"model": OLLAMA_MODEL, "messages": messages, "stream": False}
    if use_tools:
        payload["tools"] = _ollama_tool_schemas()
    r = await client.post(f"{OLLAMA_HOST}/api/chat", json=payload)
    r.raise_for_status()
    return r.json()


async def chat(db: Session, user_message: str, history: Optional[list[dict]] = None) -> dict:
    """Run one advisor turn. Returns {reply, tool_calls, context_gw, error}."""
    try:
        ctx = await build_advice_context(db)
    except tools.ToolError as e:
        return {"reply": "", "tool_calls": [], "context_gw": None, "error": str(e)}

    briefing = _build_briefing(ctx)
    messages = [{"role": "system", "content": SYSTEM_PROMPT + "\n\n=== GROUNDED CONTEXT ===\n" + briefing}]
    if history:
        messages += [h for h in history if isinstance(h, dict) and h.get("role") in ("user", "assistant")]
    messages.append({"role": "user", "content": user_message})

    tool_calls_made: list[dict] = []
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            for _ in range(MAX_TOOL_ROUNDS):
                data = await _post_chat(client, messages, use_tools=True)
                msg = data.get("message", {})
                messages.append(msg)
                tcs = msg.get("tool_calls") or []
                if not tcs:
                    return {"reply": msg.get("content", ""), "tool_calls": tool_calls_made,
                            "context_gw": ctx["gameweek"], "error": None}
                for tc in tcs:
                    fn = tc.get("function", {})
                    name = fn.get("name", "")
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except ValueError:
                            args = {}
                    result = tools.call_tool(name, args, db=db)
                    tool_calls_made.append({"tool": name, "args": args})
                    messages.append({"role": "tool", "content": json.dumps(result, default=str)[:4000]})
            # tool budget spent — ask for a final answer without tools
            data = await _post_chat(client, messages, use_tools=False)
            return {"reply": data.get("message", {}).get("content", ""), "tool_calls": tool_calls_made,
                    "context_gw": ctx["gameweek"], "error": None}
    except httpx.ConnectError:
        return {"reply": "", "tool_calls": tool_calls_made, "context_gw": ctx["gameweek"],
                "error": f"Can't reach Ollama at {OLLAMA_HOST}. Is it running, and is {OLLAMA_MODEL} pulled?"}
    except httpx.HTTPStatusError as e:
        body = e.response.text[:300]
        return {"reply": "", "tool_calls": tool_calls_made, "context_gw": ctx["gameweek"],
                "error": f"Ollama error {e.response.status_code}: {body}"}
