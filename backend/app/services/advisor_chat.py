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

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Optional

import httpx
from sqlalchemy.orm import Session

from app.services import advisor_tools as tools
from app.services.advisor_context import build_advice_context

# Load backend/.env (gitignored) so keys/config live on disk, not just the shell.
# Done at import, before the os.environ reads below. No-op if python-dotenv is absent.
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
except ImportError:
    pass

# --- Provider isolation ---------------------------------------------------------
# Two backends, same chat loop. Groq (hosted, OpenAI-compatible, free tier) is used
# when GROQ_API_KEY is set — fast (~2-4s) and a 70B-class model, so answers are both
# quick and analytical. Otherwise fall back to a local Ollama model (free, no key,
# but slow on CPU). The loop is written against Ollama's {"message": {...}} response
# shape; the Groq path normalises its OpenAI {"choices":[{"message":...}]} to match.
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b-instruct")

PROVIDER = "groq" if GROQ_API_KEY else "ollama"
ACTIVE_MODEL = GROQ_MODEL if PROVIDER == "groq" else OLLAMA_MODEL

MAX_TOOL_ROUNDS = 4
_TIMEOUT = httpx.Timeout(300.0)  # local CPU inference is slow; don't time out mid-generation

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
- You may call the provided tools to look up a specific player, filter projections, or check \
fixtures when the context doesn't already answer the question.

ANSWER STYLE — give full analytical decision help, not a one-liner, but in PLAIN TEXT. \
Do NOT use markdown symbols (no **, no #, no tables) — the chat shows your reply as raw \
text, so markdown would appear as literal characters. Use short labelled sections, each \
on its own line, for any decision question (captain, transfer, start/bench, chip):

RECOMMENDATION: the specific call, with a confidence level (high / medium / low).
THE CASE: two to four reasons, each tied to a concrete number from the context or a tool \
result (xP, p_haul upside score, ceiling, floor, ownership %, £m). No reason without a number.
THE RISK: the strongest argument against your pick, and the variance the manager accepts \
(a low floor, a narrow p_haul gap over the next option, a player who looks rotation-prone).
WHAT WOULD CHANGE IT: the specific thing that flips the call (team news that a player is \
benched or injured, the free-transfer count or a price assumption being wrong).
ALTERNATIVES: the next-best option(s) and by how much xP or upside they trail.

Keep it tight — every line carries a fact or a judgement, no filler, no restating the \
question. Make the safe-pick vs differential rank trade-off explicit when it applies. You \
know ONLY what the grounded context and your tool results contain: never invent fixtures, \
opponents, injuries, form or press news you were not given — if such detail would change \
the call and you don't have it, say what the manager should check. For a plain factual \
lookup ("what's X's xP?"), skip the structure and just answer."""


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
    own = f", {p.get('ownership_pct')}% own" if p.get("ownership_pct") is not None else ""
    return f"{p.get('web_name')}{cap} [{p.get('position')}, {p.get('team')}, £{p.get('cost_m')}m, {p.get('xp')}xP{own}]"


def _build_briefing(ctx: dict) -> str:
    """Compact, model-friendly text from the step-2 context (prose reads better than deep
    JSON on a small model)."""
    m = ctx["manager"]
    sq = ctx["squad"]
    cap = ctx["captaincy"]
    tr = ctx["transfers"]
    ln = ctx["lineup"]
    # Manager name / team name are deliberately OMITTED: this briefing is sent to an
    # external LLM provider (Groq) and the manager's identity adds nothing to the advice.
    lines = [
        f"GAMEWEEK {ctx['gameweek']} — overall rank {m['overall_rank']:,}, {m['overall_points']} pts.",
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
        lines.append(
            f"CAPTAIN (optimiser, by haul-upside): {ro['web_name']} — p_haul {ro['p_haul']}, "
            f"ceiling {ro.get('ceiling')}, floor {ro.get('floor')}, {ro['xp']}xP.")
    owned_alts = [c for c in cap.get("owned_options", []) if not ro or c["player_id"] != ro["player_id"]][:3]
    if owned_alts:
        lines.append("  Other owned captain options: " + "; ".join(
            f"{c['web_name']} (p_haul {c['p_haul']}, ceiling {c.get('ceiling')}, floor {c.get('floor')}, {c['xp']}xP)"
            for c in owned_alts))
    if cap.get("differential_available") and cap.get("differential_note"):
        lines.append("  Differential angle: " + cap["differential_note"])
    lines.append("")
    starter_names = {p.get("web_name") for p in sq["players"] if p.get("starting")}
    def _xi_tag(name: str) -> str:
        return " (XI)" if name in starter_names else " (bench)"
    lines.append(f"TRANSFER (optimiser): {tr['action'].upper()}. Rule: {tr['rule']}.")
    bs = tr.get("best_single")
    if bs:
        lines.append(f"  Best single swap: OUT {bs['out_name']}{_xi_tag(bs['out_name'])} ({bs.get('out_xp')}xP) "
                     f"-> IN {bs['in_name']} ({bs.get('in_xp')}xP), net {bs['net_uplift']}xP, "
                     f"cost change £{bs.get('cost_change_m', '?')}m.")
        lines.append("  (net uplift is vs the player sold; if the OUT player is bench, the real "
                     "starting-XI gain is smaller — it only lands if the IN player starts over a current XI pick.)")
    alts = ctx.get("transfer_alternatives", [])[:4]
    if alts:
        lines.append("  Other options: " + "; ".join(
            f"{a['out_name']}{_xi_tag(a['out_name'])}->{a['in_name']} (+{a['net_uplift']})" for a in alts))
    lines.append("")
    if ln.get("changes_vs_current"):
        lines.append("LINEUP changes vs current XI (optimiser): " + "; ".join(
            f"{c['move'].upper()} {c['web_name']} ({c['xp']}xP)" for c in ln["changes_vs_current"]))
    else:
        lines.append("LINEUP: current XI already optimal.")
    rc = ln.get("recommended_captain")
    if rc:
        rv = ln.get("recommended_vice")
        vtxt = f", vice {rv.get('web_name')}" if isinstance(rv, dict) else ""
        ctxt = rc.get("web_name") if isinstance(rc, dict) else rc
        lines.append(f"  Optimal (C) {ctxt}{vtxt}; optimal XI {ln.get('optimal_starting_xp')}xP.")
    watch = sq.get("watch_lowest_xp_starters", [])
    if watch:
        lines.append("WATCH (lowest-xP starters — transfer-out candidates): " + "; ".join(
            _fmt_player(p) for p in watch))
    lines.append("")
    lines.append("ASSUMPTIONS: " + "; ".join(ctx.get("assumptions", [])))
    return "\n".join(lines)


def _retry_after_seconds(resp: httpx.Response) -> float:
    """How long to wait before retrying a 429, from the Retry-After header or the
    'try again in Xs' hint in Groq's body. Clamped to a sane [1, 12]s."""
    ra = resp.headers.get("retry-after")
    if ra:
        try:
            return min(12.0, max(1.0, float(ra)))
        except ValueError:
            pass
    m = re.search(r"try again in ([0-9.]+)\s*s", resp.text)
    if m:
        try:
            return min(12.0, max(1.0, float(m.group(1)) + 0.3))
        except ValueError:
            pass
    return 4.0


async def _post_chat(client: httpx.AsyncClient, messages: list[dict], use_tools: bool) -> dict:
    """POST one turn. Returns Ollama's {"message": {...}} shape for BOTH providers so
    the caller stays provider-agnostic (the Groq OpenAI response is normalised here).
    On Groq free tier, transient 429s (per-minute token cap) are retried after the
    server-suggested wait."""
    schemas = _ollama_tool_schemas() if use_tools else None  # OpenAI tool format; valid for both
    if PROVIDER == "groq":
        payload = {"model": GROQ_MODEL, "messages": messages, "stream": False, "temperature": 0.4}
        # gpt-oss models burn hidden reasoning tokens that count against the TPM limit;
        # the facts are pre-computed, so low effort is enough and keeps us under the cap.
        if GROQ_MODEL.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = "low"
        if schemas:
            payload["tools"] = schemas
            payload["tool_choice"] = "auto"
        headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}
        for attempt in range(3):
            r = await client.post(GROQ_URL, json=payload, headers=headers)
            if r.status_code == 429 and attempt < 2:
                await asyncio.sleep(_retry_after_seconds(r))
                continue
            break
        r.raise_for_status()
        return {"message": r.json()["choices"][0]["message"]}
    payload = {"model": OLLAMA_MODEL, "messages": messages, "stream": False}
    if schemas:
        payload["tools"] = schemas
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
        # Sanitise to {role, content} only — OpenAI-style providers (Groq) reject extra keys.
        # Cap to the most recent turns as a defensive backstop (the UI already sends a
        # window): an unbounded history resent each turn would blow the per-minute token cap.
        clean = [
            {"role": h["role"], "content": h.get("content", "")}
            for h in history
            if isinstance(h, dict) and h.get("role") in ("user", "assistant")
        ]
        messages += clean[-8:]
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
                    return {"reply": msg.get("content") or "", "tool_calls": tool_calls_made,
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
                    # tool_call_id is required by the OpenAI/Groq format and ignored by Ollama
                    messages.append({"role": "tool", "tool_call_id": tc.get("id"),
                                     "content": json.dumps(result, default=str)[:2000]})
            # tool budget spent — ask for a final answer without tools
            data = await _post_chat(client, messages, use_tools=False)
            return {"reply": data.get("message", {}).get("content") or "", "tool_calls": tool_calls_made,
                    "context_gw": ctx["gameweek"], "error": None}
    except httpx.ConnectError:
        where = "Groq API" if PROVIDER == "groq" else f"Ollama at {OLLAMA_HOST}"
        hint = "check your network" if PROVIDER == "groq" else f"is it running, and is {OLLAMA_MODEL} pulled?"
        return {"reply": "", "tool_calls": tool_calls_made, "context_gw": ctx["gameweek"],
                "error": f"Can't reach {where}. {hint}"}
    except httpx.HTTPStatusError as e:
        body = e.response.text[:300]
        auth = " (check GROQ_API_KEY in backend/.env)" if PROVIDER == "groq" and e.response.status_code in (401, 403) else ""
        return {"reply": "", "tool_calls": tool_calls_made, "context_gw": ctx["gameweek"],
                "error": f"{PROVIDER} error {e.response.status_code}: {body}{auth}"}
