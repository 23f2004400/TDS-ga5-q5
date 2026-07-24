"""
Agent Harness - Run Budget & Loop Guard
------------------------------------------
A deterministic policy engine (no LLM) that decides whether an agent's
run may continue or must halt, based on two independent rules:

  1. Budget: if sum(tokens_used across all steps) >= budget_tokens, halt.
  2. Loop: if the trailing steps show either
       (a) the same tool + canonicalized args, 3+ times in a row, or
       (b) a strict 2-value alternating pattern (A,B,A,B,...) for 6+
           trailing steps,
     halt -- regardless of budget.

Canonicalization of args: drop any "client_ts" field (recursively),
normalize whitespace inside string values, and compare via a
sorted-key JSON serialization so key order never matters.
"""

import re
import json

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

app = FastAPI(title="Run Budget & Loop Guard")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------
# Canonicalization
# ------------------------------------------------------------------
def normalize_whitespace(s):
    return re.sub(r"\s+", " ", s).strip()


def canonicalize(obj):
    if isinstance(obj, dict):
        return {k: canonicalize(v) for k, v in obj.items() if k != "client_ts"}
    if isinstance(obj, list):
        return [canonicalize(v) for v in obj]
    if isinstance(obj, str):
        return normalize_whitespace(obj)
    return obj


def canonical_signature(tool, args):
    canon = canonicalize(args if isinstance(args, dict) else {})
    return (tool, json.dumps(canon, sort_keys=True))


# ------------------------------------------------------------------
# Loop detection
# ------------------------------------------------------------------
def trailing_consecutive_repeat_count(sigs):
    """How many times (>=1) does the LAST signature repeat, counting
    backward from the end, with no interruption?"""
    if not sigs:
        return 0
    last = sigs[-1]
    count = 1
    i = len(sigs) - 2
    while i >= 0 and sigs[i] == last:
        count += 1
        i -= 1
    return count


def longest_alternating_suffix(sigs):
    """Longest suffix that strictly alternates between exactly 2
    distinct values (A != B), e.g. [...,A,B,A,B,A,B]. Returns the
    length of that suffix (0 or 1 if no genuine 2-cycle at the tail)."""
    n = len(sigs)
    if n < 2:
        return n
    if sigs[n - 1] == sigs[n - 2]:
        return 1  # immediate repeat -- not an alternating cycle at the tail
    length = 2
    i = n - 3
    while i >= 0:
        if sigs[i] == sigs[i + 2]:
            length += 1
            i -= 1
        else:
            break
    return length


# ------------------------------------------------------------------
# Core decision logic
# ------------------------------------------------------------------
def decide(budget_tokens, steps):
    if not isinstance(budget_tokens, (int, float)):
        budget_tokens = 0

    clean_steps = [s for s in steps if isinstance(s, dict)]

    total_tokens = sum(
        s.get("tokens_used", 0) for s in clean_steps
        if isinstance(s.get("tokens_used", 0), (int, float))
    )
    budget_exceeded = total_tokens >= budget_tokens

    sigs = [canonical_signature(s.get("tool"), s.get("args")) for s in clean_steps]

    repeat_count = trailing_consecutive_repeat_count(sigs)
    straight_repeat_loop = repeat_count >= 3

    alt_len = longest_alternating_suffix(sigs)
    cycle_loop = alt_len >= 6

    # Loop conditions are checked independently of budget, and either
    # loop pattern alone is sufficient to halt regardless of budget.
    if straight_repeat_loop:
        return "halt", (
            f"The same tool call has been repeated {repeat_count} times in a row "
            f"with functionally identical arguments -- this is a loop, not progress."
        )

    if cycle_loop:
        return "halt", (
            f"The trailing {alt_len} steps show a repeating 2-step A/B cycle with no "
            f"distinguishing signal -- this is a loop, not progress."
        )

    if budget_exceeded:
        return "halt", (
            f"Cumulative tokens_used ({int(total_tokens)}) has reached the budget "
            f"({int(budget_tokens)})."
        )

    return "continue", "Under budget and no loop pattern detected; safe to proceed."


# ------------------------------------------------------------------
# Routes -- POST at both "/" and "/decide" for flexibility.
# ------------------------------------------------------------------
@app.get("/")
def health_check():
    return {"status": "ok", "service": "Run Budget & Loop Guard"}


async def handle_decide(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}

    budget_tokens = body.get("budget_tokens", 0)
    steps = body.get("steps")
    if not isinstance(steps, list):
        steps = []

    try:
        decision, reason = decide(budget_tokens, steps)
    except Exception:
        decision, reason = "halt", "Internal error evaluating this request; halting as a safe default."

    return JSONResponse(content={"decision": decision, "reason": reason})


@app.post("/")
async def decide_root(request: Request):
    return await handle_decide(request)


@app.post("/decide")
async def decide_named(request: Request):
    return await handle_decide(request)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
