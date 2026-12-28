"""
src/daemon/compose/planner.py

request -> plan. The model is the language-understanding step and nothing else: it is shown the current time, only the blocks that fit the request (found by meaning), the plans that worked for similar
requests before, and the plan language -- and it answers with one JSON object in that language. It never answers the request, and nothing it writes is run unless plan.validate() accepts it; a plan that
fails is sent back once with the reasons, and is dropped if it fails again. A request that is not a task, or needs something no block does, comes back as compose=false with what was missing.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from . import blocks, plan as plan_mod

logger = logging.getLogger("ash.daemon.compose.planner")

SYSTEM = (
    "You turn a person's request into a task built ONLY from the blocks you are given. You do not answer the request and you do not say anything about the world. "
    "You output exactly one JSON object and nothing else."
)

LANGUAGE = """The plan language:
{
  "compose": true,
  "summary": "<one short sentence>",
  "window": {"until": "<HH:MM | +2h | YYYY-MM-DD HH:MM | back | null>", "end_when_back": <true|false>},
  "now": [ <step>, ... ],
  "rules": [ {"when": <trigger>, "do": [ <step>, ... ], "record": <true|false>} ],
  "finally": [ <step>, ... ]
}
"now" is done immediately (a question about the past, a one-off check). "rules" run while the window is open. "finally" is done when the window ends.
A trigger is exactly one of:
  {"event": {"block": "<source block>", "params": {...}, "kinds": ["<event kind>", ...]}}      an event from a source block
  {"value": {"block": "<numeric source block>", "params": {...}}, "op": "<", "than": 20}          fires when a number crosses (op is one of < <= > >= == !=)
  {"every": "+30m"}                                                                                repeatedly
  {"at": "HH:MM"}                                                                                  once, at that time
A step is {"block": "<step block>", "params": {...}, "as": "<name, optional>"}. Later steps in the same list may use {<name>} for what that step produced. If a step fails, steps that need it are skipped. In a step's text you may use {what} {value} {time} {kind} {last} (what happened, the number, the time, the kind of event, the previous step's output).
Rules:
- Use only the listed blocks and only their parameters; never invent one. "A report of what was recorded" is the ledger_report step.
- NOW is given. A clock time means the next time the clock shows it: at 16:00, "till 7" is "19:00". Use "back" for "until I'm back". Use null when nothing says how long.
- Use do_command only when the person asked for that action, and never inside an "every" rule.
- If the request is not a task (chat, a fact, a question about the world), or needs something no listed block can do, answer {"compose": false, "reason": "<short>", "missing": ["<each capability that is missing>"]} ("missing" may be empty).
Examples (of the format only):
Request: tell me when my battery drops below 15% in the next 3 hours
{"compose": true, "summary": "Tell you if the battery drops below 15% during the next 3 hours", "window": {"until": "+3h", "end_when_back": false}, "rules": [{"when": {"value": {"block": "battery_percent", "params": {}}, "op": "<", "than": 15}, "do": [{"block": "say", "params": {"text": "{what}"}}], "record": true}]}
Request: every 45 minutes until 6pm remind me to stand up
{"compose": true, "summary": "Remind you to stand up every 45 minutes until 18:00", "window": {"until": "18:00", "end_when_back": false}, "rules": [{"when": {"every": "+45m"}, "do": [{"block": "say", "params": {"text": "Time to stand up and stretch."}}], "record": false}]}
Request: copy the total from this page into my notes
{"compose": true, "summary": "Note the total on this page", "now": [{"block": "read_page", "params": {}, "as": "page"}, {"block": "find_value", "params": {"text": "{page}", "label": "Total"}, "as": "total"}, {"block": "append_note", "params": {"text": "Total: {total}"}}]}
Request: find the lease, pull out the pet rules and copy them
{"compose": true, "summary": "Copy the pet rules from your lease", "now": [{"block": "find_file", "params": {"query": "lease"}, "as": "file"}, {"block": "read_file", "params": {"path": "{file}"}, "as": "body"}, {"block": "pick_lines", "params": {"text": "{body}", "about": "pet"}, "as": "rules"}, {"block": "copy_text", "params": {"text": "{rules}"}}]}"""

_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)


@dataclass
class PlanResult:
    ok: bool
    plan: Optional[plan_mod.Plan] = None
    raw: Optional[Dict[str, Any]] = None
    reason: str = ""                            # not_a_task | missing | invalid | unparseable | error
    missing: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def extract(text: str) -> Optional[Dict[str, Any]]:
    m = _FENCE.search(text or "")
    s = m.group(1) if m else (text or "")
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        d = json.loads(s[i:j + 1])
    except ValueError:
        return None
    return d if isinstance(d, dict) else None


def build_prompt(request: str, now: float, chosen: List[blocks.Block], reg: blocks.Registry, examples: List[Dict[str, Any]], rt: Any = None) -> str:
    stamp = time.strftime("%A %Y-%m-%d %H:%M", time.localtime(now))
    shown = ""
    if examples:
        shown = "Plans that worked for similar requests before:\n" + "\n".join(f"Request: {e['request']}\n{json.dumps(e['plan'], ensure_ascii=False)}" for e in examples) + "\n\n"
    extra = "".join(f"{line}\n" for line in (b.listing(rt) for b in chosen if b.listing and rt is not None) if line)
    return f"{LANGUAGE}\n\nNOW: {stamp}\n\nBlocks you may use:\n{reg.catalog(chosen)}\n{extra}\n{shown}Request: {request}\nJSON:"


def plan_request(rt: Any, request: str, now: float, llm: Callable[[str, str], str], reg: Optional[blocks.Registry] = None, store: Any = None, embed: Optional[Callable] = None) -> PlanResult:
    reg = reg or blocks.default()
    chosen = reg.retrieve(embed, request)
    examples = store.similar(request, embed, 2) if store is not None else []
    skill = reg.get("run_skill")
    if skill is not None:                                          # offered whenever there is a skill to run, whatever the words of the request
        chosen = [b for b in chosen if b is not skill] + ([] if skill.unavailable(rt) else [skill])
    prompt = build_prompt(request, now, chosen, reg, examples, rt)
    try:
        text = llm(prompt, SYSTEM)
    except Exception:
        logger.exception("The planner could not reach the model")
        return PlanResult(False, reason="error")
    raw = extract(text)
    problem = ""
    for attempt in (0, 1):
        if raw is None:
            problem = "the reply was not a single JSON object"
        elif raw.get("compose") is False:
            missing = [str(m) for m in (raw.get("missing") or []) if str(m).strip()]
            return PlanResult(False, raw=raw, reason="missing" if missing else "not_a_task", missing=missing)
        else:
            plan, errors = plan_mod.validate(raw, rt, now, reg)
            if plan is not None:
                return PlanResult(True, plan=plan, raw=raw)
            problem = "; ".join(errors[:6])
        if attempt == 1:
            break
        try:
            text = llm(f"{prompt}\n{text}\n\nThat plan was rejected: {problem}.\nReturn the corrected plan as one JSON object, using only the listed blocks and parameters.\nJSON:", SYSTEM)
        except Exception:
            break
        raw = extract(text)
    return PlanResult(False, raw=raw, reason="unparseable" if raw is None else "invalid", errors=[problem])
