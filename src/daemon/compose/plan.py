"""
src/daemon/compose/plan.py

The plan language, the validator, and the read-back.

    {"compose": true, "summary": "...",
     "window": {"until": "19:00" | "+2h" | "back" | null, "end_when_back": false},
     "now":     [step, ...],                    done immediately: a question about the past, a one-off check
     "rules":   [{"when": trigger, "do": [step, ...], "record": true}, ...],
     "finally": [step, ...]}                    done when the window ends

    trigger  {"event": {"block", "params", "kinds"}}                  an event from a source block
             {"value": {"block", "params"}, "op": "<", "than": 20}    a numeric source crossing a threshold (fires once when it crosses; again after it has gone back)
             {"every": "+30m"}      {"at": "08:00"}
    step     {"block": "say", "params": {"text": "{what} at {time}"}}

validate() decides whether a plan MAY run: every block exists and is the right kind, parameters are typed, times resolve and are sane, the blocks are available now (privacy, kids mode, sensors), commands
are not hidden in repeating rules, limits hold. A plan that fails is never run. describe() writes the read-back from the plan's structure, not from anything the model said.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from . import blocks, times

MAX_S = 12 * 3600.0
MAX_WINDOW = 24 * 3600.0
MAX_RULES, MAX_STEPS = 6, 6
OPS = {"<": "below", "<=": "to or below", ">": "above", ">=": "to or above", "==": "to", "!=": "away from"}


class _Safe(dict):
    def __missing__(self, key):
        return "{" + key + "}"


@dataclass
class Step:
    block: str
    params: Dict[str, Any] = field(default_factory=dict)
    out: str = ""                               # "as": the name later steps use for what this one produced


@dataclass
class Rule:
    kind: str                                   # event | value | every | at
    source: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    kinds: List[str] = field(default_factory=list)
    op: str = ""
    than: float = 0.0
    every_s: float = 0.0
    at_ts: float = 0.0
    do: List[Step] = field(default_factory=list)
    record: bool = True


@dataclass
class Plan:
    summary: str = ""
    until: float = 0.0
    until_back: bool = False
    now_steps: List[Step] = field(default_factory=list)
    rules: List[Rule] = field(default_factory=list)
    finally_steps: List[Step] = field(default_factory=list)
    acts: bool = False

    def sources(self) -> Set[str]:
        return {r.source for r in self.rules if r.source}

    def watches(self) -> bool:
        return bool(self.rules)

    def to_json(self) -> Dict[str, Any]:
        st = lambda ss: [{"block": s.block, "params": s.params, **({"as": s.out} if s.out else {})} for s in ss]
        return {"summary": self.summary, "until": self.until, "until_back": self.until_back, "acts": self.acts, "now": st(self.now_steps), "finally": st(self.finally_steps),
                "rules": [{"kind": r.kind, "source": r.source, "params": r.params, "kinds": r.kinds, "op": r.op, "than": r.than, "every_s": r.every_s, "at_ts": r.at_ts, "do": st(r.do), "record": r.record}
                          for r in self.rules]}

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "Plan":
        ss = lambda xs: [Step(x["block"], dict(x.get("params") or {}), str(x.get("as") or "")) for x in (xs or [])]
        return cls(str(d.get("summary", "")), float(d.get("until", 0.0)), bool(d.get("until_back")), ss(d.get("now")),
                   [Rule(r["kind"], r.get("source", ""), dict(r.get("params") or {}), list(r.get("kinds") or []), r.get("op", ""), float(r.get("than", 0.0)), float(r.get("every_s", 0.0)),
                         float(r.get("at_ts", 0.0)), ss(r.get("do")), bool(r.get("record", True))) for r in (d.get("rules") or [])],
                   ss(d.get("finally")), bool(d.get("acts")))


# ---- validation -----------------------------------------------------------------------------------------------------------------------------------------------
def _step(raw: Any, where: str, reg, rt, errors: List[str], in_every: bool = False, named: Optional[Set[str]] = None) -> Optional[Step]:
    if not isinstance(raw, dict):
        errors.append(f"{where}: a step is an object with 'block' and 'params'")
        return None
    blk = reg.get(raw.get("block"))
    if blk is None or blk.kind != "step":
        errors.append(f"{where}: {raw.get('block')!r} is not a step block")
        return None
    p = raw.get("params")
    named = named if named is not None else set()
    params, errs = blk.check_params(p if isinstance(p, dict) else {}, named)
    errors.extend(f"{where}: {e}" for e in errs)
    why = blk.unavailable(rt)
    if why:
        errors.append(f"{where}: {blk.name} can't be used now: {why}")
    # words read out of a file or a page are data: they never become a command
    if blk.name == "do_command" and any("{" + n + "}" in str(v) for v in params.values() for n in named | {"last"}):
        errors.append(f"{where}: a command can't be built from what an earlier step produced")
    out = str(raw.get("as") or "")
    if out and (not re.fullmatch(r"[a-z_]\w{0,30}", out) or out in blocks.TEMPLATE_VARS):
        errors.append(f"{where}: 'as' must be a new short lower-case name")
        out = ""
    if blk.check and not errs:
        bad = blk.check(rt, params)
        if bad:
            errors.append(f"{where}: {bad}")
    if blk.effect == "act" and in_every:
        errors.append(f"{where}: commands are not allowed in a repeating rule")
    if out:
        named.add(out)
    return Step(blk.name, params, out)


def _steps(raw: Any, where: str, reg, rt, errors: List[str], limit: int = MAX_STEPS, in_every: bool = False) -> List[Step]:
    if raw in (None, ""):
        return []
    if not isinstance(raw, list):
        errors.append(f"{where} must be a list of steps")
        return []
    if len(raw) > limit:
        errors.append(f"{where} has more than {limit} steps")
    named: Set[str] = set()                    # names are known only to later steps of the same list
    out = [_step(s, f"{where}[{i}]", reg, rt, errors, in_every, named) for i, s in enumerate(raw[:limit])]
    return [s for s in out if s is not None]


def _source(raw: Any, where: str, reg, rt, errors: List[str], numeric: bool):
    if not isinstance(raw, dict):
        errors.append(f"{where}: needs a 'block'")
        return None, {}
    blk = reg.get(raw.get("block"))
    if blk is None or blk.kind != "source":
        errors.append(f"{where}: {raw.get('block')!r} is not a source block")
        return None, {}
    if numeric != ("value" in blk.emits):
        errors.append(f"{where}: {blk.name} is {'not ' if numeric else ''}a numeric source, so it belongs in {'an event' if numeric else 'a value'} rule")
        return None, {}
    p = raw.get("params")
    params, errs = blk.check_params(p if isinstance(p, dict) else {})
    errors.extend(f"{where}: {e}" for e in errs)
    why = blk.unavailable(rt)
    if why:
        errors.append(f"{where}: {blk.name} can't be used now: {why}")
    return blk, params


def validate(raw: Any, rt: Any, now: float, reg=None) -> Tuple[Optional[Plan], List[str]]:
    reg = reg or blocks.default()
    errors: List[str] = []
    if not isinstance(raw, dict):
        return None, ["the plan is not a JSON object"]
    win = raw.get("window") if isinstance(raw.get("window"), dict) else {}
    spec = win.get("until")
    until: Optional[float] = None
    until_back = bool(win.get("end_when_back"))
    if spec in (None, "", "none", "null"):
        pass
    elif str(spec).strip().lower() == "back":
        until_back = True
    else:
        until = times.parse_time(spec, now)
        if until is None:
            errors.append(f"window.until {spec!r} is not a time (use HH:MM, +2h, 2024-05-01 19:00, back, or null)")
        elif not now + 30.0 <= until <= now + MAX_WINDOW:
            errors.append("window.until must be between 30 seconds and 24 hours from now")
    now_steps = _steps(raw.get("now"), "now", reg, rt, errors)
    rules: List[Rule] = []
    raw_rules = raw.get("rules") or []
    if not isinstance(raw_rules, list):
        errors.append("rules must be a list")
        raw_rules = []
    if len(raw_rules) > MAX_RULES:
        errors.append(f"more than {MAX_RULES} rules")
    for i, r in enumerate(raw_rules[:MAX_RULES]):
        w = r.get("when") if isinstance(r, dict) else None
        where = f"rules[{i}]"
        if not isinstance(w, dict):
            errors.append(f"{where}: needs a 'when'")
            continue
        rule = Rule("")
        if "event" in w:
            e = w["event"]
            blk, params = _source(e, f"{where}.when.event", reg, rt, errors, numeric=False)
            if blk is None:
                continue
            kinds = [str(k) for k in (e.get("kinds") or [])]
            bad = [k for k in kinds if k not in blk.emits]
            if bad:
                errors.append(f"{where}: {blk.name} emits {', '.join(blk.emits)}, not {', '.join(bad)}")
            rule = Rule("event", blk.name, params, kinds)
        elif "value" in w:
            blk, params = _source(w["value"], f"{where}.when.value", reg, rt, errors, numeric=True)
            if blk is None:
                continue
            op = str(w.get("op", "")).strip()
            try:
                than = float(w.get("than"))
            except (TypeError, ValueError):
                errors.append(f"{where}: 'than' must be a number")
                continue
            if op not in OPS:
                errors.append(f"{where}: op must be one of {', '.join(OPS)}")
                continue
            rule = Rule("value", blk.name, params, [], op, than)
        elif "every" in w:
            sec = times.parse_time(w["every"], 0.0) if str(w["every"]).strip().startswith("+") else None
            if sec is None or sec < 60.0:
                errors.append(f"{where}: 'every' must look like +30m or +1h and be at least a minute")
                continue
            rule = Rule("every", every_s=sec)
        elif "at" in w:
            ts = times.parse_time(w["at"], now)
            if ts is None or not now < ts <= now + MAX_WINDOW:
                errors.append(f"{where}: 'at' must be a time within the next 24 hours (HH:MM)")
                continue
            rule = Rule("at", at_ts=ts)
        else:
            errors.append(f"{where}: 'when' needs one of event, value, every, at")
            continue
        rule.do = _steps(r.get("do"), f"{where}.do", reg, rt, errors, in_every=(rule.kind == "every"))
        if not rule.do:
            errors.append(f"{where}: does nothing (no steps)")
        rule.record = bool(r.get("record", True))
        rules.append(rule)
    finals = _steps(raw.get("finally"), "finally", reg, rt, errors, limit=4)
    if not (rules or now_steps):
        errors.append("the plan has no rules and nothing to do now")
    if errors:
        return None, errors
    if rules:
        if until is None:
            until = now + MAX_S
            late = [r.at_ts for r in rules if r.at_ts > until]
            if late:
                until = max(late) + 120.0
        elif any(r.at_ts > until for r in rules):
            return None, ["a rule's 'at' time is after the end of the window"]
    plan = Plan(str(raw.get("summary") or "")[:200], until or now, until_back, now_steps, rules, finals)
    plan.acts = any(reg.get(s.block).effect == "act" for s in (plan.now_steps + plan.finally_steps + [x for r in plan.rules for x in r.do]))
    return plan, []


# ---- the read-back --------------------------------------------------------------------------------------------------------------------------------------------
def _say_step(s: Step, reg) -> str:
    return reg.get(s.block).phrase.format_map(_Safe(s.params)) if reg.get(s.block).phrase else s.block


def describe(plan: Plan, now: float, reg=None) -> str:
    reg = reg or blocks.default()
    bits: List[str] = []
    for r in plan.rules:
        if r.kind == "event":
            when = "when " + reg.get(r.source).phrase.format_map(_Safe(r.params))
            if r.kinds:
                when += f" ({' or '.join(r.kinds)})"
        elif r.kind == "value":
            when = f"when {reg.get(r.source).phrase.format_map(_Safe(r.params))} goes {OPS[r.op]} {r.than:g}"
        elif r.kind == "every":
            when = f"every {times.span(r.every_s)}"
        else:
            when = f"at {times.hm(r.at_ts)}"
        steps = " and ".join(_say_step(s, reg) for s in r.do)
        note = ", and note it" if r.record and r.kind in ("event", "value") else ""
        bits.append(f"{when}, I'll {steps}{note}")
    out = ["Here's the plan: " + "; ".join(bits) + "." if bits else "Here's what I'll do:"]
    if plan.rules:
        end = "until you're back (at most " + times.span(plan.until - now) + ")" if plan.until_back else f"until {times.hm(plan.until)}"
        out.append(f"It runs {end}.")
    if plan.now_steps:
        out.append("Right now I'll " + " and ".join(_say_step(s, reg) for s in plan.now_steps) + ".")
    if plan.finally_steps:
        out.append("When it ends I'll " + " and ".join(_say_step(s, reg) for s in plan.finally_steps) + ".")
    if plan.acts:
        out.append("That includes running commands on the computer.")
    out.append("Go ahead?")
    return " ".join(out)
