"""
src/daemon/compose/runner.py

One interpreter for any valid plan (plan.py). A task is a plan with a start, an end and a state; on every tick each rule is looked at:

    event   its source block is polled (once per tick however many rules use it); events of the wanted kinds fire the rule
    value   the numeric source is polled; the rule fires once when the number crosses the threshold, and again only after it has gone back
    every   fires when its interval has passed
    at      fires once, when the time comes

A firing writes the observation to the ledger (if the rule records) and runs the rule's steps, each with {what} {value} {time} {kind} {last} filled in; what the steps produced but nothing delivered is
spoken. When the window ends -- or the person is back, if the plan says so -- the "finally" steps run, the sources are closed (the camera is turned back off if it was off), and the task is done.
Tasks are kept in a file, so a restart picks them up. Nothing in here knows what a camera or a battery is: that is in the blocks.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from . import blocks, plan as plan_mod
from .times import hm, span

logger = logging.getLogger("ash.daemon.compose.runner")

_OPS = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b, "==": lambda a, b: a == b, "!=": lambda a, b: a != b}


def _fill(text: str, vars_: Dict[str, str]) -> str:
    return re.sub(r"\{(\w+)\}", lambda m: str(vars_.get(m.group(1), m.group(0))), text)


class Runner:
    def __init__(self, path: Optional[str] = None, clock=time.time, reg: Optional[blocks.Registry] = None):
        self.path, self.clock = path, clock
        self.reg = reg or blocks.default()
        self.tasks: List[Dict[str, Any]] = []
        self.last: Dict[str, Any] = {}          # how the last run_now went: failures, whether anything was changed, what to ask
        self._plans: Dict[str, plan_mod.Plan] = {}
        self._state: Dict[str, Dict[str, Any]] = {}
        self._load()

    # -- disk -----------------------------------------------------------------------------------------------------------------------------------------------------
    def _load(self) -> None:
        if not self.path or not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                self.tasks = list(json.load(fh).get("tasks", []))[-50:]
        except (OSError, ValueError):
            self.tasks = []

    def save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)) or ".", exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"tasks": self.tasks[-50:]}, fh)
            os.replace(tmp, self.path)
        except OSError:
            logger.debug("could not save the compose tasks", exc_info=True)

    # -- tasks ----------------------------------------------------------------------------------------------------------------------------------------------------
    def active(self) -> List[Dict[str, Any]]:
        return [t for t in self.tasks if t["status"] == "active"]

    def latest(self) -> Optional[Dict[str, Any]]:
        return self.tasks[-1] if self.tasks else None

    def add(self, plan: plan_mod.Plan, request: str, now: float) -> Dict[str, Any]:
        t = {"id": f"t{int(now)}-{len(self.tasks)}", "request": request, "plan": plan.to_json(), "started": now, "until": plan.until, "status": "active", "fired": {}}
        self.tasks.append(t)
        self.save()
        return t

    def _plan_of(self, t: Dict[str, Any]) -> Optional[plan_mod.Plan]:
        p = self._plans.get(t["id"])
        if p is None:
            try:
                p = self._plans[t["id"]] = plan_mod.Plan.from_json(t["plan"])
            except Exception:
                logger.exception("A saved task could not be read")
                return None
        return p

    def status(self, now: float) -> str:
        act = self.active()
        if not act:
            return "I'm not running anything right now."
        parts = []
        for t in act:
            p = self._plan_of(t)
            parts.append(f"\u201c{(p.summary if p and p.summary else t['request'])[:80]}\u201d until {hm(t['until'])}, since {hm(t['started'])}")
        return "Running: " + "; ".join(parts) + "."

    # -- one-off steps (questions about the past, checks) ---------------------------------------------------------------------------------------------------------
    def run_now(self, rt, plan: plan_mod.Plan, now: float) -> str:
        ctx = blocks.Ctx(rt, rt.obs, start=now)
        st: Dict[str, Any] = {"step": {}}
        self.last = {"failures": [], "acted": False, "ask": None}
        outs, _delivered = self._run_steps(ctx, plan.now_steps, {"kind": "now", "what": "", "t": now}, now, st, deliver=False)
        return " ".join(o for o in outs if o)

    # -- the tick -------------------------------------------------------------------------------------------------------------------------------------------------
    def tick(self, rt, now: float) -> None:
        for t in self.active():
            try:
                plan = self._plan_of(t)
                if plan is None:
                    t["status"] = "failed"
                    continue
                ctx = blocks.Ctx(rt, rt.obs, start=t["started"])
                st = self._state.setdefault(t["id"], {"src": {}, "blk": {}, "rule": {}, "step": {}})
                if now >= plan.until:
                    self._finish(rt, t, plan, ctx, st, now, "time")
                    continue
                polled: Dict[str, List[Dict[str, Any]]] = {}
                for i, rule in enumerate(plan.rules):
                    for ev in self._events(ctx, t, plan, rule, i, st, polled, now):
                        self._fire(ctx, t, plan, rule, ev, st, now)
                if t.get("returned") and plan.until_back:
                    self._finish(rt, t, plan, ctx, st, now, "back")
            except Exception:
                logger.exception("A task failed on a tick")

    def _poll(self, ctx: blocks.Ctx, rule: plan_mod.Rule, st: Dict[str, Any], polled: Dict[str, List[Dict[str, Any]]], now: float) -> List[Dict[str, Any]]:
        key = rule.source + "|" + json.dumps(rule.params, sort_keys=True)
        if key not in polled:
            blk = self.reg.get(rule.source)
            sst = st["src"].setdefault(key, {})
            st["blk"][key] = (blk, rule.params)
            polled[key] = blk.poll(ctx, rule.params, sst, now) if blk is not None and blk.poll else []
        return polled[key]

    def _events(self, ctx, t, plan, rule, i, st, polled, now) -> List[Dict[str, Any]]:
        if rule.kind in ("event", "value"):
            evs = self._poll(ctx, rule, st, polled, now)
            if any(e.get("kind") == "back" for e in evs):
                t["returned"] = True
            if rule.kind == "event":
                return [e for e in evs if e.get("kind") != "back" and (not rule.kinds or e.get("kind") in rule.kinds)]
            vals = [e for e in evs if e.get("value") is not None]
            if not vals:
                return []
            rs = st["rule"].setdefault(i, {"armed": True})
            e = vals[-1]
            if _OPS[rule.op](float(e["value"]), rule.than):
                if rs["armed"]:
                    rs["armed"] = False
                    return [e]
            else:
                rs["armed"] = True
            return []
        if rule.kind == "every":
            rs = st["rule"].setdefault(i, {"next": t["started"] + rule.every_s})
            if now >= rs["next"]:
                rs["next"] = now + rule.every_s
                return [{"kind": "every", "what": "", "t": now}]
            return []
        if rule.kind == "at" and now >= rule.at_ts and not t["fired"].get(str(i)):
            t["fired"][str(i)] = now
            self.save()
            return [{"kind": "at", "what": "", "t": now}]
        return []

    def _fire(self, ctx, t, plan, rule, ev, st, now) -> None:
        blk = self.reg.get(rule.source) if rule.source else None
        if rule.record and blk is not None:
            what = ev.get("what") or f"{blk.name} {ev.get('kind', '')}"
            ctx.obs.record(blk.sensor or blk.name, str(ev.get("kind", "")), what, t=ev.get("t", now), task=t["id"])
        self._run_steps(ctx, rule.do, ev, now, st, deliver=True)

    def _run_steps(self, ctx, steps: List[plan_mod.Step], ev: Dict[str, Any], now: float, st: Dict[str, Any], deliver: bool) -> Tuple[List[str], bool]:
        vars_ = {"what": str(ev.get("what", "")), "value": ("" if ev.get("value") is None else f"{float(ev['value']):g}"), "time": hm(now), "kind": str(ev.get("kind", "")), "last": "", "rule": ""}
        outs: List[str] = []
        delivered = False
        failed: set = set()                    # names that never got a value
        broken = False
        for i, s in enumerate(steps):
            blk = self.reg.get(s.block)
            if blk is None or blk.call is None:
                continue
            used = {tok for v in s.params.values() if isinstance(v, str) for tok in re.findall(r"\{(\w+)\}", v)}
            if used & failed or (broken and (blk.effect == "act" or "last" in used)):
                if s.out:
                    failed.add(s.out)
                continue                       # what it needs is not there, or something before it went wrong: nothing is acted on
            params = {k: (_fill(v, vars_) if isinstance(v, str) else v) for k, v in s.params.items()}
            sst = st["step"].setdefault(s.block, {})
            try:
                facts = ctx.facts()
                why = blk.requires(ctx.rt, params) if blk.requires else None
                if why is None and facts.ask("may_run", blk.name)[0] in (False, "conflict"):      # "... -> not may_run(append_note)"
                    why = f"A rule of yours says I mustn't run {blk.name}."
                res = {"text": why, "ok": False} if why else blk.call(ctx, params, sst, now)
                if res.get("ok", True) and blk.verify:
                    why = blk.verify(ctx, params, res)
                    if why:
                        res = {"text": why, "ok": False}
                facts.tell("done" if res.get("ok", True) else "failed", blk.name, ttl=600.0)
            except Exception:
                logger.exception("A step failed: %s", s.block)
                res = {"text": "", "ok": False}
            if not res.get("ok", True):
                self.last.setdefault("failures", []).append(f"{blk.name}: {str(res.get('text', ''))[:160] or 'it did not work'}")
                if res.get("ask"):
                    self.last["ask"] = {"step": i, "out": s.out, "options": list(res["ask"])}
            elif blk.effect == "act":
                self.last["acted"] = True
            last = str(res.get("text", "") or "")
            vars_["last"] = last
            ok = bool(res.get("ok", True))
            broken = broken or not ok
            if s.out:
                if ok:
                    vars_[s.out] = last
                else:
                    failed.add(s.out)
            fed_on = ok and s.out and any("{" + s.out + "}" in str(v) for later in steps[i + 1:] for v in later.params.values())
            if blk.effect in ("act", "say"):
                ctx.obs.record("ash", "action", f"{s.block}: {last[:100]}" + ("" if res.get("ok", True) else " (failed)"), t=now)
            if blk.effect == "say":
                delivered = delivered or bool(res.get("ok", True))
            elif last and not fed_on:          # a file read in order to be searched is not read out as well
                outs.append(last)
        if deliver and outs and not delivered:
            ctx.say(" ".join(outs))                           # produced, but nothing said it: say it
        return outs, delivered

    # -- the end --------------------------------------------------------------------------------------------------------------------------------------------------
    def stop(self, rt, now: float, why: str = "asked") -> int:
        n = 0
        for t in self.active():
            plan = self._plan_of(t)
            if plan is None:
                t["status"] = "failed"
                continue
            self._finish(rt, t, plan, blocks.Ctx(rt, rt.obs, start=t["started"]), self._state.setdefault(t["id"], {"src": {}, "blk": {}, "rule": {}, "step": {}}), now, why)
            n += 1
        return n

    def _finish(self, rt, t, plan, ctx, st, now, why) -> None:
        t["status"], t["ended"] = "done", now
        if why == "back":
            ctx.say("Welcome back.")
        self._run_steps(ctx, plan.finally_steps, {"kind": "end", "what": f"The task ended ({why})", "t": now}, now, st, deliver=True)
        for key, (blk, params) in list(st["blk"].items()):
            if blk is not None and blk.close is not None:
                try:
                    blk.close(ctx, params, st["src"].get(key, {}), now)
                except Exception:
                    logger.exception("Closing a source failed: %s", blk.name)
        self._state.pop(t["id"], None)
        self.save()
