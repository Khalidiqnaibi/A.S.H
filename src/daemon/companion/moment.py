"""
src/daemon/companion/moment.py

ASH's state snapshot at one moment, in one object. Built once per tick or per line, read-only afterwards. 

    m = Moment.capture(rt, event, now)      every collector is guarded: one that fails leaves its layer empty and is named in m.not_available
    m.is_available("screen")                is that capability really there right now (from the sensor registry and privacy, not a constant)
    m.speak.ok / m.speak.why                may ASH volunteer anything now, and if not, the first reason
    m.view("gate")                          only the fields a consumer declared it needs (NEEDS below)

Layers: self_ (what ASH can do and is allowed to), body (the machine), scene (what is in front), person (the user), turn (the line), speak.
Persistent stores (claims, notes, the concept graph) are NOT copied in; knowledge_base.KnowledgeBase is the door to those.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict, replace
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

# sensor / actuator name -> the capability word frame.py uses
_CAP_OF = {"screenshot": "screen", "active_window": "screen", "browser_tabs": "screen", "camera": "camera", "input": "keyboard",
           "launch": "keyboard", "speak": "speaker", "microphone": "microphone", "clipboard": "clipboard", "shell": "shell"}
_PRIVATE = frozenset({"screen", "camera", "keyboard", "microphone", "clipboard"})      # lost while privacy mode is on
_BUSY_ACTIVITY = frozenset({"gaming", "call", "meeting", "presenting", "presentation"})


@dataclass(frozen=True)
class SelfLayer:
    capabilities: FrozenSet[str] = frozenset()
    privacy_mode: bool = False
    muted: bool = False
    focus_mode: bool = False
    kids_mode: bool = False
    just_started: bool = False
    degraded: Tuple[Tuple[str, str], ...] = ()        # (sensor, why it is not active), so "why can't you see?" has a true answer


@dataclass(frozen=True)
class BodyLayer:
    battery: Optional[float] = None
    plugged: Optional[bool] = None
    mem_percent: Optional[float] = None


@dataclass(frozen=True)
class SceneLayer:
    window: str = ""
    activity: str = ""                # what is in front now (occasion.now)
    activity_ctx: str = ""            # the short fixed list the social learner uses (occasion.context)
    events: Tuple[Tuple[float, str], ...] = ()


@dataclass(frozen=True)
class PersonLayer:
    idle_s: Optional[float] = None
    busy: float = 0.0                 # 0 away .. 1 typing
    tier: str = "normal"
    mood: Optional[float] = None
    engagement: Optional[float] = None


@dataclass(frozen=True)
class TurnLayer:
    text: str = ""
    source: str = ""
    kind: str = ""                    # percept kind: said_to_ash / side_talk / screen / presence / threshold / quiet / other
    meant: bool = False
    expects: str = "nothing"
    heard_conf: Optional[float] = None
    act: str = ""
    focus: str = ""
    needs: Tuple[str, ...] = ()
    not_available: Tuple[str, ...] = ()
    risky: bool = False
    held: Tuple[Tuple[str, Any], ...] = ()            # working memory: slot -> value, only the ones still fresh
    open_questions: Tuple[Any, ...] = ()


@dataclass(frozen=True)
class SpeakLayer:
    ok: bool = True
    why: str = ""                     # the first reason ASH must not volunteer anything now, "" when it may


@dataclass(frozen=True)
class Moment:
    at: float = 0.0
    self_: SelfLayer = field(default_factory=SelfLayer)
    body: BodyLayer = field(default_factory=BodyLayer)
    scene: SceneLayer = field(default_factory=SceneLayer)
    person: PersonLayer = field(default_factory=PersonLayer)
    turn: TurnLayer = field(default_factory=TurnLayer)
    speak: SpeakLayer = field(default_factory=SpeakLayer)
    not_available: Tuple[Tuple[str, str], ...] = ()         # (layer, error): what could not be read, never silently dropped

    def is_available(self, capability: str) -> bool:
        return capability in self.self_.capabilities

    def get(self, path: str, default: Any = None) -> Any:
        """m.get("person.idle_s"): one field by its dotted path."""
        cur: Any = self
        for part in path.split("."):
            part = "self_" if part == "self" else part
            if not hasattr(cur, part):
                return default
            cur = getattr(cur, part)
        return cur

    def view(self, consumer: str) -> Dict[str, Any]:
        """Only what `consumer` declared in NEEDS. An unknown consumer is an error: a part that reads state must say which."""
        return {p: self.get(p) for p in NEEDS[consumer]}

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["self"] = d.pop("self_")
        return d

    @classmethod
    def capture(cls, rt: Any, event: Any = None, now: Optional[float] = None, world: Any = None) -> "Moment":
        """`world` is the nudger.NudgeContext already read this tick (calendar, battery, memory), so that the machine is probed once."""
        now = float(now if now is not None else getattr(rt, "clock", lambda: 0.0)())
        not_available: List[Tuple[str, str]] = []
        if world is None:                                                # an event does not probe the machine: it takes the tick's read, if recent
            cached = getattr(rt, "_tick_nudge_context_cache", None)
            if cached is not None and 0.0 <= now - float(cached[0]) <= 90.0:
                world = cached[2]

        def layer(name, fn, default):
            try:
                return fn()
            except Exception as e:                                       # noqa: BLE001 -- named in .not_available, not swallowed
                not_available.append((name, f"{type(e).__name__}: {e}"))
                return default

        self_ = layer("self", lambda: _self_layer(rt, now), SelfLayer())
        body = layer("body", lambda: _body_layer(rt, world), BodyLayer())
        scene = layer("scene", lambda: _scene_layer(rt, world), SceneLayer())
        person = layer("person", lambda: _person_layer(rt, now), PersonLayer())
        turn = layer("turn", lambda: _turn_layer(rt, event, now, read=False), TurnLayer())
        speak = _speak(self_, scene)
        return cls(at=now, self_=self_, body=body, scene=scene, person=person, turn=turn, speak=speak, not_available=tuple(not_available))

    def refresh_turn(self, rt: Any, event: Any, now: float) -> "Moment":
        """The same moment with its turn layer read again, once the line has been comprehended (reading, frame) or rewritten (working memory).
        capture() only knows what the line itself says; the reading and the frame of the PREVIOUS line must never be mistaken for this one's."""
        try:
            return replace(self, turn=_turn_layer(rt, event, now, read=True))
        except Exception as e:                                           # noqa: BLE001
            return replace(self, not_available=self.not_available + (("turn", f"{type(e).__name__}: {e}"),))


def _self_layer(rt: Any, now: float) -> SelfLayer:
    privacy_mode = bool(getattr(getattr(rt, "privacy", None), "paused", False))             # PrivacyPolicy.paused
    caps = {"memory", "files", "web"}                                    # no sensor behind these: present while the stores are
    degraded: List[Tuple[str, str]] = []
    reg = getattr(rt, "periphery", None)
    for name, s in dict(getattr(reg, "sensors", {}) or {}).items():
        cap = _CAP_OF.get(name)
        if cap is None:
            continue
        if str(getattr(getattr(s, "state", ""), "value", getattr(s, "state", ""))) == "active":
            caps.add(cap)
        else:
            degraded.append((name, str(getattr(s, "unavailable_reason", "") or getattr(getattr(s, "state", ""), "value", "off"))))
    for name, a in dict(getattr(reg, "actuators", {}) or {}).items():
        cap = _CAP_OF.get(name)
        if cap is not None and str(getattr(getattr(a, "state", ""), "value", getattr(a, "state", ""))) == "active":
            caps.add(cap)
    if privacy_mode:
        caps -= _PRIVATE
    focus = getattr(rt, "focus", None)                                   # focus.Focus
    kids = getattr(rt, "kids", None)                                     # kids.KidsMode
    was_just_started = getattr(rt, "_just_started", None)                # one definition of "the first minutes after a start", in the runtime
    return SelfLayer(capabilities=frozenset(caps), privacy_mode=privacy_mode, muted=bool(getattr(getattr(rt, "gate", None), "muted", False)),
                     focus_mode=bool(focus is not None and focus.active(now)), kids_mode=bool(getattr(kids, "active", False)) if kids is not None else False,
                     just_started=bool(was_just_started()) if callable(was_just_started) else False, degraded=tuple(degraded))


def _body_layer(rt: Any, world: Any) -> BodyLayer:
    if world is None:
        return BodyLayer()
    b = getattr(world, "battery", None)
    return BodyLayer(battery=b[0] if b else None, plugged=b[1] if b else None, mem_percent=getattr(world, "mem_percent", None))


def _scene_layer(rt: Any, world: Any) -> SceneLayer:
    occ = getattr(rt, "occasion", None)
    return SceneLayer(window=str(getattr(rt, "_last_title", "") or ""), activity=str(occ.now() if occ is not None else ""),
                      activity_ctx=str(occ.context() if occ is not None else ""),
                      events=tuple(getattr(world, "events", ()) or ()) if world is not None else ())


def _person_layer(rt: Any, now: float) -> PersonLayer:
    us = getattr(rt, "_userstate", None)
    return PersonLayer(idle_s=getattr(rt, "_idle_now", None), busy=float(getattr(rt, "_user_busy", 0.0) or 0.0),
                       tier=str(us.tier(now=now)) if us is not None else "normal",
                       mood=getattr(us, "mood", None), engagement=getattr(us, "engagement", None))


def _turn_layer(rt: Any, ev: Any, now: float, read: bool) -> TurnLayer:
    """read=False: only what the event and its classification say. read=True: also the reading, the frame, working memory and the open questions."""
    if ev is None:
        return TurnLayer()
    meta = getattr(ev, "meta", None) or {}
    p = getattr(rt, "_classified_input", None)                           # classified_input.ClassifiedInput
    rd = getattr(rt, "_last_reading", None) if read else None
    fr = getattr(rt, "_frame", None) if read else None
    wm = getattr(rt, "_wm", None) if read else None
    oq = ()
    if read:
        try:
            from ..nlu import dialogue
            oq = tuple(dialogue.pending(rt, now))
        except Exception:
            oq = ()
    return TurnLayer(text=str(getattr(ev, "text", "") or ""), source=str(getattr(ev, "source", "") or ""), kind=str(getattr(p, "kind", "") or ""),
                     meant=bool(getattr(p, "meant", False)), expects=str(getattr(p, "expects", "nothing") or "nothing"),
                     heard_conf=meta.get("asr_conf"), act=str(getattr(rd, "act", "") or ""), focus=str(getattr(rd, "focus", "") or ""),
                     needs=tuple(getattr(fr, "needs", ()) or ()), not_available=tuple(getattr(fr, "missing", ()) or ()),                  # Frame.missing
                     risky=bool(getattr(fr, "risky", False)),
                     held=tuple(sorted((wm.snapshot(now) if wm is not None else {}).items())), open_questions=oq)


def _speak(s: SelfLayer, scene: SceneLayer) -> SpeakLayer:
    """The one answer to 'may ASH volunteer anything now?' (was jarvis.quiet_now, partly repeated in _nudger_step and after gate.decide)."""
    if s.privacy_mode:
        return SpeakLayer(False, "privacy mode on")
    if s.muted:
        return SpeakLayer(False, "muted")
    if s.focus_mode:
        return SpeakLayer(False, "focus mode on")
    if scene.activity in _BUSY_ACTIVITY:
        return SpeakLayer(False, f"busy: {scene.activity}")
    if s.just_started:
        return SpeakLayer(False, "just started")
    return SpeakLayer(True, "")


# What each consumer reads. A field nobody lists is dead; a field a consumer reads but does not list is a bug tst_moment.py finds.
NEEDS: Dict[str, Tuple[str, ...]] = {
    "gate": ("person.busy", "scene.activity_ctx", "speak.ok", "speak.why", "self.muted", "self.focus_mode", "self.just_started"),
    "frame": ("self.capabilities", "self.privacy_mode", "turn.kind"),
    "nudges": ("person.idle_s", "scene.activity", "scene.events", "body.battery", "body.plugged", "body.mem_percent", "speak.ok"),
    "narrator": ("self.capabilities", "self.degraded", "turn.held", "turn.focus", "person.tier", "person.mood", "scene.window"),
    "homeostasis": ("body.battery", "body.mem_percent", "person.busy", "person.mood", "scene.activity"),
    "executive": ("self.privacy_mode", "self.kids_mode", "turn.risky", "turn.needs", "turn.not_available", "turn.kind"),
}
