"""
src/daemon/runtime/routes.py

The registry of rule handlers, and the choice of which one hears a line first.

ROUTES is in priority order; a Route names a method of AmbientRuntime taking (ev, now) and the guards that must hold.
Order still matters: several handlers answer a question ASH has just asked, or rewrite the line for a later one.

With a sentence encoder, the routes that have SEEDS can be picked by meaning (classify):
  single    one route scores over the threshold: it is offered the line first.
  multiple  several do, close together: they are offered it in score order (the first to take the line ends it: close scores mean "unsure which", not "two requests").
            Two requests in one line are told apart by their CLAUSES ("what's the weather and open Spotify"): when every clause is a request of its own -- a read-only route
            picked by meaning, or something pipeline.py has a stage for -- the line runs as one pipe (rt._run_route_pipe).
  none      priority order, as without an encoder.
A picked route that declines costs nothing: the rest follow in priority order, and no route is asked twice.
HARD_PINNED (kids mode, the handlers that answer a question ASH just asked, dictation, "then" lines, forgetting, privacy and mic commands) always goes first. The other routes that used to
sit before PINNED_UNTIL are ordinary now: logged, scored, vetoed and tuned like the rest (route_tuner.py), and offered after the classifier has had its say, in their old order.
Without an encoder (or with route_classify off) the whole old order stands.

Every line the classifier looked at is written to DecisionLog (state/routes.jsonl): what each seeded route scored, what was picked, and which route in fact
took the line. `python -m src.daemon.runtime.routes_report state/routes.jsonl` turns that into precision and recall at each threshold, so route_accept and
route_band are set from lines, not guessed.

What a rule catches teaches the classifier, as _honest_request teaches its chooser: a seeded route that takes a line, by whatever path, keeps the line as an
example of itself; a line the classifier sent to a route that declined, and that another route then took, is kept as an ordinary line (NONE).
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from ..nlu.chooser import NONE

logger = logging.getLogger("ash.daemon.runtime.routes")


def _meta(ev) -> dict:
    return getattr(ev, "meta", None) or {}


# Guards: (runtime, event, guest, loose) -> may this route see the line?
def NOT_LOOSE(rt, ev, guest, loose): return not loose
def NOT_GUEST(rt, ev, guest, loose): return not guest
def IS_GUEST(rt, ev, guest, loose): return guest
def HAS_CONTEXT(rt, ev, guest, loose): return rt.context is not None
def HAS_PLAY(rt, ev, guest, loose): return rt.play is not None
def CORRECTIONS_ON(rt, ev, guest, loose): return rt.cfg.corrections
def NOT_LOOSE_OR_MEANING(rt, ev, guest, loose): return not loose or _meta(ev).get("read_as") == "meaning"
def FROM_MIC(rt, ev, guest, loose): return str(getattr(ev, "source", "") or "").lower() == "microphone"
def TRAILS_OFF(rt, ev, guest, loose): return str(getattr(ev, "text", "") or "").strip().endswith(("...", "\u2026"))
def USER_SOURCE(rt, ev, guest, loose): return rt._user_source(ev)


@dataclass(frozen=True)
class Route:
    name: str
    guards: Tuple[Callable, ...] = ()

    def __init__(self, name: str, *guards: Callable):
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "guards", guards)

    def offer(self, rt, ev, now: float, guest: bool, loose: bool) -> bool:
        if not all(g(rt, ev, guest, loose) for g in self.guards):
            return False
        return bool(getattr(rt, self.name)(ev, now))       # looked up now: a held-back or faked handler counts


ROUTES: Tuple[Route, ...] = (
    Route("_kids_request"),
    Route("_ustate_heard", NOT_GUEST, NOT_LOOSE, USER_SOURCE),
    Route("_which_part_request", NOT_GUEST, NOT_LOOSE, USER_SOURCE),
    Route("_remember_about_request", NOT_GUEST, NOT_LOOSE, USER_SOURCE),
    Route("_how_sure_request", NOT_GUEST, NOT_LOOSE, USER_SOURCE),
    Route("_where_was_i_request", NOT_GUEST, NOT_LOOSE, USER_SOURCE),
    Route("_brain_scan_request", NOT_GUEST, NOT_LOOSE, USER_SOURCE),
    Route("_compose_reply_step", NOT_GUEST),                  # the yes or no to a plan just read back (compose/)
    Route("_reexplain_reply_step", NOT_GUEST),                # the answer to "when should I use X?", while that question is open (route_tuner.reexplain_reply)
    Route("_resolve_step"),                                  # then the line is rewritten against working memory (what is left of the old inline block)
    Route("_dictation_step"),
    Route("_reason_request", NOT_GUEST, NOT_LOOSE, USER_SOURCE),
    Route("_method_request"),
    Route("_language_request"),
    Route("_tem_request", NOT_LOOSE),
    Route("_thinking_request"),
    Route("_forget_span_request"),
    Route("_im_back_request"),
    Route("_humor_request"),
    Route("_trigger_request"),
    Route("_unsure_request"),
    Route("_latency_request"),
    Route("_ledger_request"),
    Route("_known_issues_request"),
    Route("_world_time_request"),
    Route("_calibration_request"),
    Route("_decisions_request"),
    Route("_how_good_request"),
    Route("_selfreport_request"),
    Route("_corrections_request"),
    Route("_say_again_request"),
    Route("_show_self_request"),
    Route("_compound_request"),
    Route("_dangling_request", FROM_MIC, TRAILS_OFF),
    Route("_constraints_request", NOT_LOOSE),
    Route("_projects_request", NOT_LOOSE),
    Route("_recommend_request", NOT_LOOSE),
    Route("_suggest_request", NOT_LOOSE),                       # what to add to ASH / the next step toward a goal (recommender/): local evidence, no network
    Route("_jarvis_request", NOT_LOOSE),
    Route("_videonotes_request", NOT_LOOSE),
    Route("_maker_request", NOT_LOOSE),
    Route("_lexicon_request", NOT_LOOSE),
    Route("_wish_request", NOT_LOOSE),
    Route("_study_request", NOT_LOOSE),
    Route("_logic_request", NOT_LOOSE),
    Route("_told_you_request"),
    Route("_ideas_request"),
    Route("_memdesk_request", NOT_LOOSE),
    Route("_manualdesk_request", NOT_LOOSE),
    Route("_planning_request", NOT_LOOSE),
    Route("_learned_request", NOT_LOOSE),
    Route("_kept_request", NOT_LOOSE),
    Route("_macro_request", NOT_LOOSE),                         # record / run / stop macros; icons and scroll areas of the page in front (devices/macros.py, uilabels.py)
    Route("_voice_command"),
    Route("_summons_request", NOT_LOOSE),
    Route("_devicehelp_request"),
    Route("_skill_request"),
    Route("_speed_request"),
    Route("_life_request"),
    Route("_selfcare_request"),
    Route("_doing_request"),
    Route("_presence_request"),
    Route("_recall_request"),
    Route("_pocket_request"),
    Route("_dial_request"),
    Route("_pipeline_request"),
    Route("_proposals_request"),
    Route("_hygiene_request"),
    Route("_learn_request"),
    Route("_teach_request"),
    Route("_samsung_request"),
    Route("_filesearch_request"),
    Route("_screen_question"),
    Route("_look_request"),
    Route("_selfknow_request"),
    Route("_should_have_been_request"),
    Route("_doctor_request"),
    Route("_listfolder_request"),
    Route("_remote_request", NOT_LOOSE),
    Route("_followup_request"),
    Route("_dryrun_request"),
    Route("_selftest_request"),
    Route("_know_about_request"),
    Route("_insult_request"),
    Route("_capability_request"),
    Route("_about_my_code_request"),
    Route("_context_step", NOT_LOOSE, HAS_CONTEXT),
    Route("_play_step", NOT_LOOSE, HAS_PLAY),
    Route("_ask_followthrough"),
    Route("_ctlmore_request"),
    Route("_study_request", NOT_LOOSE),
    Route("_backchannel_request", NOT_LOOSE),
    Route("_asks_request", NOT_LOOSE),
    Route("_redo_request", NOT_LOOSE),
    Route("_word_request", NOT_LOOSE),
    Route("_misheard_request", NOT_LOOSE),
    Route("_usage_request", NOT_LOOSE),
    Route("_away_request", NOT_LOOSE),
    Route("_digest_request", NOT_LOOSE),
    Route("_graph_request"),
    Route("_sent_request"),
    Route("_read_aloud_request", NOT_LOOSE),
    Route("_working_request", NOT_LOOSE),
    Route("_dwell_request", NOT_LOOSE),
    Route("_clock_request", NOT_LOOSE),
    Route("_bare_stop_request", NOT_LOOSE),
    Route("_role_statement", NOT_LOOSE),
    Route("_wonder_reply_step"),
    Route("_guest_action_step", IS_GUEST),
    Route("_focus_request"),
    Route("_browsing_request"),
    Route("_ux_request"),
    Route("_forget_request", NOT_LOOSE),
    Route("_correct_request", NOT_LOOSE),
    Route("_provenance_request", NOT_LOOSE),
    Route("_remember_request", NOT_LOOSE),
    Route("_learn_alias", NOT_LOOSE),
    Route("_old_name_request", NOT_LOOSE),
    Route("_about_me_request", NOT_LOOSE),
    Route("_who_request", NOT_LOOSE),
    Route("_selfmodel_request", NOT_LOOSE_OR_MEANING),
    Route("_identity_request", NOT_LOOSE),
    Route("_relations_request", NOT_LOOSE),
    Route("_who_is_request", NOT_LOOSE),
    Route("_user_mood_request", NOT_LOOSE),
    Route("_feelings_request", NOT_LOOSE),
    Route("_fun_request", NOT_LOOSE),
    Route("_notes_request"),
    Route("_watching_request"),
    Route("_playing_request"),
    Route("_taste_request", NOT_LOOSE),
    Route("_explain_request"),
    Route("_correction_step", NOT_LOOSE, CORRECTIONS_ON),
    Route("_briefing_request"),
    Route("_task_request"),
    Route("_watch_request"),
    Route("_storage_request"),
    Route("_arrival_request"),
    Route("_clipboard_request"),
    Route("_reminder_request"),
    Route("_booth_request"),
    Route("_media_request"),
    Route("_shortcut_request"),
    Route("_control_request"),
    Route("_pcdoctor_request"),
    Route("_hud_request"),
    Route("_phone_request"),
    Route("_guard_request"),
    Route("_compose_request", NOT_LOOSE, NOT_GUEST),          # a task built from what ASH already does (compose/): watch for something until a time, and report from what was recorded
    Route("_tab_request"),
    Route("_ask_gemini_request"),
    Route("_desktop_request"),
    Route("_inventory_request"),
    Route("_scene_request"),
    Route("_persona_request"),
    Route("_ritual_request"),
    Route("_smarthome_request"),
    Route("_timetable_request"),
    Route("_research_request", NOT_LOOSE),
    Route("_calendar_request"),
    Route("_weather_request"),
    Route("_drafts_request"),
    Route("_email_request"),
    Route("_weekly_request"),
    Route("_crash_request"),
    Route("_define_request", NOT_LOOSE),
    Route("_facts_request", NOT_LOOSE),
    Route("_dispute_request", NOT_LOOSE),
    Route("_saved_request", NOT_LOOSE),
    Route("_free_moment_request", NOT_LOOSE),
    Route("_filemake_request", NOT_LOOSE),
    Route("_machine_request"),
    Route("_search_request", NOT_LOOSE),
    Route("_honest_request", NOT_LOOSE),
    Route("_cheer_request", NOT_LOOSE),
    Route("_care_step"),
    Route("_moment_reply_step"),
    Route("_builder_request", NOT_LOOSE),
    Route("_courtesy_request", NOT_LOOSE),
    Route("_dangling_request", NOT_LOOSE),
    Route("_statement_request", NOT_LOOSE),
    Route("_skill_analogy_request", NOT_LOOSE),
    Route("_go_ahead_request", NOT_LOOSE),
)

PINNED_UNTIL = "_voice_command"

# What must keep its place before any line is classified: modes that hold or rewrite lines, replies to a question ASH asked (a yes or a no), anything that forgets, and the privacy and
# microphone commands. Everything else that sits before PINNED_UNTIL in ROUTES is ordinary (see _FIRST and _REST below).
HARD_PINNED = frozenset({"_kids_request", "_ustate_heard", "_resolve_step", "_dictation_step", "_tem_request", "_forget_span_request", "_im_back_request", "_say_again_request",
                         "_compound_request", "_dangling_request", "_recommend_request", "_study_request", "_memdesk_request", "_planning_request", "_kept_request", "_voice_command", "_reexplain_reply_step", "_compose_reply_step"})

# Example lines for the routes that may be picked by meaning. To make another route pickable, add its examples here.
SEEDS: Dict[str, List[str]] = {
    "_weather_request": ["what's the weather", "will it rain tomorrow", "is it cold outside", "do I need a jacket today", "what's the forecast for the weekend"],
    "_calendar_request": ["what's on my calendar", "do I have any meetings today", "when is my next appointment", "am I free on friday", "what events are coming up"],
    "_email_request": ["any new email", "who emailed me", "check my inbox", "how many unread messages do I have", "did I get any mail"],
    "_timetable_request": ["when is my next class", "what lectures do I have today", "show my timetable", "do I have class tomorrow", "what time is my lab"],
    "_reminder_request": ["remind me to call mom at six", "set a timer for ten minutes", "wake me up at seven", "what reminders do I have", "cancel the alarm"],
    "_media_request": ["pause the music", "next song", "turn the volume up", "resume playback", "skip this track"],
    "_clipboard_request": ["read my clipboard", "what did I copy", "summarize what's on the clipboard", "copy that to the clipboard"],
    "_pcdoctor_request": ["why is my computer slow", "what's using my memory", "how much ram is free", "what is eating the cpu"],
    "_weekly_request": ["give me the weekly review", "how was my week", "what did I do this week"],
    "_smarthome_request": ["turn on the living room lights", "switch off the fan", "set the thermostat to twenty two", "is the bedroom light on"],
}

# Only these only read, so several of them may be run from one line.
SPLITTABLE = frozenset({"_weather_request", "_calendar_request", "_email_request", "_timetable_request",
                        "_pcdoctor_request", "_weekly_request"})

_CLAUSES = re.compile(r"\s*[,;]?\s+(?:and\s+(?:also\s+|then\s+)?|also\s+|then\s+|plus\s+)", re.I)

_BY_NAME = {r.name: r for r in ROUTES}
_HEAD = 1 + next(i for i, r in enumerate(ROUTES) if r.name == PINNED_UNTIL)
_FIRST = tuple(r for r in ROUTES[:_HEAD] if r.name in HARD_PINNED)       # offered before a line is classified
_REST = tuple(r for r in ROUTES if r not in _FIRST)                       # offered after it, in the old order


def decide(scores: Dict[str, float], accept: float, band: float, per_route: Optional[Dict[str, float]] = None) -> List[str]:
    """The routes that fit, best first: none, one, or several within `band` of the best. `per_route` holds a stricter or looser bar for a route than `accept` (route_tuner.py)."""
    floor = scores.get(NONE, 0.0)
    bar = per_route or {}
    fit = sorted(((s, k) for k, s in scores.items() if k != NONE and s >= bar.get(k, accept) and s > floor), reverse=True)
    return [k for s, k in fit if fit[0][0] - s <= band]


def _scores(rt, text: str) -> Optional[Dict[str, float]]:
    """What the routes chooser scores the line for every seeded route (and for NONE, the ordinary-line floor); None when there is no chooser."""
    from . import route_tuner as tuner
    ch = rt.chooser("routes", tuner.effective_seeds(rt), accept=rt.cfg.route_accept, margin=0.0)
    if ch is None:
        return None
    scores = dict(ch.classify(text).scores)
    for gone in tuner.disabled(rt):                 # a route the tuner stopped picking by meaning (its rule still runs, in priority order)
        scores.pop(gone, None)
    return scores


def classify(rt, text: str) -> List[str]:
    from . import route_tuner as tuner
    scores = _scores(rt, text)
    return decide(scores, rt.cfg.route_accept, rt.cfg.route_band, tuner.accept_map(rt)) if scores is not None else []


def split(rt, text: str) -> List[str]:
    """The clauses of a line that may ask for several things (2 to 4). Whether each one is a request of its own is for rt._run_route_pipe to decide: a clause is one when a read-only route
    (by meaning) or a pipeline stage owns it; "remind me to call mom and buy milk" is not, and goes on whole."""
    parts = [p.strip(" .,;!?") for p in _CLAUSES.split(text) if p and p.strip(" .,;!?")]
    return parts if 2 <= len(parts) <= 4 else []


class DecisionLog:
    """What the classifier decided for each line, and what happened: kept in memory (the last `recent`) and appended to `path` as one json line each."""

    def __init__(self, path: Optional[str] = None, recent: int = 300):
        self.path = path
        self.recent: Deque[Dict[str, Any]] = deque(maxlen=recent)
        self._lock = threading.Lock()

    def add(self, entry: Dict[str, Any]) -> None:
        self.recent.append(entry)
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with self._lock, open(self.path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass


def _decision_log(rt) -> DecisionLog:
    log = rt.__dict__.get("_route_log")
    if log is None:
        log = rt.__dict__["_route_log"] = DecisionLog(getattr(rt.cfg, "route_log_path", None))
    return log


def _teach(rt, text: str, taker: str, declined: List[str], guest: bool, loose: bool) -> None:
    """What a rule caught teaches the classifier. A seeded route that took the line keeps it as its own; a line sent to a route that declined, and then taken by
    another, is an ordinary line to the classifier. A line read loosely (cleaned, spelled right, matched to the nearest command) or said by a guest is not kept."""
    if not taker or not text or guest or loose:
        return
    try:
        from . import route_tuner as tuner
        seeds = tuner.effective_seeds(rt)
        label = taker if (taker in seeds and taker != NONE) else (NONE if declined else None)
        if label is None:
            return
        ch = rt.chooser("routes", seeds, accept=rt.cfg.route_accept, margin=0.0)
        if ch is not None:
            ch.learn(text, label)
    except Exception:
        logger.debug("route teach failed", exc_info=True)


def _finish(rt, text: str, scores: Optional[Dict[str, float]], picked: List[str], declined: List[str], taker: str, via: str, guest: bool, loose: bool) -> None:
    """Write down what happened to a line the classifier looked at, and let it learn from the outcome."""
    try:
        top = sorted(((k, v) for k, v in (scores or {}).items() if k != NONE), key=lambda kv: -kv[1])[:4]
        row = {"ts": round(time.time(), 1), "text": text, "via": via, "picked": picked, "declined": declined, "taker": taker,
               "scores": {**{k: round(float(v), 3) for k, v in top}, "none": round(float((scores or {}).get(NONE, 0.0)), 3)}}
        parts = rt.__dict__.pop("_multi_parts", None)             # a line with several requests: what each clause was, and which route or stage took it
        if parts:
            row["parts"] = parts
        _decision_log(rt).add(row)
    except Exception:
        logger.debug("route log failed", exc_info=True)
    _teach(rt, text, taker, declined, guest, loose)
    rt.__dict__["_route_last"] = (taker, text, time.time())      # what a "no, that's wrong" right after it is about (route_tuner.note_followup)
    try:
        from . import route_tuner as tuner
        tuner.on_row(rt)
    except Exception:
        logger.debug("route tuner trigger failed", exc_info=True)


def _offer(rt, r: Route, ev, now: float, guest: bool, loose: bool, text: str) -> bool:
    """Offer the line to one route -- unless the tuner has learned that lines like this one are not its (route_tuner.vetoed)."""
    try:
        from . import route_tuner as tuner
        if tuner.vetoed(rt, r.name, text):
            return False
    except Exception:
        logger.debug("veto check failed", exc_info=True)
    return r.offer(rt, ev, now, guest, loose)


def dispatch(rt, ev, now: float) -> bool:
    guest, loose = bool(_meta(ev).get("guest")), bool(_meta(ev).get("read_as"))
    try:
        from . import route_tuner as tuner
        tuner.note_followup(rt, str(getattr(ev, "text", "") or "").strip(), time.time())
    except Exception:
        logger.debug("follow-up check failed", exc_info=True)
    can_classify = bool(rt.cfg.route_classify and rt.cfg.chooser_embed is not None)
    first, rest = (_FIRST, _REST) if can_classify else (ROUTES[:_HEAD], ROUTES[_HEAD:])      # no encoder: the whole old order
    for r in first:
        if r.offer(rt, ev, now, guest, loose):
            rt.__dict__["_route_last"] = None                      # these routes hold what is private or modal: a "no" after them is about nothing the tuner may change
            return True
    tried: set = set()
    declined: List[str] = []
    text = str(getattr(ev, "text", "") or "").strip()
    classifying = bool(can_classify and text and rt._user_source(ev))
    scores: Optional[Dict[str, float]] = None
    picked: List[str] = []
    if classifying:
        try:
            if not guest and not _meta(ev).get("compound") and rt._meant_for_ash(ev):
                parts = split(rt, text)
                if parts and rt._run_route_pipe(ev, now, parts):
                    _finish(rt, text, None, [], [], "(parts)", "split", guest, loose)
                    return True
            scores = _scores(rt, text)
            from . import route_tuner as tuner
            picked = decide(scores, rt.cfg.route_accept, rt.cfg.route_band, tuner.accept_map(rt)) if scores is not None else []
        except Exception:
            logger.exception("Route classification failed; using priority order")
        for name in picked:
            tried.add(name)
            if _offer(rt, _BY_NAME[name], ev, now, guest, loose, text):
                _finish(rt, text, scores, picked, declined, name, "picked", guest, loose)
                return True
            declined.append(name)
    taker = next((r.name for r in rest if r.name not in tried and _offer(rt, r, ev, now, guest, loose, text)), "")
    if classifying:
        _finish(rt, text, scores, picked, declined, taker, "priority", guest, loose)
    elif taker:
        rt.__dict__["_route_last"] = (taker, text, time.time())
    return bool(taker)


# Wrappers around what used to be inline code in the chain. A wrapper that is not a feature of its own is left out of handler_names(); one that hides a real feature
# stands for it there (the manual and the coverage check list features, not wrappers).
_WRAPPERS = frozenset({"_resolve_step", "_care_step", "_moment_reply_step", "_reexplain_reply_step", "_compose_reply_step"})
_FEATURE_OF_WRAPPER = {"_dictation_step": "_control_request", "_wonder_reply_step": "_wonder_hear", "_guest_action_step": "_guest_action"}


def handler_names() -> List[str]:
    """The feature handlers in priority order (for the manual, the coverage check and the code description)."""
    return list(dict.fromkeys(_FEATURE_OF_WRAPPER.get(r.name, r.name) for r in ROUTES if r.name not in _WRAPPERS))
