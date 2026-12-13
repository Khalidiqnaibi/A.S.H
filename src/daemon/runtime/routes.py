"""
src/daemon/runtime/routes.py

The registry of rule handlers, and the choice of which one hears a line first.

ROUTES is in priority order; a Route names a method of AmbientRuntime taking (ev, now) and the guards that must hold.
Order still matters: several handlers answer a question ASH has just asked, or rewrite the line for a later one.

With a sentence encoder, the routes that have SEEDS can be picked by meaning (classify):
  single    one route scores over the threshold: it is offered the line first.
  multiple  several do, close together: they are offered it in score order. When the line has separate clauses, each
            a different read-only route ("what's the weather and do I have new email"), every clause is run.
  none      priority order, as without an encoder.
A picked route that declines costs nothing: the rest follow in priority order, and no route is asked twice.
Everything up to PINNED_UNTIL (kids mode, pending replies, privacy and mic commands) always goes first.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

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
    Route("_resolve_step"),
    Route("_dictation_step"),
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


def decide(scores: Dict[str, float], accept: float, band: float) -> List[str]:
    """The routes that fit, best first: none, one, or several within `band` of the best."""
    floor = scores.get(NONE, 0.0)
    fit = sorted(((s, k) for k, s in scores.items() if k != NONE and s >= accept and s > floor), reverse=True)
    return [k for s, k in fit if fit[0][0] - s <= band]


def classify(rt, text: str) -> List[str]:
    from ..nlu.meaning import NONE as ORDINARY
    ch = rt.chooser("routes", {**SEEDS, NONE: list(ORDINARY)}, accept=rt.cfg.route_accept, margin=0.0)
    if ch is None:
        return []
    return decide(ch.classify(text).scores, rt.cfg.route_accept, rt.cfg.route_band)


def split(rt, text: str) -> List[str]:
    """The clauses of a line that asks for several different things, or [] when it is one request."""
    parts = [p.strip(" .,;!?") for p in _CLAUSES.split(text) if p and p.strip(" .,;!?")]
    if not 2 <= len(parts) <= 3:
        return []
    picked = [classify(rt, p) for p in parts]
    names = [c[0] for c in picked if len(c) == 1 and c[0] in SPLITTABLE]
    return parts if len(names) == len(parts) == len(set(names)) else []


def dispatch(rt, ev, now: float) -> bool:
    guest, loose = bool(_meta(ev).get("guest")), bool(_meta(ev).get("read_as"))
    for r in ROUTES[:_HEAD]:
        if r.offer(rt, ev, now, guest, loose):
            return True
    tried = set()
    text = str(getattr(ev, "text", "") or "").strip()
    if rt.cfg.route_classify and rt.cfg.chooser_embed is not None and text and rt._user_source(ev):
        picked: List[str] = []
        try:
            if not guest and not _meta(ev).get("compound") and rt._meant_for_ash(ev):
                parts = split(rt, text)
                if parts and rt._run_parts(ev, now, parts):
                    return True
            picked = classify(rt, text)
        except Exception:
            logger.exception("Route classification failed; using priority order")
        for name in picked:
            tried.add(name)
            if _BY_NAME[name].offer(rt, ev, now, guest, loose):
                return True
    return any(r.name not in tried and r.offer(rt, ev, now, guest, loose) for r in ROUTES[_HEAD:])


# Wrappers around what used to be inline code in the chain: not features of their own.
_WRAPPERS = frozenset({"_resolve_step", "_dictation_step", "_wonder_reply_step", "_care_step", "_moment_reply_step", "_guest_action_step"})


def handler_names() -> List[str]:
    """The feature handlers in priority order (for the manual, the coverage check and the code description)."""
    return list(dict.fromkeys("_control_request" if r.name == "_dictation_step" else r.name
                              for r in ROUTES if r.name not in _WRAPPERS or r.name == "_dictation_step"))
