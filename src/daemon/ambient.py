"""
src/daemon/ambient.py

The always-on loop.

One thread, one queue, one clock. Sensors are polled on their own intervals
from a single scheduler rather than each running its own thread, because a
24h process with fifteen independent timer threads is a process whose failure
modes you cannot reason about. The two exceptions are sensors that are
inherently push-driven -- the microphone runs its own capture thread and
hands complete utterances to the queue -- and even those are *drained* by the
main loop, so ordering and backpressure stay in one place.

Per tick:

    1. Poll every sensor that is due and not privacy-paused.
    2. Journal each event (redacted, TTL-bounded).
    3. Ask the attention gate: IGNORE / OBSERVE / RESPOND.
    4. OBSERVE  -> brain.observe(). Sub-millisecond. No LLM.
       RESPOND -> brain.think() with ambient context, then deliver.
    5. Housekeeping: watchdog, idle detection, sleep phase.

Backpressure
------------
The queue is bounded. If sensors outpace processing -- which happens when the
LLM is mid-response and a burst of events arrives -- the loop drops the
*lowest-salience* events rather than the oldest. Losing forty window switches
to keep one spoken sentence is the correct trade, and a plain ring buffer
would make the opposite one.

Delivery
--------
`response_sink` is how ASH speaks. Default is a logger; the service wires it
to notification + TTS. Keeping it injectable means the same runtime drives a
headless box, a desktop with a tray icon, or a test harness with no side
effects at all.
"""

from __future__ import annotations

import logging
import json
import os
import tempfile
import re
import queue
import sys
import threading
import types
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from src.senses import address
from src.senses.base import Modality, SensorEvent, State
from .companion.attention import AttentionGate, Disposition
from .memory.journal import Journal
from .privacy import PrivacyPolicy
from .activity import ActivityConfig, ActivityMemory
from .agenda.occasion import Occasion
from .devices.gamemode import GameMode, GameModeConfig
from .memory.taste import Taste, TasteConfig
from .agenda.followups import FollowUpActivity, FollowUps, FollowUpsConfig
from .companion.freemoment import FreeMoments, ProviderActivity, default_moments, mood_of
from .agenda.lookup import Lookup, LookupConfig
from .agenda.routines import Routines, RoutinesConfig
from .agenda.briefing import BriefingConfig, Briefings, asked_for_briefing
from .agenda.watch import WatchConfig, Watcher
from .devices.desktop import Desktop, DesktopConfig, _norm as _desktop_norm
from .agenda.research import Research, ResearchActivity, ResearchConfig
from .selfaware.explain import asked_why, asks_source, explain, source_reply
from .memory import knowledge_base as _wm, remember as remembering
from .agenda.calendar_ics import Calendar, CalendarConfig
from .devices.smarthome import SmartHome, SmartHomeConfig
from .agenda.samsungnotes import SamsungNotes
from .agenda.timetable import Timetable
from .voice.voiceid import VoiceID, VoiceIDConfig
from .voice import voiceid as voiceid_mod
from .agenda.reminders import Reminders
from .companion.play import Bored, DailyTrivia, IdleRiddle, Play, Story
from .devices.media import Media, MediaConfig
from .devices.control import Control, ControlConfig
from .devices.inventory import Inventory
from .devices.apps import Registry
from .companion import digest as digest_mod
from .agenda import net as net_mod
from .vision import watching as watching_mod
from .memory import knowing as knowing_mod
from .memory.graphstore import GraphStore
from .agenda.jobs import Jobs, asks_status as jobs_status, asks_stop as jobs_stop
from .companion.remarks import RemarkLog
from .voice.speech import SpeechControl, wants_brief, wants_cancel, wants_short, wants_stop, wants_shutup, collapse_repeats
from .agenda.tasks import Tasks
from .voice import honest, voicectl
from .devices import filemake
from .voice import quiet as quiet_mod
from .agenda.scenes import Scenes
from .agenda.arrival import Arrivals
from .devices import clipboard as clipboard_mod
from .devices import browsing as browsing_mod
from .vision import looking as looking_mod
from .companion import uxreport
from .selfaware import modelpick
from . import repair as repair_mod
from .voice import personas, rituals
from .runtime import routes
from .voice.repeat import RepeatGuard
from .nlu.context import Context
from .agenda.focus import Focus
from .agenda.weather import Weather, WeatherConfig
from .agenda.inbox import Inbox, InboxConfig
from .agenda.weekly import Weekly
from .selfaware.crashwatch import CrashWatch
from .agenda.facts import Facts, FactsConfig
from .companion.cheer import Celebrate, Cheer
from .companion.care import Care
from .companion.storybook import StoryBook
from .memory.forget import UndoStack, entity_ids, forget_subject, restorer, snapshot, wants_forget, wants_undo
from src.brain.corrections import default as _corrections, read_correction
from .memory.wondering import Environment, Knowledge, Wonderer, WonderingConfig
from .companion.social import FlowDetector, ReactionTracker, SocialLearner, compose_check_in, is_generic_checkin, where_phrase


# Said out loud, to someone who asked a real question, so: what is wrong and
# nothing else. No apology (it is not ASH's fault and saying sorry twice for
# the same outage is worse than the outage) and no jargon dressed up as one.


from .runtime.rt_answers import AnswersMixin
from .runtime.rt_compose import ComposeMixin
from .runtime.rt_suggest import SuggestMixin
from .runtime.rt_device import DeviceMixin
from .runtime.rt_learning import LearningMixin
from .runtime.rt_lines import LinesMixin
from .runtime.rt_memory import MemoryMixin
from .runtime.rt_planning import PlanningMixin
from .runtime.rt_speech import SpeechMixin
from .runtime.rt_vision import VisionMixin
from .runtime.rt_common import NO_MODEL_TEXT, REPHRASED, _ADVICE, _Cues, _ON_THIS_PC, _STORAGE, _WAIT_FILLERS, _as_you, _similar, clip_reply, is_failure_text

logger = logging.getLogger("ash.daemon.ambient")


@dataclass
class AmbientConfig:
    tick_seconds: float = 1.0
    queue_limit: int = 256
    sleep_after_idle_s: float = 25 * 60
    nap_after_idle_s: float = 10 * 60            # a light consolidation after this long quiet ...
    nap_min_interval_s: float = 45 * 60          # ... at most this often
    sleep_min_interval_s: float = 60 * 60
    # The brain's own consolidation (replay, pruning) is a night's work: once
    # in this long, however often the machine goes quiet.
    think_cue_s: float = 4.0          # a model answer slower than this gets a short "hmm" first; 0 = never
    sleep_brain_gap_s: float = 6 * 60 * 60
    observe_repeat_s: float = 20.0       # the same observation again within this is not re-processed
    # Longer than the model is allowed to take. At 120 this fired "ambient loop
    # unhealthy -- restarting" a dozen times in a morning, every time the
    # brain was simply inside a 60-100s generation on a CPU-bound model; the
    # restart could not do anything (the old thread was still running) and
    # the log filled with errors about a loop that was working.
    watchdog_stall_s: float = 360.0
    context_window_s: float = 1800.0
    max_response_chars: int = 600
    follow_plans: bool = True        # carry on a multi-step plan between ticks
    learn_social: bool = True        # learn from how volunteered remarks land
    flow_offers: bool = True         # offer a chat in free moments, help when stuck
    social_path: Optional[str] = None    # where the learned record lives (None: in memory)
    reaction_window_s: float = 120.0     # how long to wait for a reaction to a remark
    no_reply_notice_s: float = 600.0     # how often to say the model is down, at most
    # Say the free-moment check-in with the language model, rather than from
    # the facts. Off: it was a ~60s CPU generation that froze the whole
    # ambient loop (the watchdog restarted it at 13:16, 13:37 and 13:57 --
    # exactly the three check-ins that day) to produce lines like "Just
    # finished a bit of work in Opera, if you needed me." The composed ones
    # are specific, vary, and cost nothing.
    check_in_with_model: bool = False
    # How long a stretch of continuous activity has to be before a pause after
    # it is worth remarking on. It was 120s, which made "about 2 minutes of
    # work" a thing ASH said aloud four times in an hour and a half -- two
    # minutes in a chat window, two minutes of a song. Ten minutes is a stretch
    # of work. (A watchdog restart is not one of the costs; the check-in is
    # composed now, with no model call to stall the loop.)
    flow_min_burst_s: float = 600.0
    # Wondering: notice what is not known and ask, at a good moment. Off here
    # so a bare AmbientRuntime behaves as it always did; the daemon turns it
    # on from daemon.json ("wondering").
    wonder: bool = False
    wonder_cfg: Optional[Dict[str, Any]] = None
    wonder_path: Optional[str] = None        # state/wonder/wonders.json
    knowledge_path: Optional[str] = None     # state/wonder/knowledge.json
    # Look a term up (memory, files, the web) before asking what it means,
    # and ask to confirm the guess (lookup.py). Settings under
    # wondering.lookup. Off on a bare runtime; the daemon turns it on.
    lookup: bool = False
    # Being corrected: "no, I meant ..." right after a reply that used a tool
    # is answered as what was meant, and remembered so the router reads it
    # that way next time (src/brain/corrections.py).
    corrections: bool = True
    correction_window_s: float = 120.0
    correction_late_s: float = 1800.0    # "not what I had in mind", while that answer is still the last
    # Free moments: choose among gap closure, a joke, a mood check, a note on
    # how ASH is running... Needs wonder for the first. Off on a bare runtime.
    moments: bool = False
    moments_cfg: Optional[Dict[str, Any]] = None
    # Activity memory: what the user does, kept like a conversation, with the
    # parts that connect to something known saved and asked about at a free
    # moment (activity.py). Off on a bare runtime; the daemon turns it on.
    activity: bool = False
    activity_cfg: Optional[Dict[str, Any]] = None
    activity_path: Optional[str] = None      # state/activity/topics.json
    # Taste: what the user, and the people they talk about, like and dislike,
    # learned from what is said (taste.py) and kept in the knowledge store.
    # Needs wonder. Off on a bare runtime; the daemon turns it on.
    taste: bool = False
    taste_cfg: Optional[Dict[str, Any]] = None
    # Game mode: with a game up, ASH drops to idle priority, pauses the screen sensor and the mic, frees the vision and
    # language models, and keeps quiet (gamemode.py). On in the daemon; a bare test runtime leaves it off.
    game_mode: bool = False
    game_cfg: Optional[Dict[str, Any]] = None
    welcome: bool = False                    # the first run with an empty memory says hello once (welcome.py); the daemon turns it on, a bare runtime leaves it off
    defer_mem_pct: float = 0.0               # memory at or over this percent: a question for the language model is kept and answered when memory frees up, not sent (0: off; the daemon sets 92)
    unload_mem_pct: float = 0.0              # memory at or over this percent with the model idle for two minutes: it is let go and ASH says so (0: never; the daemon sets 90)
    keep_warm_s: float = 0.0                 # N2: while someone is around (a question in the last half hour) the model is asked every this many seconds to stay loaded, so the first answer is not a cold load (0: off -- on a machine at 90% memory it is not wanted)
    unload_idle_s: float = 0.0               # the language model is unloaded after this long with no question (0: never); Ollama's own keep_alive is hours
    search_engine: str = "google"            # "look up X" opens this engine in the default browser (websearch.py)
    define: bool = False                     # "define X", "what does X mean": a Wiktionary definition (define.py); only the word leaves the machine
    define_cfg: Optional[Dict[str, Any]] = None
    governor: bool = False                   # step aside when memory is nearly gone or the CPU is pinned (governor.py); needs game_mode
    governor_cfg: Optional[Dict[str, Any]] = None
    # Follow-ups: an event the user mentions ("my interview on Thursday") is
    # asked about after it happened, at a free moment (followups.py). Needs
    # moments to be asked. Off on a bare runtime; the daemon turns it on.
    followups: bool = False
    followups_cfg: Optional[Dict[str, Any]] = None
    followups_path: Optional[str] = None     # state/followups/followups.json
    # Routines: the apps the user opens at the start of a sitting, in order;
    # one that repeats over days is offered as a routine to keep (routines.py).
    # Needs wonder. Off on a bare runtime; the daemon turns it on.
    routines: bool = False
    routines_cfg: Optional[Dict[str, Any]] = None
    routines_path: Optional[str] = None      # state/routines/routines.json
    misslog_path: Optional[str] = None       # state/misslog/misslog.json: forecasts against what happened, where ASH misses (misslog.py)
    coact_path: Optional[str] = None         # state/coact/coact.json: what happens together wires together (coactivate.py)
    # Briefings: one short summary at the start of the morning and at a free
    # moment in the evening, and on request ("brief me"). Off on a bare
    # runtime; the daemon turns it on.
    briefings: bool = False
    briefings_cfg: Optional[Dict[str, Any]] = None
    briefings_path: Optional[str] = None     # state/briefing.json
    # Watches: "tell me when the download finishes" and the like, and a
    # warning when the disk will fill up soon (watch.py). Off on a bare
    # runtime; the daemon turns it on.
    watch: bool = False
    watch_cfg: Optional[Dict[str, Any]] = None
    watch_path: Optional[str] = None         # state/watches.json
    # Desktop: "open Outlook", "switch to Chrome", "close Word" (asked first),
    # "run my morning check" (desktop.py). Off on a bare runtime; the daemon
    # turns it on.
    desktop: bool = False
    desktop_cfg: Optional[Dict[str, Any]] = None
    # "Work mode", "wind down": one phrase sets quiet, face, apps (scenes.py).
    rituals: bool = False           # "good morning" / "good night" answered by rule (rituals.py)
    personas: bool = False          # "be a pirate for ten minutes" (personas.py)
    scenes: bool = False
    clipboard_io: Optional[tuple] = None      # (read, write) callables; tests pass fakes
    clipboard: bool = False         # read/summarize/copy the clipboard, on request only (clipboard.py)
    grammar: bool = False           # a command a handler understands counts as "probably for ASH" (grammar.py)
    vision: bool = False            # the camera, asked: "look around", "what am I holding?", who and what it knows (looking.py)
    vision_cfg: Optional[Dict[str, Any]] = None
    vision_io: Optional[Dict[str, Any]] = None        # tests pass fakes: eye, faces, objects, embedder, memory
    vision_path: Optional[str] = None                 # where what it has been shown is kept
    # A command said loosely -- "Ash, can you pause the music for me", "pasue the musci", "pause the music that's
    # playing" -- still runs by rule instead of going to the model (commands.py). Only for lines meant for ASH.
    loose_commands: bool = True
    # "Remember that I parked on level 3" ... "where did I park?": kept and found by rule (notes.py).
    notes: bool = False
    chooser_embed: Optional[Callable[[List[str]], Any]] = None   # the sentence encoder: with it, small decisions are made by meaning (chooser.py)
    chooser_dir: Optional[str] = None                            # where what the choosers learned is kept
    # Which rule gets a line first (routes.py). Needs chooser_embed; without it the routes run in priority order.
    route_classify: bool = True
    route_accept: float = 0.6     # a route must score at least this to be picked
    route_band: float = 0.05      # other routes this close to the best one count too: "multiple"
    route_log_path: Optional[str] = None   # where every classified line is written (routes.jsonl): what each route scored, what was picked, who took it
    arbiter: bool = False         # questions that can be answered from several places are decided, not hard-wired (arbiter.py)
    arbiter_path: Optional[str] = None
    courtesy: bool = False        # "thanks", "later", "good night" answered by rule, no model (courtesy.py)
    notes_path: Optional[str] = None
    # "Why is my computer slow?" / "what's using my memory?": the real numbers, by rule (pcdoctor.py).
    pcdoctor: bool = False
    pcdoctor_reader: Optional[Callable[[], Any]] = None      # tests pass a fake snapshot reader
    # One well-timed line from what ASH already notices: a meeting soon while gaming, a low battery, a birthday
    # (situation.py). Offered through the attention gate like any remark.
    nudger: bool = False
    # "Find the contract I was editing last week": your own files, searched on this computer (filesearch.py).
    filesearch: bool = False
    filesearch_folders: Optional[List[str]] = None
    filesearch_path: Optional[str] = None
    filesearch_embed: Optional[Callable[[List[str]], Any]] = None
    # The phone through KDE Connect: ring it, send it a note or a file, texts read back first (phone.py).
    phone: bool = False
    phone_cfg: Optional[Dict[str, Any]] = None
    phone_io: Optional[Dict[str, Any]] = None                 # tests: {"cli": path or None, "runner": fake, "poster": fake}
    phone_background: bool = True                             # talking to the phone can take seconds: done off the loop
    phone_spawn: Optional[Callable[[Callable[[], None]], None]] = None   # tests: run the job on the spot
    # Guard mode: while you're away the camera watches; strangers and movement go to your phone (guard.py).
    guard: bool = False
    # What ASH asked and what the user said back, and when asking is welcome (asks.py). The ledger is in state/asks/.
    # Where the user is and for how long: reading, away, back, the day's time (dwell.py). state/dwell.json.
    dwell: bool = False
    dwell_path: Optional[str] = None
    dwell_away_s: float = 600.0                 # no input this long: gone, not reading
    dwell_reading_s: float = 240.0              # one window this long, hands off: a moment worth a question
    dwell_welcome_min_s: float = 600.0          # welcome them back after being away at least this long
    free_after_s: float = 0.0                   # present and not busy this long: a free moment (availability.py); 0: off
    asks: bool = False
    asks_dir: Optional[str] = None
    asks_keep_replies: bool = True
    # BMO's moods: feelings that last (cheer, energy), from what happened; "how are you feeling?" (feelings.py).
    feelings: bool = False
    feelings_path: Optional[str] = None
    repair: bool = True                          # frustration changes the behaviour (repair.py)
    knowing: bool = False                        # learn an unknown concept of a question before answering it (knowing.py); the daemon turns it on, a bare runtime (tests) leaves it off: it uses the network
    graph_path: Optional[str] = None             # state/graph.db: the relationship graph (graphstore.py); None = in memory
    network_cache_path: Optional[str] = None     # state/net_cache.json: a search or a requirements page asked twice in a day is sent once (net.cached)
    study_local_files: bool = False                  # permission: read new/changed files in study_folders while away
    study_online: bool = False                       # permission: look queued things up while away (being on Wi-Fi is not permission)
    study_folders: List[str] = field(default_factory=list)
    network_path: Optional[str] = None           # state/network.jsonl: every request that left this computer (net.py)
    inventory_path: Optional[str] = None         # state/apps.json: the installed apps and games, read once a day (inventory.py)
    repair_path: Optional[str] = None            # where the lines that led to it are kept (state/failures.jsonl)
    # BMO-style play: jokes, made-up songs, inside jokes remembered from what made you laugh (fun.py).
    fun: bool = False
    fun_path: Optional[str] = None
    jokes_path: Optional[str] = None      # which jokes were told (jokebook.py)
    moments_path: Optional[str] = None    # when each free-moment activity last ran (the mood check: once a day, across restarts)
    notices_path: Optional[str] = None    # runtime notices kept across restarts: when memory was last said, a restart that was asked for
    skills_path: Optional[str] = None     # the concepts taught by voice (skills.py)
    cache_path: Optional[str] = None      # remembered answers to factual questions (speedups.py)
    life_dir: Optional[str] = None        # screen memory, targets, repeating reminders (lifelog.py)
    notifications: bool = False           # read Windows notifications (the app and who from, never the message): off unless switched on
    # Kids mode: grown-up things refused, the model told it's a child, a word filter, a time limit (kids.py).
    kids: bool = False
    kids_cfg: Optional[Dict[str, Any]] = None
    # The fun camera: a photo booth with a countdown and silly filters (photobooth.py).
    photobooth: bool = False
    photobooth_dir: str = "~/Pictures/ASH"
    photobooth_delay_s: float = 2.5
    photobooth_grab: Optional[Callable[[], Any]] = None       # tests pass a fake frame source
    nudger_probe: Optional[Callable[[], Any]] = None      # () -> (battery (percent, plugged) | None, memory %); tests
    arrivals: bool = False          # "remind me when I get home" (arrival.py)
    arrivals_path: Optional[str] = None
    arrivals_home: str = ""
    scenes_cfg: Optional[Dict[str, Any]] = None
    arabic_hints: bool = False                      # C2b: lean the recogniser towards yalla, inshallah, habibi ... in both scripts (off by default)
    pause_on_speech: bool = False                    # V3: while ASH speaks an answer, whatever is playing is paused and resumed after (off by default; only when the now-playing sensor says something is on)
    scene_triggers: Optional[Dict[str, str]] = None   # event -> scene name ("lecture_start": "work"): a scene begun by something that happened, not only by a phrase; empty by default (JARVIS 20)
    # Research: "look into X" is done in the background and told at a free
    # moment or in the evening briefing (research.py), with the lookup
    # sources set under wondering.lookup. Off on a bare runtime.
    research: bool = False
    research_cfg: Optional[Dict[str, Any]] = None
    research_path: Optional[str] = None      # state/research.json
    # Calendar: .ics files and feeds, read-only (calendar_ics.py). Off on a
    # bare runtime; the daemon turns it on (it does nothing with no sources).
    calendar: bool = False
    calendar_cfg: Optional[Dict[str, Any]] = None
    # Smart home through Home Assistant (smarthome.py); does nothing until a
    # url and token are set. Off on a bare runtime.
    smarthome: bool = False
    smarthome_cfg: Optional[Dict[str, Any]] = None
    # Samsung Notes (samsungnotes.py): read from its database, write through the app. Off on a bare runtime.
    samsung: bool = False
    samsung_cfg: Optional[Dict[str, Any]] = None
    # A weekly timetable said aloud (timetable.py): "when is my class?" from what you told it. Off on a bare runtime.
    timetable: bool = False
    timetable_path: Optional[str] = None
    timetable_cfg: Optional[Dict[str, Any]] = None
    # Voice match (voiceid.py): off unless asked, and even then nothing is
    # compared until the user says "learn my voice".
    voice: bool = False
    voice_cfg: Optional[Dict[str, Any]] = None
    voice_path: Optional[str] = None         # state/voice.json
    # Reminders, timers and alarms that go off (reminders.py). Off on a bare
    # runtime; the daemon turns it on.
    reminders: bool = False
    reminders_path: Optional[str] = None     # state/reminders.json
    focus_path: Optional[str] = None         # state/focus.json: a focus still running survives a restart
    misheard_path: Optional[str] = None      # state/misheard.json: 'I said Opera, not Obra' learned, and put right in every later transcript
    corpus_path: Optional[str] = None        # state/corpus.jsonl: the lines really said to ASH and how each was answered (rule or model), replayed by tests/replay_corpus.py (corpus.py)
    unrouted_path: Optional[str] = None      # state/unrouted.jsonl: the lines that reached the language model, and why (unrouted.py)
    # Play (play.py): quick games on request, and at a free moment ASH may
    # say it is bored, or offer an evening story. Off on a bare runtime.
    play: bool = False
    # Music keys, a chime with reminders and alerts, and photos on request
    # (media.py). Off on a bare runtime.
    media: bool = False
    media_cfg: Optional[Dict[str, Any]] = None
    control_cfg: Optional[Dict[str, Any]] = None
    # The remark log: everything said and how it landed, for `ashctl review`
    # (remarks.py). Off on a bare runtime; the daemon turns it on.
    remarks_dir: Optional[str] = None        # state/remarks/
    remarks_keep_text: bool = True
    # Focus mode: "I'm focusing for an hour" -- nothing volunteered until
    # then, a summary of what was held after (focus.py). Off on a bare runtime.
    focus: bool = False
    # The weather (weather.py), once a place is set. Off on a bare runtime.
    weather: bool = False
    weather_cfg: Optional[Dict[str, Any]] = None
    # Email, read-only (inbox.py): the unread count and who sent what, once
    # an IMAP account is set. Off on a bare runtime.
    email: bool = False
    email_cfg: Optional[Dict[str, Any]] = None
    email_send: Optional[Callable[[Dict[str, Any], Any], None]] = None     # tests pass a fake sender (drafts.py)
    # The weekly review (weekly.py): asked for, and in the Sunday evening
    # briefing. Off on a bare runtime.
    weekly: bool = False
    weekly_path: Optional[str] = None        # state/weekly.json
    weekly_day: str = "sunday"
    # Good moments brought back, and celebrations (cheer.py). Off on a bare runtime.
    cheer: bool = False
    cheer_path: Optional[str] = None         # state/cheer.json
    # Noticing that the computer crashed (crashwatch.py). Off on a bare runtime.
    crashes: bool = False
    crashes_path: Optional[str] = None       # state/crashes.json
    # Short "who/what is X" questions answered from Wikipedia, with the source
    # (facts.py). Settings under facts. Sends the topic over the internet, so
    # the switch (facts_cfg["enabled"]) is off unless the user turns it on.
    facts: bool = False
    facts_cfg: Optional[Dict[str, Any]] = None
    # Caring nudges (care.py). Off on a bare runtime.
    care: bool = False
    # Where the evening story got to (storybook.py), with play on.
    story_path: Optional[str] = None         # state/story.json
    # The voice game lines are spoken in ("" for the usual one).
    game_voice: str = ""
    # Interruptible speech: "stop" / "shh" cut ASH off, "the short version",
    # "keep it short" (speech.py). On by default: it only ever says less.
    speech: bool = True
    speech_path: Optional[str] = None        # state/speech.json
    # Multi-step tasks with a plan to approve (tasks.py). Off on a bare runtime.
    tasks: bool = False
    tasks_path: Optional[str] = None         # state/tasks.json
    # "Open it", "remind me about that later", "who was that?" (context.py).
    # On by default: it only rewrites what would otherwise not be understood.
    context: bool = True


class AmbientRuntime(AnswersMixin, ComposeMixin, DeviceMixin, LearningMixin, LinesMixin, MemoryMixin, PlanningMixin, SpeechMixin, SuggestMixin, VisionMixin):
    """The 24h loop."""

    def __init__(self, ash, periphery, journal: Optional[Journal] = None,
                 gate: Optional[AttentionGate] = None,
                 privacy: Optional[PrivacyPolicy] = None,
                 config: Optional[AmbientConfig] = None,
                 response_sink: Optional[Callable[[str, Dict[str, Any]], None]] = None):
        self.ash = ash
        self.brain = ash.brain
        self.periphery = periphery
        self.journal = journal or Journal()
        self.gate = gate or AttentionGate()
        self.privacy = privacy or PrivacyPolicy()
        self._privacy_held: List[str] = []      # sensors privacy mode switched off, to bring back
        self.privacy.listeners.append(self._privacy_changed)
        self.cfg = config or AmbientConfig()
        self._sink = response_sink or self._default_sink
        self.remarks: Optional[RemarkLog] = (
            RemarkLog(self.cfg.remarks_dir, keep_text=self.cfg.remarks_keep_text, clock=lambda: self.clock())
            if self.cfg.remarks_dir else None)

        self._queue: Deque = deque()
        self._qlock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.started_at: Optional[float] = None
        self.last_tick: float = 0.0
        self.last_sleep: float = 0.0
        self.stats = {
            "ticks": 0, "events": 0, "dropped": 0,
            "observed": 0, "responded": 0, "ignored": 0, "errors": 0,
            "plan_steps": 0,
        }
        self._user_busy = 0.0
        self._last_activity = time.time()
        self.clock: Callable[[], float] = time.time

        # The social loop: what was said, how it landed, and when to speak.
        self.learner: Optional[SocialLearner] = None
        self.reactions: Optional[ReactionTracker] = None
        self.flow: Optional[FlowDetector] = (
            FlowDetector(min_burst_s=self.cfg.flow_min_burst_s) if self.cfg.flow_offers else None)
        if self.cfg.learn_social:
            self.learner = getattr(self.gate, "learner", None) or SocialLearner(
                path=self.cfg.social_path)
            self.gate.learner = self.learner
            self.learner.clock = lambda: self.clock()
            self.reactions = ReactionTracker(self.learner, window_s=self.cfg.reaction_window_s)
            self.reactions.on_resolve = self._note_reaction
        # Wondering: gaps noticed in what the user says, kept until a good moment.
        self.wonder: Optional[Wonderer] = None
        self.mood_fn: Optional[Callable[[], Optional[float]]] = None   # -1..1, or None
        self._free_until = 0.0
        self._wonder_inflight: Optional[str] = None
        if self.cfg.wonder:
            wc = WonderingConfig.from_dict(self.cfg.wonder_cfg)
            ent = getattr(self.ash, "entity_memory", None)
            user = str(getattr(self.brain, "user", "") or "")
            if user and user.lower() not in {x.lower() for x in wc.ignore_names}:
                wc.ignore_names = tuple(wc.ignore_names) + (user,)
            self.wonder = Wonderer(
                wc, Knowledge(self.cfg.knowledge_path, entity_manager=ent),
                path=self.cfg.wonder_path, clock=lambda: self.clock(),
                scrub=self.privacy.scrub)
        lc = dict((self.cfg.wonder_cfg or {}).get("lookup") or {})
        self.lookup_engine: Optional[Lookup] = None
        if self.cfg.research or (self.wonder is not None and self.cfg.lookup and lc.get("enabled", True)):
            self.lookup_engine = Lookup(LookupConfig.from_dict(lc),
                                        episodic=getattr(self.ash, "episodic_memory", None))
        if self.wonder is not None:
            if self.cfg.lookup and lc.get("enabled", True):
                lk = self.lookup_engine
                self.wonder.lookup = lk.for_wonder
                self.wonder.lookup_status = lk.status
        # Activity memory: what the user does, kept like a conversation.
        self.activity: Optional[ActivityMemory] = None
        if self.cfg.activity:
            self.activity = ActivityMemory(
                ActivityConfig.from_dict(self.cfg.activity_cfg), path=self.cfg.activity_path,
                entities=getattr(self.ash, "entity_memory", None),
                episodic=getattr(self.ash, "episodic_memory", None),
                wonder=self.wonder, knowledge=(self.wonder.kb if self.wonder else None),
                user=str(getattr(self.brain, "user", "") or ""),
                clock=lambda: self.clock(), scrub=self.privacy.scrub)
        # Taste: likes and dislikes, from what is said, kept in the knowledge store.
        self.taste: Optional[Taste] = None
        # What the user is doing, so a play can be linked to it ("while coding").
        self.occasion = Occasion(clock=lambda: self.clock())
        # Out of a game's way (gamemode.py). Off unless the daemon turns it on.
        self.game: Optional[GameMode] = None
        if self.cfg.game_mode:
            self.game = GameMode(GameModeConfig.from_dict(self.cfg.game_cfg), clock=lambda: self.clock(),
                                 periphery=self.periphery, release=self._release_models, restore=self._wake_models,
                                 unload_model=self._unload_model, held=lambda: self.privacy.paused,
                                 on_held=lambda n: self._privacy_held.append(n) if n not in self._privacy_held else None)
        from .devices.governor import Governor, GovernorConfig
        self.governor: Optional[Governor] = (Governor(self.game, GovernorConfig.from_dict(self.cfg.governor_cfg), clock=lambda: self.clock())
                                             if (self.cfg.governor and self.game is not None) else None)
        # What the now-playing sensor last reported as on (None: nothing), so "this song" means something.
        self._playing: Optional[Dict[str, Any]] = None
        # What the browser-tab ledger says about the user, by rule (browsing.py). Inert without the sensor.
        self.browsing = browsing_mod.Browsing(lambda: getattr(getattr(self.periphery, "sensors", {}), "get", lambda *_: None)("browser_tabs"),
                                              clock=lambda: self.clock())
        if self.cfg.taste and self.wonder is not None:
            self.taste = Taste(self.wonder.kb, user=str(getattr(self.brain, "user", "") or ""),
                               cfg=TasteConfig.from_dict(self.cfg.taste_cfg),
                               clock=lambda: self.clock(), scrub=self.privacy.scrub)
        # Routines: openings that repeat, offered to keep.
        self.routines: Optional[Routines] = None
        if self.cfg.routines:
            self.routines = Routines(RoutinesConfig.from_dict(self.cfg.routines_cfg),
                                     path=self.cfg.routines_path, wonder=self.wonder,
                                     clock=lambda: self.clock())
        from .coactivate import CoActivation
        from .learn.misslog import MissLog
        self.misslog = MissLog(self.cfg.misslog_path, clock=lambda: self.clock())                       # forecast, outcome, score: where ASH is weak; kinds and names only
        self.missdrive = None                                                                           # repeated misses become one question and a regression case (missdrive.py); only where the ledger is kept on disk
        if self.cfg.misslog_path:
            from .learn.missdrive import Drive
            self.missdrive = Drive(self.misslog, self.wonder, getattr(self.wonder, "kb", None), os.path.join(os.path.dirname(self.cfg.misslog_path), "drive.json"))
        self.coact = CoActivation(self.cfg.coact_path, clock=lambda: self.clock())          # E0-E2: things that happen together wire together; only tokens are kept
        # Free moments: what to do with a pause, chosen among several things.
        self.moments: Optional[FreeMoments] = None
        self._moment_inflight: Optional[str] = None
        self._errors_told = 0
        from .companion.jokebook import JokeBook
        self.jokebook = JokeBook(self.cfg.jokes_path, clock=lambda: self.clock())       # which jokes were told, across restarts
        if self.cfg.moments:
            mc = dict(self.cfg.moments_cfg or {})
            self.moments = default_moments(
                mc, wonderer=self.wonder, clock=lambda: self.clock(),
                jokes=bool(mc.get("jokes", True)), mood_check=bool(mc.get("mood_check", True)),
                sentiment=getattr(self.brain, "sentiment_fn", None), joke_book=self.jokebook, path=self.cfg.moments_path)
            self.moments.register(ProviderActivity(
                "system_assessment", self._system_note, cooldown_s=6 * 3600.0, weight=0.9))
            self.moments.register(ProviderActivity(                 # a relation it worked out but was never told (temlink.py, step 37)
                "relation_gap", self._tem_gap, cooldown_s=12 * 3600.0, weight=0.7, on_answer=self._tem_gap_answer))
            if os.environ.get("ASH_ALLOW_INSTALL") == "1" or getattr(self.cfg, "offer_installs", False):   # only where a yes can really install (the daemon)
                self.moments.register(ProviderActivity(             # 8 Dec: tools missing on this PC were never mentioned; said once at a calm moment
                    "missing_tools", self._missing_tools_note, cooldown_s=24 * 3600.0, weight=0.8))
        # Follow-ups: events the user mentioned, asked about once they are over.
        self.followups: Optional[FollowUps] = None
        if self.cfg.followups:
            self.followups = FollowUps(FollowUpsConfig.from_dict(self.cfg.followups_cfg),
                                       path=self.cfg.followups_path, clock=lambda: self.clock(),
                                       sentiment=getattr(self.brain, "sentiment_fn", None))
            if self.moments is not None:
                moments = self.moments
                self.moments.register(FollowUpActivity(
                    self.followups, learn=lambda s: self._wonder_learn([s]),
                    mood=lambda v: moments.set_mood(v, self.clock())))
        # Research the user asked for, told when it is ready.
        self.research: Optional[Research] = None
        if self.cfg.research:
            self.research = Research(ResearchConfig.from_dict(self.cfg.research_cfg), lookup=self.lookup_engine,
                                     episodic=getattr(self.ash, "episodic_memory", None),
                                     path=self.cfg.research_path, clock=lambda: self.clock())
            if self.moments is not None:
                self.moments.register(ResearchActivity(self.research))
        self.smarthome: Optional[SmartHome] = None
        if self.cfg.smarthome:
            self.smarthome = SmartHome(SmartHomeConfig.from_dict(self.cfg.smarthome_cfg), clock=lambda: self.clock())
        self.timetable: Optional[Timetable] = None
        if self.cfg.timetable:
            self.timetable = Timetable(self.cfg.timetable_path, clock=lambda: self.clock(),
                                       lead_min=int((self.cfg.timetable_cfg or {}).get("lead_min", 10)))
        self.samsung: Optional[SamsungNotes] = None
        if self.cfg.samsung:
            sc = self.cfg.samsung_cfg or {}
            self.samsung = SamsungNotes(write=bool(sc.get("write", True)), clock=lambda: self.clock(),
                                        backup_dir=os.path.join(os.getcwd(), "state", "samsung_backup"))
        self.voice: Optional[VoiceID] = None
        if self.cfg.voice:
            self.voice = VoiceID(VoiceIDConfig.from_dict(self.cfg.voice_cfg), path=self.cfg.voice_path)
            mic = self.periphery.sensors.get("microphone")
            if mic is not None and hasattr(mic, "voiceprint"):
                mic.voiceprint = True
        from .agenda.define import Define, DefineConfig
        self.define: Optional[Define] = Define(DefineConfig.from_dict({**(self.cfg.define_cfg or {}), "enabled": True})) if self.cfg.define else None
        from .voice.misheard import Misheard
        self.misheard = Misheard(self.cfg.misheard_path)
        from .nlu.unrouted import Unrouted
        self.unrouted = Unrouted(self.cfg.unrouted_path, clock=lambda: self.clock(), scrub=self.privacy.scrub)
        from .nlu.corpus import Corpus
        self.corpus = Corpus(self.cfg.corpus_path, clock=lambda: self.clock(), scrub=self.privacy.scrub)
        from .voice.phrasebook import PhraseBook
        self.phrasebook = PhraseBook(os.path.join(os.path.dirname(self.cfg.corpus_path), "phrasebook.json") if self.cfg.corpus_path else None)      # openings learned by tone (phrasebook.py)
        self._last_tone = None
        self.reminders: Optional[Reminders] = None
        self._reminder_pending: List[str] = []
        if self.cfg.reminders:
            self.reminders = Reminders(path=self.cfg.reminders_path, clock=lambda: self.clock())
        try:
            from tools import extra_tools as _extra
            _extra.SCHEDULER = self.reminders.schedule if self.reminders is not None else False
        except Exception:
            logger.debug("set_reminder not tied to the reminders", exc_info=True)
        self.play: Optional[Play] = None
        self.storybook: Optional[StoryBook] = (StoryBook(self.cfg.story_path, clock=lambda: self.clock())
                                               if self.cfg.play else None)
        if self.cfg.play:
            self.play = Play(knowledge=(self.wonder.kb if self.wonder else None), clock=lambda: self.clock())
            self.play.ash_last = address.conversation.last_ash_spoke      # a plain yes still means the offer if nothing was said since
            if self.moments is not None:
                drives = getattr(getattr(self.brain, "homeostasis", None), "drives", None)
                self.moments.register(Bored(self.play, curiosity=lambda: float(getattr(drives, "curiosity", 0.5))))
                self.moments.register(Story(self.play, book=self.storybook))
                self.moments.register(DailyTrivia(self.play))
                self.moments.register(IdleRiddle(self.play))
        self.media: Optional[Media] = None
        if self.cfg.media:
            self.media = Media(MediaConfig.from_dict(self.cfg.media_cfg),
                               episodic=getattr(self.ash, "episodic_memory", None), clock=lambda: self.clock())
        if self.cfg.network_path:
            net_mod.configure(log_path=self.cfg.network_path, cache_path=self.cfg.network_cache_path)
        self.graph = GraphStore(self.cfg.graph_path)                          # who and what is connected to what, with where each link came from (graphstore.py)
        from .companion.logic import Logic
        self.logic = Logic(os.path.join(os.path.dirname(self.cfg.corpus_path), "logic.json") if self.cfg.corpus_path else None, graph=self.graph)      # facts and rules, forward chaining, truth tables (logic.py)
        self._logic_last = None
        self._think = None
        from .nlu.fragments import Joiner
        self._frag = Joiner(3.0)
        self._recommend_pending = None
        self.projects = None                     # the project space (projects.py), made on first use
        self.maker = None                        # the maker profile and the parts on hand (maker.py), made on first use
        self._ideas = None
        self.lexicon = None                      # how to say words (lexicon.py), made on first use; the voice reads meta["spoken"]
        self.jobs = Jobs(say=lambda text: self._speech_say(text, "job"), clock=lambda: self.clock())        # network work runs beside the loop (jobs.py)
        self.inventory: Optional[Inventory] = Inventory(path=self.cfg.inventory_path) if self.cfg.inventory_path else None
        # The keyboard, the mouse and the screen by voice (control.py): on with the media keys unless daemon.json control.enabled is false.
        self.control: Optional[Control] = None
        if self.cfg.media and (self.cfg.media_cfg or {}).get("control", True):
            self.control = Control(ControlConfig.from_dict(self.cfg.control_cfg), clock=lambda: self.clock())
            self.control.looker = self._make_looker()                      # act, then look: what was done is checked on the screen (actlook.py)
        self.weather: Optional[Weather] = None
        if self.cfg.weather:
            self.weather = Weather(WeatherConfig.from_dict(self.cfg.weather_cfg), clock=lambda: self.clock())
        self.inbox: Optional[Inbox] = None
        self.drafts = None
        if self.cfg.email:
            self.inbox = Inbox(InboxConfig.from_dict(self.cfg.email_cfg), clock=lambda: self.clock())
            self.inbox.who = lambda name: self._relation_of(name)
            from .agenda.drafts import Drafts
            ecfg = dict(self.cfg.email_cfg or {})
            self.drafts = Drafts(self.inbox, account=lambda: {**dict(self.cfg.email_cfg or {}),
                                                              "host": self.inbox.cfg.host, "user": self.inbox.cfg.user,
                                                              "password": self.inbox.cfg.password},
                                 allow_send=bool(ecfg.get("allow_send", False)), send=self.cfg.email_send or None,
                                 polish=self._polish_draft, signer=lambda: str(getattr(self.brain, "user", "") or ""),
                                 clock=lambda: self.clock())
            if self.drafts.send is None:
                from .agenda.drafts import smtp_send
                self.drafts.send = smtp_send
        self.calendar: Optional[Calendar] = None
        self._calendar_at = -1e18
        if self.cfg.calendar:
            self.calendar = Calendar(CalendarConfig.from_dict(self.cfg.calendar_cfg), clock=lambda: self.clock())
        self.facts: Optional[Facts] = None
        if self.cfg.facts:
            self.facts = Facts(FactsConfig.from_dict(self.cfg.facts_cfg))
        self.crashwatch: Optional[CrashWatch] = None
        if self.cfg.crashes:
            self.crashwatch = CrashWatch(self.cfg.crashes_path, clock=lambda: self.clock())
        self.weekly: Optional[Weekly] = None
        if self.cfg.weekly:
            self.weekly = Weekly(self.cfg.weekly_path, clock=lambda: self.clock(), activity=self.activity,
                                 followups=self.followups, wonder=self.wonder, reminders=self.reminders,
                                 day=self.cfg.weekly_day, extra=lambda n: self.browsing.weekly_line(n))
        self.care: Optional[Care] = None
        if self.cfg.care:
            self.care = Care(clock=lambda: self.clock())
            if self.moments is not None:
                self.moments.register(self.care)
        self.cheer: Optional[Cheer] = None
        if self.cfg.cheer:
            self.cheer = Cheer(self.cfg.cheer_path, clock=lambda: self.clock(), followups=self.followups,
                               knowledge=self.wonder.kb if self.wonder is not None else None, activity=self.activity)
            if self.activity is not None:
                self.activity.on_stretch = self.cheer.stretch
            if self.moments is not None:
                self.moments.register(Celebrate(self.cheer))
        # Briefings, from what the parts above keep.
        self.briefings: Optional[Briefings] = None
        self._briefing_inflight: Optional[str] = None
        if self.cfg.briefings:
            self.briefings = Briefings(BriefingConfig.from_dict(self.cfg.briefings_cfg),
                                       path=self.cfg.briefings_path, followups=self.followups,
                                       activity=self.activity, wonder=self.wonder,
                                       clock=lambda: self.clock())
            if self.weather is not None:
                self.briefings.add_provider(self.weather.briefing_part)
            if self.inbox is not None:
                self.briefings.add_provider(self.inbox.briefing_part)
            if self.weekly is not None:
                self.briefings.add_provider(self.weekly.briefing_part)
            if self.crashwatch is not None:
                self.briefings.add_provider(self.crashwatch.briefing_part)
            if self.cheer is not None:
                self.briefings.add_provider(self.cheer.briefing_part)
            if self.followups is not None:
                self.briefings.add_provider(self._exam_briefing)
            self.briefings.add_provider(lambda kind, now: self._life().goals.briefing_part(kind, now, self._time_on_text))
            if self.calendar is not None:
                self.briefings.add_provider(self.calendar.briefing_part)
            if self.reminders is not None:
                self.briefings.add_provider(self.reminders.briefing_part)
            if self.research is not None:
                self.briefings.add_provider(self.research.briefing_part)
        # Watches the user asked for; what they find is said even unasked.
        from .toasts import Toasts
        from .memory.recall import Limits
        self.toasts = Toasts(enabled=bool(getattr(self.cfg, "notifications", False)), clock=time.time, who=self._relation_of)
        try:
            from . import toasts as _toasts_mod
            if getattr(self.cfg, "life_dir", None):
                _toasts_mod.load_aliases(os.path.join(self.cfg.life_dir, "app_aliases.json"))      # the names the person corrected ('it's Samsung Flow, not Flux')
        except Exception:
            pass
        self.limits = Limits()
        self.watcher: Optional[Watcher] = None
        self._watch_pending: List[str] = []
        if self.cfg.watch:
            self.watcher = Watcher(WatchConfig.from_dict(self.cfg.watch_cfg), path=self.cfg.watch_path,
                                   clock=lambda: self.clock())
        self.scenes = Scenes(self.cfg.scenes_cfg) if self.cfg.scenes else None
        self.arrivals = Arrivals(self.cfg.arrivals_path, home=self.cfg.arrivals_home) if self.cfg.arrivals else None
        self._arrival_at = 0.0
        self._dym = None                          # a "Did you mean ...?" waiting for yes or no: (phrase, when)
        self.hud_opener: Optional[Callable[[], str]] = None      # set by ashd once the console is up
        self.console_opener: Optional[Callable[[], str]] = None  # set by ashd: opens the console window again
        self._said_later: "queue.Queue" = queue.Queue()
        self._phone_busy = False
        self.phone = None
        if self.cfg.phone:
            from .devices.phone import Phone, PhoneConfig
            self.phone = Phone(PhoneConfig.from_dict(self.cfg.phone_cfg), **(self.cfg.phone_io or {}))
        self.booth = None
        if self.cfg.photobooth:
            from .vision.photobooth import PhotoBooth
            self.booth = PhotoBooth(grab=self.cfg.photobooth_grab or self._booth_grab, folder=self.cfg.photobooth_dir,
                                    clock=lambda: self.clock())
        self.kids = None
        if self.cfg.kids:
            from .companion.kids import KidsMode
            kc = dict(self.cfg.kids_cfg or {})
            self.kids = KidsMode(passphrase=str(kc.get("passphrase", "") or ""),
                                 default_minutes=float(kc.get("minutes", 60) or 60), clock=lambda: self.clock())
        self.fun = None
        self._last_out_at = 0.0
        self._joke_at = -1e9
        if self.cfg.fun:
            from .companion.fun import Fun
            self.fun = Fun(self.cfg.fun_path, clock=lambda: self.clock())
            self.fun.book = self.jokebook
            from .companion.fun import SEEDS as _FUN_SEEDS
            self.fun.chooser = self.chooser("jokes", _FUN_SEEDS, accept=0.6, margin=0.1)
        self._avail = None                      # can the user talk right now? (availability.py)
        self._free_since = None
        self.dwell = None
        self._reading_at = -1e18
        self._welcome_due = None
        if self.cfg.dwell:
            from .vision.dwell import Dwell
            self.dwell = Dwell(self.cfg.dwell_path, clock=lambda: self.clock(), away_s=self.cfg.dwell_away_s,
                               reading_min_s=self.cfg.dwell_reading_s)
            if self.moments is not None:
                from .vision.dwell import ReadingNote
                self.moments.register(ReadingNote(self.dwell))
        if self.moments is not None:
            # A moment that is merely "free" is worth less than one that has been free for a while.
            self.moments.add_fit(lambda c, env: 0.6 + 0.8 * float(getattr(((env.extra or {}).get("avail")), "score", 0.55) or 0.55)
                                 if (env.extra or {}).get("avail") is not None else 1.0)
        self.asks = None
        self._ask_res = None
        self._idle_now: Optional[float] = None
        if self.cfg.asks:
            from .companion.asks import Asks
            self.asks = Asks(self.cfg.asks_dir, clock=lambda: self.clock(),
                             episodic=getattr(self.ash, "episodic_memory", None),
                             user=str(getattr(self.brain, "user", "") or ""), scrub=self.privacy.scrub,
                             keep_replies=self.cfg.asks_keep_replies)
            if self.moments is not None:
                # What the answers have taught about timing multiplies into every free-moment candidate.
                self.moments.add_fit(lambda c, env: self.asks.timing.fit(self._ask_ctx(self.clock(), env.idle_s)))
        self.feelings = None
        from .repair import Repair
        self.repair = Repair(clock=lambda: self.clock(), path=self.cfg.repair_path) if self.cfg.repair else None
        self._feeling_shown = ("", 0.0)
        self._feelings_at = 0.0
        if self.cfg.feelings:
            from .companion.feelings import Feelings
            self.feelings = Feelings(self.cfg.feelings_path, clock=lambda: self.clock())
        self.guard = None
        if self.cfg.guard:
            from .vision.guard import Guard
            ph = self.phone
            self.guard = Guard(notify=(lambda text: ph.notify(text, alert=True)) if ph is not None else (lambda text: False),
                               can_alert=(ph.can_alert if ph is not None else (lambda: False)), clock=lambda: self.clock())
        self.filesearch = None
        if self.cfg.filesearch:
            from .devices.filesearch import FileSearch
            self.filesearch = FileSearch(folders=self.cfg.filesearch_folders, index_path=self.cfg.filesearch_path,
                                         embed=self.cfg.filesearch_embed)
        self.nudger = None
        self._nudger_last_step_at = 0.0
        if self.cfg.nudger:
            from .agenda.nudger import Nudger
            self.nudger = Nudger()
        self.pcdoctor = None
        if self.cfg.pcdoctor:
            from .devices.pcdoctor import PCDoctor
            self.pcdoctor = PCDoctor(reader=self.cfg.pcdoctor_reader)
            if self.pcdoctor.cached is not None:
                self.pcdoctor.cached.warm()                  # the first reading is taken now, off the loop
        self.notes = None
        if self.cfg.notes:
            from .memory.notes import Notes
            self.notes = Notes(self.cfg.notes_path)
        self._choosers = getattr(self, "_choosers", {})          # the learned deciders (chooser.py), made on first use
        if getattr(self, "play", None) is not None:
            from .companion.play import SEEDS as _PLAY_SEEDS
            self.play.chooser = self.chooser("play", _PLAY_SEEDS, accept=0.62, margin=0.1)     # "whats todays trivia": by meaning
        self.arbiter = None
        if self.cfg.arbiter:
            from .nlu.arbiter import Arbiter
            from .nlu.arbiter import SOURCE_SEEDS, WHO_SEEDS
            self.arbiter = Arbiter(self.cfg.arbiter_path, clock=lambda: self.clock(),
                                   sources=self.chooser("arbiter_sources", SOURCE_SEEDS, accept=0.55, margin=0.1),
                                   who=self.chooser("arbiter_who", WHO_SEEDS, accept=0.6, margin=0.1))
        self.courtesy = None
        if self.cfg.courtesy:
            from .voice.courtesy import Courtesy, SEEDS as _COURTESY_SEEDS
            # "thanks", "later", "good night": answered at once, no model. The rules first; the chooser (by meaning) for what they miss.
            self.courtesy = Courtesy(chooser=self.chooser("courtesy", _COURTESY_SEEDS, accept=0.6, margin=0.12))
        self._commands = None
        if self.cfg.loose_commands:
            try:
                from .nlu.commands import Commands
                self._commands = Commands()
            except Exception:
                logger.exception("Loose command matching unavailable; commands must be said as written")
        self.looking = None
        self._presence_job = None
        self._presence_exec = None
        self._presence_job_at = 0.0
        self.presence_stuck = 0              # how many readings were abandoned for taking too long
        if self.cfg.vision:
            from .vision.looking import build as build_looking
            self.looking = build_looking(self.cfg.vision_cfg, self.cfg.vision_io,
                                         lambda: getattr(getattr(self.periphery, "sensors", {}), "get", lambda *_: None)("camera"),
                                         lambda: bool(self.privacy.paused), lambda: self.clock(), self.cfg.vision_path,
                                         user=lambda: str(getattr(self.brain, "user", "") or ""),
                                         ollama_url=str(getattr(getattr(self.ash, "llm", None), "_ollama_url", "") or ""))
        self.scene_watch = None              # "you picked up a watch": from the camera sensor's frames only (visionwatch.py)
        if self.looking is not None:
            from .vision.visionwatch import SceneWatcher
            self.scene_watch = SceneWatcher(self)
        if self.cfg.grammar:
            from .nlu.grammar import Grammar
            address.register_grammar(Grammar(self))
        self.clipboard = clipboard_mod.Clipboard(*self.cfg.clipboard_io) if (self.cfg.clipboard and self.cfg.clipboard_io) else (
            clipboard_mod.Clipboard() if self.cfg.clipboard else None)
        self._clip_ask = None
        self._last_out = ""
        self._persona: Optional[tuple] = None             # (name, style, until)
        self.desktop: Optional[Desktop] = None
        if self.cfg.desktop:
            self.desktop = Desktop(DesktopConfig.from_dict(self.cfg.desktop_cfg),
                                   knowledge=(self.wonder.kb if self.wonder else None),
                                   clock=lambda: self.clock(), verify_s=float((self.cfg.desktop_cfg or {}).get("verify_s", 2.0)))
        if self.desktop is not None and self.inventory is not None:
            # one answer to "which app" for open / switch / close: installed apps (Store, Steam, Start menu), open windows and what was taught (apps.py)
            ex = self.desktop.ex
            self.registry = Registry(self.inventory, windows=lambda: ex.windows() if hasattr(ex, "windows") else [],
                                     habits=lambda: __import__("src.daemon.memory.remember", fromlist=["habits"]).habits(self.wonder.kb) if self.wonder is not None else [])
            self.desktop.extra = self.registry.lookup
        self.stats["wonders_asked"] = 0
        self.stats["corrections"] = 0
        self._last_turn: Optional[Dict[str, Any]] = None     # what ASH last answered, and as what
        self._last_why: Optional[Dict[str, Any]] = None      # why ASH said its last thing ("why?")
        self._why_hist: Deque[Tuple[str, Optional[Dict[str, Any]]]] = deque(maxlen=10)
        self._mood_seen: Any = None                          # the brain sentiment reading last folded in
        from .devices.actledger import ActionLedger
        self.undo = ActionLedger(clock=lambda: self.clock())   # "undo that": what was last learned or set up -- and the one action ledger (actledger.py)
        self.undo.on_push = lambda kind: self.coact.note("act:" + kind)       # what ASH does is an event too
        if getattr(self, "media", None) is not None:
            self.media.on_act = lambda label, fn: self.undo.record("volume", label, fn)
        if getattr(self, "desktop", None) is not None:      # ...and the last app opened or closed by voice
            self.desktop.on_act = lambda label, fn: self.undo.push(label, fn)
        self.focus: Optional[Focus] = Focus(clock=lambda: self.clock(), path=self.cfg.focus_path) if self.cfg.focus else None
        self._focus_was = False
        self.speech: Optional[SpeechControl] = (SpeechControl(self.cfg.speech_path, clock=lambda: self.clock())
                                                if self.cfg.speech else None)
        self.tasks: Optional[Tasks] = (Tasks(self.cfg.tasks_path, clock=lambda: self.clock())
                                       if self.cfg.tasks else None)
        self._capture: Optional[List[str]] = None   # a task step's reply, kept instead of said
        self.repeat = RepeatGuard(clock=lambda: self.clock())
        # The loop is one thread, and a model answer takes 20-70 s. While it is
        # inside one, a second thread (the "fast lane") keeps listening and
        # runs the commands that must not wait -- "privacy mode", "turn off the
        # mic", "stop" -- instead of leaving them queued behind the answer.
        self._said_log: Deque[str] = deque(maxlen=80)      # the user's lines of this session (memory only): 'what did I tell you about my ARM chips' reads them (2 Dec 13:35: 'You haven't told me anything' five minutes after the line)
        self._recent_user: Deque[str] = deque(maxlen=40)   # what the user said lately (8 was too few: a line from 16 minutes before was gone, 4 Dec 20:13)
        self._told: Deque[Tuple[float, str]] = deque(maxlen=60)    # what they TOLD ASH this session (statements, not questions): "what did I tell you today?"
        self._observed_at: Dict[str, float] = {}           # observation text -> when last processed
        self._thinking = 0
        self._think_started = 0.0               # when the answer in progress began
        self._think_query = ""
        self._last_dispute_of = None            # the answer "that's wrong" was last said about
        self._cancelled = False                 # "never mind" said while it was in progress
        self._cancel_lock = threading.Lock()    # the loop and the fast lane both touch _cancelled and the model's block
        self._waiters: List[Any] = []           # queues of callers of ask(): what ASH says next, handed to them
        self._waiters_lock = threading.Lock()
        self._handling = None                   # the event being handled now (ask() takes only the answers said while ITS line is handled)
        self._respond_thread: Optional[threading.Thread] = None
        self._lane: Optional[threading.Thread] = None
        self._lane_skip: set = set()
        self._rest: List[Any] = []                  # the events still to come in this tick
        self.context: Optional[Context] = None
        if self.cfg.context:
            apps = {}
            if self.desktop is not None:
                apps = {proc: name.title() for name, (_t, proc) in self.desktop.apps.items()}
            self.context = Context(clock=lambda: self.clock(),
                                   knowledge=self.wonder.kb if self.wonder is not None else None, app_names=apps)
            if self.weekly is not None:
                self.context.on_name = self.weekly.named
                self.weekly.not_a_person = self._not_who_came_up
        self._awaiting_meaning: Optional[Dict[str, Any]] = None
        self._pending_correction: Optional[Dict[str, Any]] = None
        self._reaction = None            # the reaction the event being handled carried
        self.stats["offers"] = 0
        self.stats["no_reply"] = 0
        self._last_no_reply_notice = -1e12

    def response_sink(self, text: str, meta: Dict[str, Any]):
        """Every line ASH says goes through here: written to the remark log
        (when on), then handed to the real sink."""
        if (text and self._cancelled and meta.get("addressed")
                and threading.current_thread() is self._respond_thread):
            # "Never mind" was said while this answer was being worked out.
            # The model call itself can't be aborted, but nothing is said.
            self.stats["cancelled"] = self.stats.get("cancelled", 0) + 1
            logger.info("Dropped an answer the user cancelled: %r", text[:80])
            return None
        av = self._avail
        in_class = None
        if text and not meta.get("addressed") and self.timetable is not None:
            try:
                in_class = self.timetable.in_class(self.clock())
            except Exception:
                logger.exception("Timetable in_class failed")
        if (text and not meta.get("addressed") and ((av is not None and av.state in ("call", "presenting", "gaming")) or in_class)
                and meta.get("source") not in ("reminder", "watch", "guard", "cue", "control")):
            # In a call, a lecture, a presentation or a game nothing is volunteered, whoever thought of it (a routine suggestion,
            # a joke, "you keep switching windows"). A reminder or a watch they asked for still gets through.
            self.stats["held_busy"] = self.stats.get("held_busy", 0) + 1
            if self.focus is not None:
                self.focus.hold(str(meta.get("source") or "remark"))
            logger.info("Held a remark while the user is %s: %r", (av.why if av is not None and av.state in ("call", "presenting", "gaming")
                                                                    else f"in {in_class['name']}"), text[:80])
            return None
        kids = getattr(self, "kids", None)
        if text and kids is not None and kids.active:
            text = kids.filter(text)                 # nothing grown-up said to a child, whoever wrote it
        _who = str(getattr(getattr(self, "brain", None), "user", "") or "").strip()
        if text and _who.lower() == "user":
            text = self._no_placeholder_name(text)
        elif text and _who and re.search(r"\b" + re.escape(_who) + r"\b", text):
            # The person's name at most once every ten minutes (207 in ideas-2026-12-06-more.md): the model put it in nearly every reply, and a greeting
            # added it again. The first use stands; later ones in the window are taken out where they are only an address ("..., Khalid.").
            _last = float(getattr(self, "_name_said_at", 0.0) or 0.0)
            if self.clock() - _last < self.NAME_EVERY_S:
                text = self._no_placeholder_name(text, _who)
            if re.search(r"\b" + re.escape(_who) + r"\b", text):
                self._name_said_at = self.clock()
        _lp = getattr(self, "_langpacks", None)
        if _lp is None and text and getattr(self.cfg, "life_dir", None) and os.path.exists(os.path.join(self.cfg.life_dir, "languages", "_mode.json")):
            _lp = self._langs()                      # the mode was on before a restart
        if text and _lp is not None and getattr(_lp, "mode", None):
            text = _lp.weave(text)                   # "speak Japanese with me": a reply that opens with yes / thanks / hello opens with the learned word (langlearn.py)
        _raw, _steps = text, []                      # what the model wrote, and each correction made to it: [(what was wrong, say it to the person)]
        _looked = bool(str(getattr(getattr(self, "brain", None), "learned_note", "") or ""))      # something was looked up for this very line (knowing.py): "I found it online" is true then
        if (text and meta.get("addressed") and str(meta.get("pathway", "")).lower() == "slow"
                and not getattr(self, "_last_tool_used", False) and not _looked and honest.own_words(text) != text):
            # "Here are fifteen I found:" over a list the model wrote from its head: the list is kept, "I found" is not.
            logger.info("Model said it had looked something up -- reworded: %r", text[:120])
            text = honest.own_words(text)
            _steps.append(("said I had found what I only know", False))
        if (text and meta.get("addressed") and str(meta.get("pathway", "")).lower() == "slow"
                and voicectl.claimed_action(text)):
            # The model said it turned something off, went to sleep... It
            # can't: only the voice commands can. Say so instead.
            logger.info("Model claimed an action it cannot do -- replaced: %r", text[:120])
            text = voicectl.HONEST
            _steps.append(("claimed an action only the voice commands can do", False))
        elif (text and meta.get("addressed") and str(meta.get("pathway", "")).lower() == "slow"
                and not getattr(self, "_last_tool_used", False) and voicectl.claimed_move(text)):
            # "Alright, I'll move Stremio to the other screen." (29 Dec): no window was touched, only the rule in monitors.py moves one.
            logger.info("Model claimed a window move that did not happen -- replaced: %r", text[:120])
            text = voicectl.NOT_MOVED
            _steps.append(("claimed an action only the voice commands can do", False))
        elif (text and meta.get("addressed") and str(meta.get("pathway", "")).lower() == "slow" and self._device_claim_fixed(text)):
            # "Mic and camera are both already off", said while the microphone was on: the model cannot see the sensors, so what it says
            # about them is checked against what they are.
            fixed = self._device_claim_fixed(text)
            logger.info("Model stated a device state that is not so -- replaced: %r -> %r", text[:100], fixed)
            text = fixed
            _steps.append(("stated a device state that is not so", False))
        elif (text and meta.get("addressed") and str(meta.get("pathway", "")).lower() == "slow"
                and not getattr(self, "_last_tool_used", False) and honest.claimed_unperformed(text, looked_up=_looked)):
            # "I've sent the email": nothing was sent. A tool that really ran is exempt.
            logger.info("Model claimed something it did not do -- replaced: %r", text[:120])
            text = honest.NOT_DONE
            _steps.append(("claimed something I had not done", False))
        elif (text and meta.get("addressed") and str(meta.get("pathway", "")).lower() == "slow"
                and not getattr(self, "_last_tool_used", False)
                and honest.false_report(text, can_face=getattr(self, "face", None) is not None, muted=bool(self.gate.muted),
                                        can_media=getattr(self, "media", None) is not None, can_remember=True)):
            # "I did title the note", "I checked the recent history", "the records show...", "I can't open apps": nothing behind it.
            fixed = honest.false_report(text, can_face=getattr(self, "face", None) is not None, muted=bool(self.gate.muted),
                                        can_media=getattr(self, "media", None) is not None, can_remember=True)
            logger.info("Model reported something it did not do (or denied what it can) -- replaced: %r", text[:120])
            text = fixed
            _steps.append(("reported something I had not done, or denied what I can do", False))
        elif (text and meta.get("addressed") and str(meta.get("pathway", "")).lower() == "slow"
                and not getattr(self, "_last_tool_used", False) and self._denied_capability(text)):
            # "You can't teach me new concepts": ASH can, and says how.
            logger.info("Model denied something ASH can do -- replaced: %r", text[:120])
            text = self._denied_capability(text)
            _steps.append(("denied something I can do", False))
        elif (text and meta.get("addressed") and str(meta.get("pathway", "")).lower() == "slow"
                and not getattr(self, "_last_tool_used", False) and self._ungrounded_self_claim(text)):
            # "I can see you're tired" with the camera off, "I heard you" with the microphone muted: said about itself, and not so.
            fixed = self._ungrounded_self_claim(text)
            logger.info("Model claimed a sense ASH does not have right now -- replaced: %r", text[:120])
            text = fixed
            _steps.append(("claimed a sense I do not have right now", False))
        elif (text and meta.get("addressed") and str(meta.get("pathway", "")).lower() == "slow"
                and not getattr(self, "_last_tool_used", False) and self._ungrounded_observation(text)):
            # "No one got into the room" with nothing having watched it: said about what happened, and nobody was looking.
            fixed = self._ungrounded_observation(text)
            logger.info("Model reported an observation nothing made -- replaced: %r", text[:120])
            text = fixed
            _steps.append(("reported something nobody observed", False))
        elif (text and meta.get("addressed") and str(meta.get("pathway", "")).lower() == "slow"
                and not getattr(self, "_last_tool_used", False) and honest.invented_reply(text)):
            # "Minimum interventions mode activated", "here are some cat pictures", "(pause)": made up.
            logger.info("Model invented an action or a result -- replaced: %r", text[:120])
            text = honest.invented_reply(text)
            _steps.append(("made up an action or a result", False))
        if (text and (meta.get("addressed") or str(meta.get("pathway", "")).lower() == "offer")
                and str(meta.get("pathway", "")).lower() in ("slow", "offer") and not meta.get("degraded")):
            try:
                clean = honest.sanitize(text, self._known_text)
            except Exception:
                logger.exception("Sanitising a reply failed")
                clean = text
            if meta.get("addressed") and str(meta.get("pathway", "")).lower() == "slow":
                # Only the model's answer to a question -- a briefing's own "Good morning." is ASH's, not the model's filler.
                try:
                    clean = honest.strip_greeting(clean, self._recent_user[-1] if self._recent_user else "")
                except Exception:
                    logger.debug("greeting strip failed", exc_info=True)
            if meta.get("addressed") and str(meta.get("pathway", "")).lower() == "slow":
                try:                                                     # every claim traced to what ASH holds (groundcheck.py): about the person, about the machine, against what it holds
                    from .voice import groundcheck as _gc
                    _given = str(self._known_text() if callable(self._known_text) else self._known_text or "") + " " + " ".join(c.says for c in __import__("src.daemon.selfaware.capabilities", fromlist=["CAPS"]).CAPS)
                    # ASH's own lines are not what it was handed: the brain puts this very reply in working memory ("ash: ...") before it reaches here, and
                    # 6 Dec (live run) every chat reply -- "You sound exhausted ...", "A stack is a data structure ..." -- was found to be a copy of itself.
                    _handed = "\n".join(ln for ln in _given.splitlines() if not ln.startswith("ash: "))
                    # (what ASH says about its own abilities is in that list word for word: put there by the step above, it is not the model repeating it)
                    if not any(w == "denied something I can do" for w, _t in _steps) and _gc.is_echo(clean, _handed, self._recent_user[-1] if self._recent_user else ""):
                        logger.info("The model repeated what it was handed instead of answering: %r", clean[:100])
                        self.stats["echoed"] = self.stats.get("echoed", 0) + 1
                        clean = "I don't have a good answer to that one -- can you put it another way?"
                        _steps.append(("repeated what I was handed instead of answering", False))
                    _res = _gc.check(clean, _wm.KnowledgeBase(self).evidence(str(self._known_text() if callable(self._known_text) else self._known_text or ""), self._memory_has))
                    self._last_ground = _res.trace()
                    if _res.changed:
                        self.stats["ungrounded"] = self.stats.get("ungrounded", 0) + len(_res.dropped) + len(_res.flagged)
                        logger.info("Grounding: %s", _res.trace())
                        clean = _res.text
                        _steps.append(("left out what nothing you told me backs", True))
                except Exception:
                    logger.debug("grounding check failed", exc_info=True)
            if meta.get("addressed") and str(meta.get("pathway", "")).lower() == "slow" and getattr(self, "_ctx", None) is not None:
                clean = self._ctx.trim(clean)                          # a frustrated or tired person gets two plain sentences (context.py)
            if meta.get("addressed") and str(meta.get("pathway", "")).lower() != "slow" and getattr(self, "_ctx", None) is not None:
                try:                                                 # BMO: ASH's own mood shows in how a plain rule reply is said, never in what it says (personality.py)
                    from .voice import personality as _pers
                    if getattr(self, "_remarker", None) is None:          # the mood remarks; not _persona, which is the "be a pirate" voice (they collided)
                        self._remarker = _pers.Persona()
                    clean = self._remarker.flavor(clean, self._ctx.ash, self._ctx.user, self._ctx.room, str(meta.get("source", "answer")))
                except Exception:
                    logger.debug("personality failed", exc_info=True)
            if clean != text:
                logger.info("Took something out of a model answer: %r", text[:120])
                if not _steps:
                    _steps.append(("tidied the wording", False))
            text = clean.strip() or "I'm not sure how to help with that."
            if meta.get("addressed") and str(meta.get("pathway", "")).lower() == "slow":
                try:
                    text = repair_mod.strip_feelings(text)       # never an emotion sentence for an answer, repair mode or not (repair.py)
                except Exception:
                    logger.debug("feelings strip failed", exc_info=True)
            try:
                if self.repair is not None and meta.get("addressed") and self.repair.active(self.clock()):
                    short = repair_mod.shorten(text)         # a small model ignores "answer in a sentence": the reply is cut to one (repair.py)
                    if short != text:
                        logger.info("Repair mode: cut a model answer %r -> %r", text[:100], short)
                        self.repair.stats["nothing"] += short == repair_mod.NOTHING
                    text = short
            except Exception:
                logger.exception("Repair shortening failed")
        if text and self._capture is None:
            try:
                if (meta.get("addressed") and str(meta.get("pathway", "")).lower() == "slow"
                        and not meta.get("degraded")):
                    # The model is not to say it twice -- to the same question. What was just asked is the user's last line.
                    text = self.repeat.check(text, question=str(self._recent_user[-1]) if self._recent_user else "")
                else:
                    self.repeat.note(text)                  # a rule's line: said, but never trimmed
            except Exception:
                logger.exception("Repeat guard failed")
        if _steps and text and text != _raw:
            # What was changed is logged, and what is shown is what is said: the corrected line, with a short note of what was corrected. The model's own words stay in the log only.
            _say = [w for w, tell in _steps if tell]
            if self.remarks is not None:
                try:
                    self.remarks._write({"t": self.remarks.clock(), "kind": "correction", "pathway": str(meta.get("pathway", "")), "raw": _raw[:600], "final": text[:600], "steps": [w for w, _t in _steps]})
                except Exception:
                    logger.debug("correction log failed", exc_info=True)
            self._last_correction = {"raw": _raw, "final": text, "steps": [w for w, _t in _steps]}
            self.__dict__.setdefault("_corrections", []).append({"t": self.clock(), "raw": _raw[:300], "final": text[:300], "steps": [w for w, _t in _steps]})
            del self._corrections[:-50]
            if _say and meta.get("addressed") and "(Corrected:" not in text:
                text = text.rstrip() + " (Corrected: I " + _say[0] + ".)"
        if text and meta.get("outcome") != "thinking_cue" and meta.get("source") != "reminder":
            self._last_out = text
            self._last_out_at = self.clock()
        if text and meta.get("addressed") and meta.get("pathway") not in ("cue",) and meta.get("outcome") != "thinking_cue":
            # How each answer was made, for "how did you do today?": by a rule, or by the language model ("slow"); and corrected or not.
            import datetime as _dtm
            day = _dtm.date.fromtimestamp(self.clock()).isoformat()
            ds = self.__dict__.setdefault("_day_stats", {})
            if day not in ds:
                ds.clear()
                ds[day] = {"rule": 0, "model": 0, "corrected": 0}
            ds[day]["model" if meta.get("pathway") == "slow" else "rule"] += 1
            if _steps and text != _raw:
                ds[day]["corrected"] += 1
        if text and getattr(self, "control", None) is not None and hasattr(self.control, "note_said"):
            self.control.note_said(str(text))
        if self.remarks is not None and text:
            try:
                self.remarks.said(text, meta)
            except Exception:
                logger.exception("Remark log failed")
        if text and meta.get("pathway") != "explain" and meta.get("outcome") != "thinking_cue" and str(text).strip().lower() not in _WAIT_FILLERS:
            try:
                _wh = dict(self._last_why) if self._last_why else {}
                if meta.get("addressed"):                     # the concepts of this line and of this answer, and how the line was read: held for the turn, said when asked why (conceptual.py)
                    try:
                        from .memory import conceptual as _cn
                        _u = _cn.Understanding(self)
                        _said = str(self._recent_user[-1]) if self._recent_user else ""
                        self._turn = _u.link(_said, str(text))
                        _wh["concepts"] = _cn.describe(self._turn)
                        _rdx = getattr(self, "_last_reading", None)
                        if _rdx is not None and getattr(_rdx, "text", "") == _said:
                            _wh.setdefault("read", _rdx.brief())
                        if getattr(self, "_frame", None) is not None:
                            _wh.setdefault("frame", self._frame.trace())
                    except Exception:
                        logger.debug("turn concepts failed", exc_info=True)
                self._why_hist.append((text, _wh or None))      # why each thing was said: "why the one before it"
            except Exception:
                pass
        if self.context is not None and text and self._capture is None and meta.get("outcome") != "thinking_cue":
            try:
                self.context.said(text)
            except Exception:
                logger.exception("Context failed")
        if self.storybook is not None and text and self.storybook.waiting and meta.get("addressed"):
            try:
                self.storybook.told(text)                # the part of the story just told
            except Exception:
                logger.exception("Storybook failed")
        if self.speech is not None and text:
            try:
                self.speech.said(text, meta)
                if meta.get("addressed") and text and str(meta.get("outcome", "")) != "thinking_cue":
                    self._speech_pause(str(meta.get("spoken") or text), self.clock())
                spoken = self.speech.spoken_form(text, meta)
                if spoken is not None:
                    meta = {**meta, "spoken": spoken}     # said short, shown in full
            except Exception:
                logger.exception("Speech control failed")
        if text and self._waiters and meta.get("outcome") != "thinking_cue":
            with self._waiters_lock:
                _h = getattr(self, "_handling", None)
                for q in list(self._waiters):
                    q.put((text, meta, id(_h) if _h is not None else None))
        lx = getattr(self, "lexicon", None)
        if text and lx is not None and lx.words:
            said_as = lx.apply(str(meta.get("spoken") or text))
            if said_as != str(meta.get("spoken") or text):
                meta = {**meta, "spoken": said_as}            # the voice gets the respelling; the screen keeps the word as written (lexicon.py)
        if text and meta.get("addressed"):
            self._last_said_pair = (str(text), str(meta.get("spoken") or text))      # what was shown and what was said out loud, for 'why do you write something different than you say'
        return self._sink(text, meta)


    def start(self):
        self._hint_the_microphone()
        try:
            from .runtime import route_tuner
            route_tuner.overlay(self)                       # loads the overlay and logs one line saying the tuner is there, and with what
        except Exception:
            logger.exception("Route tuner could not be loaded")
        if self.wonder is not None:
            self.wonder.memory_scan = self._user_sentences
        # Clear the stop flag *before* the already-alive check, not only in
        # the branch that spawns a new thread. If the previous ash-ambient
        # thread is still blocked inside a slow synchronous call (an
        # in-flight LLM request -- see the module docstring: _respond() runs
        # on this thread directly, nothing is spawned per response) then a
        # watchdog restart's stop() already set this flag and timed out its
        # join() without actually stopping anything. Leaving it set here
        # silently arms a time bomb: the stuck thread is still running the
        # exact same loop with the exact same flag object, so the moment its
        # current tick finally finishes and it re-checks the flag, it would
        # see "stop" and exit for good -- which is exactly what looked like
        # "ashd answered, then the whole process just exited": the daemon
        # was not killed, its one and only ambient thread quietly honored a
        # restart request that was issued minutes earlier.
        self._stop.clear()
        if self._thread and self._thread.is_alive():
            logger.warning(
                "Ambient runtime start() called while the previous ash-ambient "
                "thread is still running -- most likely still blocked in a slow "
                "call (e.g. an LLM request) that a watchdog restart could not "
                "actually interrupt (Python cannot force-kill a thread). Leaving "
                "it in place rather than spawning a second one; it will resume "
                "ticking normally once that call returns."
            )
            return
        self.started_at = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True, name="ash-ambient")
        self._thread.start()
        if self._lane is None or not self._lane.is_alive():
            self._lane = threading.Thread(target=self._lane_loop, daemon=True, name="ash-lane")
            self._lane.start()
        logger.info("Ambient runtime started")

    def restart_loop(self, timeout: float = 3.0):
        """The watchdog's restart: ask the loop to end, wait a little, start it again. Nothing of a shutdown -- no nap, no saves, no
        sensors closed. (start() leaves a thread that is still stuck in a slow call where it is.)"""
        logger.info("Ambient loop restarting")
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=timeout)
        self.start()

    def stop(self, timeout: float = 5.0):
        logger.info("Ambient runtime stopping")
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=timeout)
        if self._presence_exec is not None:                  # never wait on a detector that may be stuck
            try:
                self._presence_exec.shutdown(wait=False, cancel_futures=True)
            except Exception:
                logger.exception("Presence worker shutdown failed")
            self._presence_exec = None
        self.journal.flush()
        if self.crashwatch is not None:
            try:
                self.crashwatch.shutdown()             # a clean stop: not the machine going down with it
            except Exception:
                logger.exception("Crash watch shutdown failed")
        if self.activity is not None:
            try:
                # A stretch still open is real time the user spent: close it
                # where it last had them, and write the file.
                self.activity.tick(self.clock(), idle_s=1e9)
                self.activity.save(force=True)
            except Exception:
                logger.exception("Could not flush activity memory")
        try:                                                 # the last thing learned is consolidated before it is written down
            if getattr(self, "brain", None) is not None and hasattr(self.brain, "nap"):
                self.brain.nap()
        except Exception:
            logger.warning("Consolidation on stop failed", exc_info=True)
        self._mind_state_save()
        try:                                                 # 8 Dec: the where-engine saved every 25 events only, so the last stretch was lost at stop
            lk = getattr(self, "_temlink", None)
            if lk is not None:
                lk.save()
        except Exception:
            logger.warning("Saving the where-engine on stop failed", exc_info=True)
        self._save_learning()
        try:
            self.corpus.flush()
        except Exception:
            logger.debug("corpus flush failed", exc_info=True)
        self.periphery.close_all()
        logger.info("Ambient runtime stopped. %s", self.stats)

    def _save_learning(self):
        """What the brain has learned is written on a clean stop, not only in the sleep phase -- which a PC that is gamed
        on, or restarted by Windows, rarely reaches, so the learning was lost on every restart."""
        b = getattr(self, "brain", None)
        if b is None:
            return
        for name, fn in (("concept network", lambda: b.concepts.net.save() if getattr(b, "concepts", None) is not None else None),
                         ("system 1", lambda: b.system1.save()),
                         ("predictive model", lambda: b.predictive.save()),
                         ("request history", lambda: b.sensory.save_requests())):
            try:
                fn()
            except Exception:
                logger.warning("Could not save the %s on stop", name, exc_info=True)

    def alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def ask(self, text: str, timeout: float = 240.0) -> Optional[Dict[str, Any]]:
        """Say something to ASH the way a person typing in the console would, and wait for the answer.

        The event goes through the loop like any other -- the attention gate, the lane, the rules, "never mind" -- and the
        answer comes back through the same sink as everyone else's. `ashctl say` used to call the brain directly from the
        control thread: at the same time as the loop, past every rule, with a brain that is not thread-safe.
        Returns {"text", "pathway"}, or None if nothing was said in `timeout` seconds."""
        import queue as _queue
        q: Any = _queue.Queue()
        with self._waiters_lock:
            self._waiters.append(q)
        try:
            _mine = SensorEvent(source="console", modality=Modality.TEXT, text=str(text), addressed=True,
                                salience=0.9, urgency=0.6)
            self.submit(_mine)
            end = time.time() + timeout
            while True:
                left = end - time.time()
                if left <= 0:
                    return None
                try:
                    said, meta, hid = q.get(timeout=min(left, 1.0))
                except _queue.Empty:
                    continue
                if hid is not None and hid != id(_mine):
                    continue                           # said while another line was being handled
                if hid is None and id(_mine) not in getattr(self, "_handled_ids", ()) and self._handling is not None and self._handling is not _mine:
                    continue                           # a background job's word, while another line is in hand
                return {"text": said, "pathway": str(meta.get("pathway") or "slow")}
        finally:
            with self._waiters_lock:
                if q in self._waiters:
                    self._waiters.remove(q)

    # ------------------------------------------------------------------
    # Queue
    # ------------------------------------------------------------------
    def submit(self, event):
        """Sensors and external callers push events here."""
        with self._qlock:
            if len(self._queue) >= self.cfg.queue_limit:
                # Drop the least salient rather than the oldest.
                victim = min(range(len(self._queue)),
                             key=lambda i: (self._queue[i].addressed,
                                            self._queue[i].urgency,
                                            self._queue[i].salience))
                if (self._queue[victim].salience < event.salience
                        or event.addressed or event.urgency > 0.5):
                    del self._queue[victim]
                    self.stats["dropped"] += 1
                else:
                    self.stats["dropped"] += 1
                    return
            self._queue.append(event)

    def _drain(self) -> List:
        with self._qlock:
            out = list(self._queue)
            self._queue.clear()
        # Addressed speech first, then by urgency. A queued question should
        # not wait behind eleven window switches.
        return sorted(out, key=lambda e: (not e.addressed, -e.urgency, e.ts))

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def _run(self):
        while not self._stop.is_set():
            t0 = time.time()
            try:
                self._tick()
            except Exception:
                self.stats["errors"] += 1
                logger.exception("Ambient tick failed")
            self.last_tick = time.time()
            self.stats["ticks"] += 1

            elapsed = time.time() - t0
            self._stop.wait(max(0.05, self.cfg.tick_seconds - elapsed))


    def _tick(self):
        now = time.time()

        if self.crashwatch is not None:
            try:
                self.crashwatch.heartbeat()            # "ASH was running now", written at most once a minute
            except Exception:
                logger.exception("Crash watch heartbeat failed")
        if self.privacy.paused:
            self._enforce_privacy()

        # 1. Poll due sensors.
        for sensor in list(self.periphery.sensors.values()):
            if not sensor.due(now):
                continue
            if not self.privacy.allows(sensor):
                sensor.last_read = now   # keep it from stampeding on resume
                continue
            for ev in sensor.poll():
                self.privacy.scrub_event(ev)
                self.submit(ev)

        self._say_later()

        # 2. Process.
        events = self._drain()
        if getattr(self, "_frag", None) is not None:
            events = self._frag.feed(events, now, lambda e: str(getattr(e, "source", "") or "").lower() == "mic" and not (getattr(e, "meta", None) or {}).get("guest"))      # a thought said in two breaths is one line (fragments.py)
        responded_before = self.stats["responded"]
        for i, ev in enumerate(events):
            self._rest = events[i + 1:]
            self.stats["events"] += 1
            try:
                self._handle(ev)
            except Exception:
                self.stats["errors"] = self.stats.get("errors", 0) + 1
                logger.exception("Handling an event failed (%s: %r)", getattr(ev, "source", "?"),
                                 str(getattr(ev, "text", ""))[:60])
        self._rest = []

        # 2b. Carry on a plan, one step per tick, but never on a tick where
        # the brain just answered someone: that answer already replaced it.
        if self.stats["responded"] == responded_before:
            self._advance_plan()

        # 2c. Speak up at a free moment or when stuck, and count the remarks
        # nobody reacted to.
        self._social_step(self.clock())

        # 3. Housekeeping.
        self._update_busy()
        self._maybe_sleep(now)


    def _social_step(self, now: float, idle_s: Optional[float] = None):
        if not getattr(self, "_restart_checked", False):
            self._restart_checked = True
            self._welcome_if_new()
            self._back_from_restart()
            self._apply_dial()
            self._apply_voice()
        self._timed_restore(now)
        self._refresh_about_you(now)
        self._model_notice()
        if self.governor is not None:
            try:
                ch = self.governor.tick(now)
                try:
                    hot = float(self._memory_percent()) >= 95.0           # 99% memory made a model call run 160 s, past the 90 s cap, while "squeezed" had not been called
                except Exception:
                    hot = False
                want = bool(getattr(self.governor, "squeezed", False)) or hot or ch == "squeezed"
                if ch == "relaxed" and not hot:
                    want = False
                if want != getattr(self, "_cap_on", False):
                    self._cap_on = want
                    self._llm_timeout_cap(want)
                self._memory_notice(now)
            except Exception:
                logger.exception("Resource governor failed")
        self._unload_when_idle(now)
        self._keep_model_warm(now)
        ses = getattr(self, "_brain_session", None)
        if ses is not None and not self.privacy.paused:                  # a pause in a brainstorm: at most one offer of a plan (brainstorm.py)
            try:
                offer = ses.tick(now)
                if offer:
                    self._plan_pending = (ses.topic or "brainstorm", ses.steps(), now)
                    from src.senses.base import Modality, SensorEvent
                    self.submit(SensorEvent(source="flow", modality=Modality.TEXT, text=offer, salience=0.6, urgency=0.3, ts=now, persistable=False,
                                            meta={"offer": "brainstorm", "offer_strength": 0.6, "say": offer, "topic": "brainstorm"}))
            except Exception:
                logger.exception("Brainstorm tick failed")
        asked = getattr(self, "_shutdown_asked", None)
        if asked is not None and not getattr(self, "_shutdown_nudged", False) and 20.0 <= now - asked <= 90.0:
            # "Shut ASH down completely? Say yes" went unanswered for 42 s and then 'ye' went to the model: one reminder at 20 s.
            self._shutdown_nudged = True
            # 26 Nov: "Restart yourself" -> "Restart ASH?" -> 20 s later "Still want me to shut down?": the nudge names what was asked.
            self._speech_say("Still want me to restart? Say yes, or ignore me and I'll stay." if getattr(self, "_restart_wanted", False)
                             else "Still want me to shut down? Say yes, or ignore me and I'll stay.", "control")
            address.conversation.note_ash_spoke(self.clock(), asked=True)       # a spoken "yes" answers it
        if now - getattr(self, "_others_at", 0.0) >= 60.0:
            self._others_at = now
            self._known_others()
        qu = getattr(self, "_quiet_until", None)
        if qu is not None and now >= qu:
            self._quiet_until = None
            if self.gate.mute_epoch != getattr(self, "_quiet_epoch", self.gate.mute_epoch):
                # Muted again since (a console Mute, 'go to sleep'): that one has no timer, and the hour running out must not undo it.
                logger.info("Quiet time is over; staying muted (muted again since it began)")
            else:
                self.gate.mute(False)           # "quiet till 9" ended: back, without announcing it
                logger.info("Quiet time is over; unmuted")
        try:
            if self.reactions is not None:
                self.reactions.expire(now)
            if idle_s is None:
                idle_s = self._idle_seconds()
            self._idle_now = idle_s
            # Each step on its own: one that keeps failing (a reminders file on a full disk, say) used to stop everything
            # after it every second -- the calendar, the crash watch, free moments -- and was reported as "internal errors".
            self._step("availability", self._availability, now, idle_s)
            self._step("occasion", self.occasion.tick, now, idle_s)
            self._step("game mode", self._game_step, now)
            if self.dwell is not None and idle_s is not None:
                self._step("dwell", self._dwell_step, now, idle_s)
            self._step("triggers", self._trigger_step, now)
            self._step("growth", self._growth_step, now, idle_s)
            if self.activity is not None:
                try:
                    self.activity.tick(now, idle_s)
                except Exception:
                    logger.exception("Activity memory failed on a tick")
            if self.routines is not None:
                try:
                    self.routines.tick(now)
                except Exception:
                    logger.exception("Routines failed on a tick")
            self._step("watches", self._watch_step, now)
            self._step("reminders", self._reminder_step, now)
            self._step("presence", self._presence_step, now)
            if self.scene_watch is not None:
                try:
                    self.scene_watch.step(now)
                except Exception:
                    logger.exception("Camera-change watching failed on a tick")
            self._step("situation", self._nudger_step, now, idle_s)
            if self.cfg.nudger and now - getattr(self, "_jv_at", 0.0) >= 30.0:
                self._jv_at = now
                from . import jarvis
                self._step("anticipation", jarvis.anticipate_step, self, now, idle_s)
            self._step("toasts", self._toast_step, now)
            self._step("life", self._life_steps, now)
            self._step("skill triggers", self._skill_trigger_step, now)
            self._step("life presence", self._life_presence_step, now)
            self._step("study", self._study().tick, now, idle_s)
            self._step("scheduled pipes", self._pipe_schedule_step, now)
            self._step("deferred questions", self._deferred_step, now)
            self._step("tips", self._tip_step, now)
            self._step("speech pause", self._speech_pause_step, now)
            self._step("teach", self._teach_step, now)
            self._step("limits", self._limit_step, now)
            self._step("download offer", self._download_offer_step, now)
            self._step("guard", self._guard_step, now)
            self._step("compose", self._compose_step, now)
            self._step("feelings", self._feelings_step, now)
            if self.kids is not None and self.kids.time_up(now):
                try:
                    self.response_sink("Kids mode time is up! Time for a break -- go and find a grown-up.",
                                       {"addressed": False, "source": "kids", "attention": None, "pathway": "wonder",
                                        "outcome": "kids"})
                except Exception:
                    logger.exception("Kids mode time-up line failed")
            if self.filesearch is not None and not self.privacy.paused:
                try:
                    self.filesearch.refresh(now)            # in the background, at most once an hour
                except Exception:
                    logger.exception("File index refresh failed")
            if self.weather is not None:
                try:
                    self.weather.refresh(now)
                except Exception:
                    logger.exception("Weather refresh failed")
            if self.inbox is not None:
                try:
                    self.inbox.refresh(now)
                except Exception:
                    logger.exception("Inbox refresh failed")
            if self.weekly is not None:
                try:
                    self.weekly.save()
                except Exception:
                    logger.exception("Weekly save failed")
            if self.crashwatch is not None:
                try:
                    self.crashwatch.refresh(now)
                except Exception:
                    logger.exception("Crash watch failed")
            if self.cheer is not None:
                try:
                    self.cheer.tick(now)
                except Exception:
                    logger.exception("Celebrations failed on a tick")
            if self.care is not None:
                try:
                    self.care.tick(now, idle_s)
                except Exception:
                    logger.exception("Caring nudges failed on a tick")
            if self.calendar is not None and now - self._calendar_at >= 60.0:
                self._calendar_at = now
                try:
                    self.calendar.refresh(now)
                except Exception:
                    logger.exception("Calendar refresh failed")
            if self.focus is not None:
                self._step("focus", self._focus_tick, now)
                if self.focus.active(now):
                    # Keep the flow detector's picture current, but say nothing.
                    if self.flow is not None and idle_s is not None:
                        for offer in self.flow.poll(idle_s, now):
                            self.focus.hold(str((offer.meta or {}).get("offer", "remark")))
                    return
            if self._briefing_step(now, idle_s):
                return
            if self.flow is None:
                self._wonder_step(now, idle_s)
                return
            if idle_s is None:
                return                   # no way to tell when they pause: say nothing
            for offer in self.flow.poll(idle_s, now):
                if (offer.meta or {}).get("offer") == "free_moment":
                    # A pause after real work: the moment for whatever has
                    # been saved up. A question beats "you worked a while".
                    self._free_until = now + (self.wonder.cfg.free_moment_s if self.wonder else 180.0)
                    if (self._briefing_step(now, idle_s) or self._moment_step(now, idle_s)
                            or self._wonder_step(now, idle_s)):
                        continue
                self.stats["offers"] += 1
                self.submit(offer)
            if not self._moment_step(now, idle_s):
                self._wonder_step(now, idle_s)
        except Exception:
            self.stats["errors"] += 1
            logger.exception("Social step failed")

    def _step(self, name: str, fn, *args):
        """Run one part of the tick; if it raises, say so (once a minute per part) and carry on with the rest."""
        try:
            return fn(*args)
        except Exception:
            t = self.clock()
            seen = self.__dict__.setdefault("_step_failed", {})
            first, last = seen.get(name, (0.0, 0.0))
            if t - last >= 60.0:
                logger.exception("%s failed on a tick (it will be tried again)", name.capitalize())
            if t - first >= 600.0:                  # one count per part per ten minutes, so a stuck part is not an "internal error" a second
                self.stats["errors"] = self.stats.get("errors", 0) + 1
                first = t
            seen[name] = (first or t, t)
            return None


    def _meant_for_ash(self, ev) -> bool:
        """Typed, or said to ASH (by name, or in a conversation with it) --
        not speech overheard from a video, a call or the room. What opens,
        closes or switches things acts only on this."""
        if str(getattr(ev, "source", "") or "").lower().removeprefix("sim:") == "console":
            return True
        if getattr(ev, "addressed", False):
            return True
        addr = (getattr(ev, "meta", None) or {}).get("address") or {}
        if addr.get("likely"):
            return True
        try:                                                      # ASH just asked "is that right / keep them?": a short yes or keep is the answer even when the microphone thought it was the room (2 Dec 13:33: 'It is, yes.' 'Keep them.' x3 dropped)
            pl = getattr(self, "_learn_pending", None)
            if pl and self.clock() - pl[1] <= 90.0:
                from .nlu import yesno
                t = str(getattr(ev, "text", "") or "")
                if len(t.split()) <= 6 and (yesno.is_yes(t) or yesno.is_keep(t)):
                    return True
        except Exception:
            pass
        return False


    def _is_guest(self, ev) -> bool:
        return bool((getattr(ev, "meta", None) or {}).get("guest"))

    def _may_confirm(self, ev, now: float) -> bool:
        """A bare "yes" that answers a question ASH just asked: the user's, in the conversation that question opened --
        never a guest's voice, never speech from a video or the room."""
        return (not self._is_guest(ev)) and (self._meant_for_ash(ev) or address.conversation.openness(now) > 0.2)


    def chooser(self, name: str, seeds, accept: float = 0.6, margin: float = 0.05):
        """The learned decider called `name` (chooser.py), made once; None when there is no sentence encoder, and then the caller's rules
        stand. What it learns from corrections is kept in chooser_dir."""
        if not hasattr(self, "_choosers"):
            self._choosers = {}
        c = self._choosers.get(name)
        if c is None and self.cfg.chooser_embed is not None:
            from .nlu.chooser import Chooser
            path = os.path.join(self.cfg.chooser_dir, f"{name}.json") if self.cfg.chooser_dir else None
            c = self._choosers[name] = Chooser(name, self.cfg.chooser_embed, seeds, path=path, accept=accept, margin=margin)
        return c


    def _handle(self, ev):
        """Handle one event. While it runs, whatever ASH says is tagged with it, so a caller of ask() gets the answer to ITS line and not a late one from a background lookup."""
        self._handling = ev
        try:
            return self._handle_event(ev)
        finally:
            self._handling = None
            done = self.__dict__.setdefault("_handled_ids", [])
            done.append(id(ev))
            del done[:-50]

    def _handle_event(self, ev):
        self.journal.append(ev)
        now = self.clock()

        if getattr(ev, "addressed", False):
            # Holds the exchange open from the user's side, so a second
            # sentence arriving before ASH has answered the first still reads
            # as part of the same conversation.
            address.conversation.note_user_turn(now)

        try:                                          # every input is typed first (percept.py): what kind of thing arrived, whether it is meant for ASH, what it expects back
            from .nlu import classified_input as _ci
            self._classified_input = _ci.attach_evoked_concepts(_ci.classify_input(ev, True if self._user_source(ev) and self._meant_for_ash(ev) else None), self.brain)
        except Exception:
            self._classified_input = None
        try:                                          # ASH at this instant (moment.py): taken before any rule runs, so every part below reads the same facts
            from .companion.moment import Moment as _Moment
            self.moment = _Moment.capture(self, ev, now)
        except Exception:
            logger.exception("moment capture failed")
            self.moment = None
        self._reaction = None
        self._repair_hear(ev, now)
        if self._user_source(ev) and getattr(ev, "text", ""):
            once = collapse_repeats(str(ev.text))
            if once != ev.text:                              # "Stop, stop, stop, stop." is "Stop." (it was read as a four-step plan)
                ev.meta = dict(getattr(ev, "meta", None) or {}, heard_as=str(ev.text))
                ev.text = once
            self._recent_user.append(str(ev.text))
            self._last_user_at = now
            lec = getattr(self, "_lecture", None)
            if lec is not None:                           # JARVIS 18: only while the person asked for lecture notes, only what the microphone heard that was not said to ASH, in memory until the end
                try:
                    if self.privacy.paused or lec.expired(now):
                        self._lecture = None
                    elif str(getattr(ev, "source", "")).lower().removeprefix("sim:") in ("microphone", "voice") and not self._meant_for_ash(ev):
                        lec.add(str(ev.text), now)
                except Exception:
                    logger.debug("lecture capture failed", exc_info=True)
            try:
                if len(str(ev.text).split()) >= 4 and not self.privacy.paused:
                    self._said_log.append(str(ev.text).strip())
            except Exception:
                pass
            try:
                tt = str(ev.text).strip()
                if (self._user_source(ev) and len(tt.split()) >= 5 and not tt.endswith("?")
                        and not re.match(r"^(?:what|who|why|how|when|where|which|can|could|do|does|did|is|are|tell|show|open|look|search|play)\b", tt, re.I)):
                    self._told.append((time.time(), tt[:140]))
            except Exception:
                pass
            if self.feelings is not None and self._meant_for_ash(ev) and not (getattr(ev, "meta", None) or {}).get("guest"):
                try:
                    self.feelings.hear(str(ev.text), now)
                except Exception:
                    logger.exception("Feelings failed on a line")
            if self.fun is not None and self._meant_for_ash(ev) and not (getattr(ev, "meta", None) or {}).get("guest"):
                try:
                    self.fun.heard(str(ev.text), getattr(self, "_last_out", None), self._last_out_at, now)
                except Exception:
                    logger.exception("Fun failed on a line")
        if self.voice is not None and self._voice_step(ev, now):
            return
        guest = bool((getattr(ev, "meta", None) or {}).get("guest"))
        if self.flow is not None:
            self.flow.observe(ev, now)
        if getattr(ev, "source", "") == "now_playing":
            self._track_playing(ev)
            self._played(ev, now)
        elif getattr(ev, "source", "") == "browser_tabs":
            m = getattr(ev, "meta", None) or {}
            self.occasion.page(str(m.get("category") or ""), now, stopped=(m.get("event") == "stopped"))
        elif getattr(ev, "source", "") == "active_window":
            m = getattr(ev, "meta", None) or {}
            self.occasion.window(str(m.get("process") or ""), now, blocked=bool(m.get("blocked")))
            if not m.get("blocked") and not m.get("private"):
                try:
                    self._presence().apps.see(str(m.get("process") or ""))
                except Exception:
                    pass
                try:
                    _ctl = getattr(self, "control", None)
                    if _ctl is not None and hasattr(_ctl, "window_changed"):
                        _ctl.window_changed(str(m.get("process") or ""))
                    _lk = self._tem_link() if not self.privacy.paused else None
                    if _lk is not None:
                        _r = _lk.window(str(m.get("process") or ""), str(m.get("project") or ""))
                        _lk.day(now, str(m.get("process") or "").lower().removesuffix(".exe"))     # the day map: what is open at which hour (it was never fed)
                        if _r and _r.get("surprise") is not None:
                            self._tem_surprise(float(_r["surprise"]))
                except Exception:
                    logger.debug("app map failed", exc_info=True)
            if self.dwell is not None:
                self.dwell.window(str(m.get("process") or ""), str(m.get("subject") or ""), str(m.get("project") or ""), now,
                                  private=bool(m.get("private")), blocked=bool(m.get("blocked")))
        if getattr(ev, "source", "") == "screenshot":
            try:
                m = getattr(ev, "meta", None) or {}
                if m.get("on_screen") and not m.get("blocked") and not m.get("private"):
                    self._life().screen.add(str(m.get("on_screen")), str(m.get("process") or ""), str(m.get("subject") or m.get("title") or ""), now)
            except Exception:
                logger.debug("screen memory failed", exc_info=True)
        if self.activity is not None:
            try:
                self.activity.observe(ev, now)
            except Exception:
                logger.exception("Activity memory failed on an event")
        try:
            self._coact_observe(ev, now)
        except Exception:
            logger.debug("co-activation failed on an event", exc_info=True)
        if self.routines is not None:
            try:
                self.routines.observe(ev, now)
                self._habit_offer(now)
            except Exception:
                logger.exception("Routines failed on an event")
        if (self.followups is not None and not guest and getattr(ev, "source", "") != "flow"
                and self.followups.hears(getattr(ev, "source", ""))):
            try:
                before = set(self.followups.items)
                self._wonder_learn(self.followups.observe(getattr(ev, "text", "") or "", now))
                for fid in set(self.followups.items) - before:
                    f = self.followups.items[fid]
                    self.undo.push(f"noting {f.what}", lambda fid=fid: self.followups.dismiss(fid), now)
            except Exception:
                logger.exception("Follow-ups failed on an event")
        if self.reactions is not None:
            try:
                self._reaction = self.reactions.on_user_event(ev, now)
            except Exception:
                logger.exception("Reading the reaction failed")
        self._ask_res = None
        if self.asks is not None and self._user_source(ev) and getattr(ev, "text", "") and getattr(ev, "source", "") != "flow":
            try:
                from src.senses.mic import MicrophoneSensor
                # Said to ASH, or said while the exchange ASH just opened with its question is still open.
                self._ask_res = self.asks.hear(MicrophoneSensor.strip_address(str(ev.text)), now,
                                               addressed=self._meant_for_ash(ev), guest=guest,
                                               exchange_open=address.conversation.openness(now) > 0.3)
            except Exception:
                logger.exception("Settling an ask failed")

        # "Stop" / "shh" while ASH is talking: cut it off, say nothing back.
        # Before the game, the music and the questions: while ASH is talking,
        # a "stop" is for the talking.
        if guest and self._guest_action(ev):
            return          # before the voice commands: a guest cannot turn the mic, camera or ASH off
        if self.speech is not None and self._speech_step(ev, now):
            return

        # The rules, on the line as it was said. If none takes it and it was meant for ASH, the same rules again on
        # the line cleaned up, spelled right, or as the command it is closest to -- in well under a millisecond, and
        # never by the model. See src/daemon/nlu/commands.py.
        if self._did_you_mean_step(ev, now):
            return
        try:
            from .nlu import followup as _fu
            _t0 = str(getattr(ev, "text", "") or "").strip()
            if _t0 and self._user_source(ev) and _fu.kind(_t0) is None and (getattr(ev, "meta", None) or {}).get("read_as") != "again":
                self._phrase_step(_t0, now)
                self._prev_line_before = getattr(self, "_prev_line", None)      # the line before this one, for "give me an example" (this line is the follow-up, not the topic)
                self._prev_line = (_t0, now)               # what "what about now" and "what does that mean" refer to (with the last thing said)
                try:                                        # M1/M2: read the line, and keep what the conversation is about
                    from .nlu import comprehend, topicstack
                    if getattr(self, "_tstack", None) is None:
                        self._tstack = topicstack.Stack(clock=lambda: self.clock())
                    try:
                        from .nlu.commands import english_words
                        _words = english_words()
                    except Exception:
                        _words = set()
                    if not (getattr(ev, "meta", None) or {}).get("knowing_done"):
                        self.brain.learned_note = ""               # what was just learned belongs to the line it was learned for
                    _rd = self._last_reading = comprehend.read(_t0, addressed=self._meant_for_ash(ev), stack=self._tstack.topics(), knows=self._knows_concept,
                                                               everyday=lambda w, _w=_words: w.lower() in _w)
                    if _rd.act not in ("chatter", "feeling", "correction", "praise", "keep", "why") and _rd.focus:
                        _before = self._tstack.topics()
                        self._tstack.push(_rd.focus, _rd.act, (_rd.stance or {}).get("claim", ""))
                        try:
                            from .nlu.turnstate import _PRONOUN_Q
                            if _rd.act != "command" and not _PRONOUN_Q.match(_t0 or ""):
                                self._wmem().put("topic", _rd.focus)      # what "it" and "that" point to next (situation.py)
                        except Exception:
                            logger.debug("working memory failed", exc_info=True)
                        try:
                            _lk = self._tem_link() if self._meant_for_ash(ev) and not self.privacy.paused and _rd.act != "command" and not self._heard_doubtful(ev) else None
                            if _lk is not None:
                                _emb = getattr(self.cfg, "chooser_embed", None)
                                _lk.topic(_rd.focus, _before, vec=(_emb([_rd.focus])[0] if _emb is not None else None))
                        except Exception:
                            logger.debug("topic map failed", exc_info=True)
                    self._topic_stack = self._tstack.topics()
                    if _rd.act == "command" and self._meant_for_ash(ev) and not self.privacy.paused:
                        _mc = re.match(comprehend._LEAD + r"(?:please\s+)?(\w+)", _rd.text, re.I)
                        if _mc:
                            from . import coactivate
                            self.coact.note(coactivate.say_token(_mc.group(1), _rd.about[0] if _rd.about else ""), now)   # E0: what was asked for is an event too
                    if self._meant_for_ash(ev) and not self.privacy.paused:
                        try:                                        # the person's line is the truth about the last answer; then the guesses for this one
                            from .devices import ctlmore as _cm
                            _prev_line = self.misslog._prev_text
                            _settled = self.misslog.settle(_t0, _rd.act, now, kind=_cm.kind(_t0) or "")
                            if _settled is not None:
                                self._handler_reward(_prev_line, str(_settled.get("route", "")), bool(_settled.get("bad")))
                            self.misslog.open(_rd.act, list(_rd.about or ([_rd.focus] if _rd.focus else [])), now)
                            if self.missdrive is not None:
                                self.missdrive.maybe_ask(now)
                                if len(self.misslog.turns) % 10 == 0:
                                    from .learn import missdrive as _md
                                    _md.write_cases(self.misslog, os.path.join(os.path.dirname(self.cfg.misslog_path), "cases.json"))
                        except Exception:
                            logger.debug("miss log failed on a line", exc_info=True)
                    try:                                            # the frame: what the line asks ASH to do and what that needs, against what is available now (frame.py)
                        from .nlu import frame as _fr
                        _have = set(self.moment.self_.capabilities) if self.moment is not None else set()      # what the sensor registry says is active, minus what privacy took away
                        self._frame = _fr.build(getattr(self, "_classified_input", None), _rd.act, _t0, _have)
                    except Exception:
                        self._frame = None
                    if self.moment is not None:
                        self.moment = self.moment.refresh_turn(self, ev, now)       # the reading and the frame belong to this line now
                    if _rd.act in ("hypothesis", "statement", "question") and _rd.focus and not self.privacy.paused and (self._meant_for_ash(ev) or now - float(getattr(self, "_last_out_at", 0.0) or 0.0) <= 90.0):
                        from .memory import claims as _cl
                        for _sent in _cl.sentences(_t0):                  # M4: what is said is kept as a claim about its subject, apart from the questions asked after it
                            if len(_sent.split()) >= 5 and (_rd.act != "question" or re.search(r"\b(?:i|i'm|i've|my|we|our)\b", _sent, re.I)):
                                self._claims().add(_sent, topic=_rd.focus, kind="belief" if _rd.act == "hypothesis" else "fact",
                                                   strength=float((_rd.stance or {}).get("strength", 0.65)), polarity=int((_rd.stance or {}).get("polarity", 1)))
                                try:
                                    from .memory import mindlink
                                    mindlink.link_claim(self.graph, _rd.focus, _sent, list(self._learn_store().items))
                                except Exception:
                                    pass
                    if _rd.act in ("hypothesis", "opinion") and _rd.gaps and self._meant_for_ash(ev) and not self.privacy.paused:
                        from .memory import mindlink
                        g = mindlink.offer_gaps(_rd.gaps, None, asked=getattr(self, "_gap_asked", ()))
                        if g:                                          # a belief is never looked up by itself: the subjects ASH holds nothing on are OFFERED (on the conversation card; 'yes' looks them up)
                            self._gap_offer = (g, now)
                            self._gap_asked = list(getattr(self, "_gap_asked", ()))[-9:] + [g]
                    if self._meant_for_ash(ev):                  # M3: what the model is told about this line (a belief, "what do you think?"); nothing for a plain question or a command
                        from .memory import mindbrief, knowabout
                        _parts = knowabout.gather(self, _rd.focus) if _rd.focus and _rd.act in ("hypothesis", "opinion", "question") else []
                        self.brain.briefing_note = mindbrief.build(_rd, self._topic_stack, self._tstack.claim(), _parts, _rd.gaps)
                        try:                                        # the context every answer reads (context.py): the person's mood, ASH's own, the room, the forecast, the needs -- and what follows by rule
                            from .nlu import answerctx as _ctxm
                            self._ctx = _ctxm.build(_t0, list(_rd.gaps or []), list(self._recent_user)[-9:-1], self.misslog, self.feelings, now, _rd.act, list(_rd.about or ([_rd.focus] if _rd.focus else [])))
                            _cn = self._ctx.note()
                            if _cn:
                                self.brain.briefing_note = (str(self.brain.briefing_note or "") + " " + _cn).strip()
                            _fl = self._frame.line() if getattr(self, "_frame", None) else ""
                            if _fl:                                   # something this request depends on is not available now: say so, never guess
                                self.brain.briefing_note = (str(self.brain.briefing_note or "") + " [Tell the person plainly: " + _fl + "]").strip()
                        except Exception:
                            logger.debug("context failed on a line", exc_info=True)
                        _pn = self._project_note(now)
                        if _pn:                                       # what they said they are working on, and what it is for (4 Dec: 'the diagram' without 'for my NoSQL class')
                            self.brain.briefing_note = (str(self.brain.briefing_note or "") + " " + _pn).strip()
                        try:                                          # the words the person defined, in this line: theirs, not a guess (5 Dec 10:44: ARM = 'Advanced Micro Devices')
                            _tn = mindbrief.terms_note(self._told_terms(_t0))
                            if _tn:
                                self.brain.briefing_note = (self.brain.briefing_note + " " + _tn).strip()
                        except Exception:
                            logger.debug("terms note failed", exc_info=True)
                        try:                                          # what the documents ASH read say about this line goes to the model with its title and page
                            _ps = self._passages()
                            if _ps.count() and _rd.act in ("question", "opinion", "statement", "hypothesis") and _ps.confident(_t0):
                                _hits = _ps.search(_t0, 2)
                                for _h in _hits:
                                    _h["query"] = _t0
                                self.brain.briefing_note = (self.brain.briefing_note + " " + mindbrief.documents_note(_hits)).strip()
                        except Exception:
                            logger.debug("documents note failed", exc_info=True)
                        if not self.brain.briefing_note and _rd.act in self._model_acts(now):       # M6: an act the evidence says mostly goes to the model is always briefed
                            _p2 = knowabout.gather(self, _rd.focus) if _rd.focus else []
                            self.brain.briefing_note = mindbrief.build_plain(_rd, self._topic_stack, _p2, _rd.gaps)
                except Exception:
                    pass
        except Exception:
            pass
        self._plain_question(ev)                 # "can you tell me what time it is" is "what time is it": the rule for the plain question takes it
        try:                                                        # the front of the router: what the Reading lets ASH do before any handler (front.py)
            from .nlu import front as _front
            if _front.Front(self).handle(ev, now):
                return
        except Exception:
            logger.exception("Front of the router failed")
        self._join_cut_line(ev)                  # the rest of a cut-off line, said after 'say the rest?', goes with it
        self._carry_and(ev)                      # "and in Tokyo?" after "what time is it": the last question again, with the new part
        self._expected_phrase(ev)                # ASH just said 'Say “open Claude”' and heard 'Organ, Claude': the phrase it asked for
        self._screen_context(ev)                 # a question about what is on the screen, for the model: the screen is read first and handed to it
        handled = self._rules(ev, now)
        self._repeat_learn(ev, bool(handled), now)
        if handled:
            self._corpus_note(ev, "rule")
            return
        if self._loose_command(ev, now):
            self._corpus_note(ev, "rule")
            return

        self._unclaimed_instruction(ev)
        if self._knowing_gate(ev, now):
            return

        # The brain's own reading of how new the last thing it took in was (set below, after brain.observe): it was computed and never used, every decision got the 0.5 placeholder.
        novelty = min(1.0, max(0.0, float(getattr(self, "_last_novelty", 0.5) or 0.5)))
        try:
            drives = self.brain.homeostasis.drives
            from .companion.moment import Moment as _Moment
            decision = self.gate.decide(ev, drives, novelty=novelty, now=now,
                                        moment=self.moment if self.moment is not None else _Moment(not_available=(("capture", "failed"),)))
        except Exception:
            logger.exception("Attention gate failed; defaulting to observe")
            decision = None
        # (26 Nov: 55 s after a restart "How are you holding up today?", 34 s after another "Still curious: ...", 90 s after a third "Memory is 93% full".
        #  The first minutes after a start belong to the person, and so does a focus session: both are now decided inside the gate, before the remark
        #  costs any budget -- see AttentionGate.decide.)
        if (ev.meta or {}).get("offer") == "moment" and (
                decision is None or decision.disposition != Disposition.RESPOND):
            self._moment_inflight = None         # not let through: nothing was said
        if (ev.meta or {}).get("offer") == "briefing" and (
                decision is None or decision.disposition != Disposition.RESPOND):
            self._briefing_inflight = None       # held back: offered again later
        wid = (ev.meta or {}).get("wonder_id") if (ev.meta or {}).get("offer") == "wonder" else None
        if wid and (decision is None or decision.disposition != Disposition.RESPOND):
            # The gate would not let the question through: keep it, try later.
            self._wonder_inflight = None
            if self.wonder is not None:
                self.wonder.note_held(wid, now)

        if decision is None or decision.disposition == Disposition.IGNORE:
            self.stats["ignored"] += 1
            return

        if getattr(decision, "held_by", "") == "focus":
            # Focusing: an unprompted remark is held, not said (the gate decided; what is kept for later is recorded here).
            if self.focus is not None:
                self.focus.hold(str(getattr(decision, "kind", "") or "remark"))
            for attr in ("_wonder_inflight", "_moment_inflight", "_briefing_inflight"):
                setattr(self, attr, None)
            self.stats["observed"] += 1
            return

        if decision.disposition == Disposition.OBSERVE:
            self.stats["observed"] += 1
            key = f"{ev.source}|{str(ev.text or '')[:120]}"
            last = self._observed_at.get(key)
            if last is not None and now - last < self.cfg.observe_repeat_s:
                return                  # the same thing again: already taken in
            if (ev.source == "microphone" and not getattr(ev, "addressed", False)
                    and ((self._avail is not None and self._avail.state in ("call", "presenting")) or self._is_guest(ev))):
                # A lecturer, a classmate, a video: not the user, and not for ASH. Heard, never learned from -- or the concept
                # graph fills with "dimension / embedding / keyword" from a class.
                self.stats["room_unlearned"] = self.stats.get("room_unlearned", 0) + 1
                return
            self._observed_at[key] = now
            if len(self._observed_at) > 200:
                for k in [k for k, t in self._observed_at.items() if now - t > self.cfg.observe_repeat_s]:
                    del self._observed_at[k]
            try:
                trace = self.brain.observe(
                    text=ev.text,
                    image=(ev.data if getattr(ev.modality, "value", ev.modality) == "vision" else None),
                    source=ev.source, salience=ev.salience,
                )
                # Feed real novelty back so the next decision on a similar
                # event is better informed than the 0.5 placeholder above.
                self._last_novelty = trace.percepts.get("novelty", 0.5)
            except Exception:
                logger.exception("brain.observe failed")
            return

        # RESPOND
        if self._overtaken(ev):
            self.stats["overtaken"] = self.stats.get("overtaken", 0) + 1
            logger.info("Skipped answering %r: the user has since said it again, or corrected it", ev.text[:80])
            self._one_at_a_time(ev)
            return
        self.stats["responded"] += 1
        self._last_activity = time.time()
        with self._cancel_lock:
            self._resume_model()                  # a block left by a cancel that landed late must not outlive its answer
            self._thinking += 1
            self._cancelled = False
        self._think_started = time.time()
        self._think_query = str(getattr(ev, "text", "") or "")[:80]
        self._respond_thread = threading.current_thread()
        turn_from = min(float(getattr(ev, "ts", 0.0) or self._think_started), self._think_started) - 1.0
        try:
            self._respond(ev, decision)
        finally:
            cancelled_turn = bool(self._cancelled)
            if cancelled_turn:
                self._unwrite_turn(turn_from, str(getattr(ev, "text", "") or ""))
            with self._cancel_lock:
                self._thinking -= 1
                self._think_started = 0.0
                self._cancelled = False
                self._respond_thread = None
                self._resume_model()                      # the next question may use the model again
            if (ev.meta or {}).get("offer") == "wonder":
                self._wonder_inflight = None
            elif (ev.meta or {}).get("offer") == "moment":
                self._moment_inflight = None
            elif (ev.meta or {}).get("offer") == "briefing":
                self._briefing_inflight = None


    def _rules(self, ev, now: float) -> bool:
        """The chain below, with any handler that went badly twice on this very line held back for it (the next turn is the reward: brain-50-changes.md #3)."""
        blocked = self._inhibited(str(getattr(ev, "text", "") or ""))
        saved = {}
        for name in blocked:
            if hasattr(type(self), name) and name not in self.__dict__:
                saved[name] = True
                setattr(self, name, lambda _ev, _now: False)
                logger.info("Held back %s for %r: it went badly on this line before", name, str(getattr(ev, "text", ""))[:60])
        try:
            return self._rules_chain(ev, now)
        finally:
            for name in saved:
                self.__dict__.pop(name, None)

    @staticmethod
    def _line_key(text: str) -> str:
        import hashlib
        return hashlib.sha1(re.sub(r"[^a-z0-9 ]", "", (text or "").lower()).strip().encode("utf-8")).hexdigest()[:16]   # the line itself is never kept

    def _handler_reward(self, line: str, route: str, bad: bool) -> None:
        """The person's next line scored the handler that answered: twice bad on the same line and that handler is held back for it."""
        if not line or not route or route == "model":
            return
        try:
            self._episode_store().outcome(bad)
            self._ustate().outcome(bad)
        except Exception:
            pass
        rec = self.__dict__.setdefault("_rewards", {})
        k = (self._line_key(line), route.strip("_"))
        n = rec.get(k, 0)
        rec[k] = n + 1 if bad else 0                       # one good turn on the line clears it

    def _inhibited(self, text: str) -> List[str]:
        self._mind_state_load()
        rec = getattr(self, "_rewards", None) or {}
        key = self._line_key(text)
        out = []
        for (k, route), n in rec.items():
            if k == key and n >= 2:
                name = "_" + route.strip("_") + "_request"
                out.append(name)
        return out

    def _rules_chain(self, ev, now: float) -> bool:
        """Offer the line to the registered routes (routes.py): True when one of them took it.

        A line read loosely (cleaned, spelled right, or matched to the nearest command -- see _loose_command) is only
        offered to the handlers that DO things; each route's guards say which."""
        return routes.dispatch(self, ev, now)


    def _user_source(self, ev) -> bool:
        s = str(getattr(ev, "source", "") or "").lower()
        if s.startswith("sim:"):
            s = s[4:]
        return s in ("console", "microphone", "mic")


    def _respond(self, ev, decision):
        """Full cognitive cycle, with ambient context attached."""
        context = self.journal.context_block(self.cfg.context_window_s, limit=8, skip_sources=("console", "microphone", "voice"))
        meta = getattr(ev, "meta", None) or {}
        # Certainly addressed, or route 1b's "probably". Both are replies to
        # the user and must be phrased as replies -- framing "what time is
        # it" as an unprompted observation gets a remark about the question
        # rather than an answer to it.
        to_ash = bool(getattr(ev, "addressed", False) or getattr(decision, "likely", False))
        if to_ash:
            try:
                self.misslog.route("model", self.clock())            # the language model took this one (a rule would have answered already)
                self._trace_turn(ev, "model", "")
            except Exception:
                pass
        offer = None if to_ash else meta.get("offer")
        react = self._reaction if to_ash else None
        say = None                       # a line that needs no model to say

        if to_ash:
            from src.senses.mic import MicrophoneSensor
            prompt = MicrophoneSensor.strip_address(ev.text)
            if react is not None and react.outcome in ("rejected", "deferred"):
                # "Not now" after an offer is answered as a person would, and
                # the offer's kind has already been snoozed.
                say = ("Okay, I'll stay out of your way." if react.outcome == "rejected"
                       else "Okay, I'll check back later.")
            elif (react is not None and react.outcome == "accepted" and react.offer.kind == "stuck_help"
                  and react.offer.topic and (helped := self._stuck_help(react.offer.topic))):
                # "Yes, help me" with an error: look in their files, start a look-up.
                # Nothing to look in: the model is told what the offer was, below.
                say = helped
            elif react is not None and react.offer.accept_context:
                context = (f"{context}\n[{react.offer.accept_context} "
                           f"Their message is their answer to that.]").strip()
            elif self._ask_res is not None and self._ask_res.outcome != "moved_on":
                said = {"answered": "their answer", "accepted": "their yes", "declined": "their no",
                        "later": "them putting it off"}.get(self._ask_res.outcome, "their reply")
                context = (f"{context}\n[You had asked them: \"{self._ask_res.ask.text}\" "
                           f"Their message is {said}.]").strip()
        elif offer == "stuck_help" and meta.get("say"):
            say = str(meta["say"])
            prompt = ""
        elif offer in ("wonder", "moment", "briefing", "situation") and meta.get("say"):
            say = str(meta["say"])
            prompt = ""
        elif offer == "free_moment" and not self.cfg.check_in_with_model:
            # From the facts, no model: see AmbientConfig.check_in_with_model.
            say = compose_check_in(float(meta.get("minutes", 5) or 5),
                                   str(meta.get("process", "")),
                                   time.localtime(self.clock()).tm_hour,
                                   subject=str(meta.get("subject", "")),
                                   project=str(meta.get("project", "")))
            prompt = ""
        elif offer == "free_moment":
            # The subject ("brain.py") says more about the stretch of work
            # than the app ("VS Code") ever does, so it leads. It is not
            # repeated in the fact line, which already carries it.
            where = where_phrase(str(meta.get("process", "")),
                                 str(meta.get("subject", "")),
                                 str(meta.get("project", ""))).strip()
            fact = ev.text if (not where or where in ev.text) else f"{ev.text} ({where})"
            prompt = (
                f"[FREE MOMENT -- nobody asked you anything. Fact: {fact}. "
                f"Reply with ONE short sentence, under 25 "
                f"words, that mentions what they were doing or for how long -- a natural remark "
                f"from a colleague who noticed, e.g. about the stretch of work or a break. Do NOT "
                f"ask how you can help, do NOT say 'hey there', do NOT offer assistance in "
                f"general. At most one question.]")
        else:
            # Unprompted remarks get an explicit framing so the narrator knows
            # it is volunteering rather than answering. Without this the LLM
            # reliably writes as though it had been asked a question.
            prompt = (
                f"[UNPROMPTED OBSERVATION -- nobody asked you anything. "
                f"You noticed: {ev.text}. Decide whether this is worth one short "
                f"remark. If it isn't clearly useful, say nothing of substance.]"
            )

        pathway = "offer"
        if say is not None:
            text = clip_reply(say, self.cfg.max_response_chars)
        else:
            try:
                image = ev.data if getattr(ev.modality, "value", ev.modality) == "vision" else None
                if not to_ash and hasattr(self.ash, "volunteer"):
                    # Something ASH is saying on its own initiative is not a
                    # question from the user and must not be stored, routed
                    # or learned from as one. See Brain.volunteer.
                    response = self.ash.volunteer(prompt, context=context)
                else:
                    if to_ash and self._persona is not None:
                        pc = self._persona_context(self.clock())
                        if pc:
                            context = (context + "\n" + pc).strip()
                    if to_ash and getattr(self, "kids", None) is not None and self.kids.active:
                        from .companion.kids import CONTEXT as _KIDS
                        context = (context + "\n" + _KIDS).strip()
                    if to_ash and self.dwell is not None and not meta.get("guest"):
                        dc = self.dwell.context(self.clock())
                        if dc:
                            context = (context + "\n" + dc).strip()
                    if to_ash and self._clip_ask is not None:
                        cc = self._clipboard_context(self.clock())
                        if cc:
                            context = (context + "\n" + cc).strip()
                    if to_ash and self.taste is not None and not meta.get("guest"):
                        tc = self.taste.context(prompt, self.clock(), self._recent_people(self.clock()))
                        if tc:
                            context = (context + "\n" + tc).strip()
                    cached = None
                    if to_ash and self._user_source(ev) and not meta.get("guest") and image is None and not context.strip():
                        cached = self._answers().get(prompt)
                    fast = None
                    if cached is None and to_ash and self._user_source(ev) and not meta.get("guest") and image is None and self._memory_tight(ev):
                        fast = self._fast_only(prompt, image, context)       # the clock and the calculator need no memory: only a line for the model is held
                        if fast is None:
                            cached = self._defer_for_memory(prompt, ev)       # memory critical: the question is kept and answered when it frees up (no two-minute wait for nothing)
                    if cached is not None:
                        # The same factual question within a day: the same answer, at once (speedups.py).
                        response = types.SimpleNamespace(text=cached, pathway=types.SimpleNamespace(value="cache"), tool_used=None, intent=None, trace=None)
                        self._last_model_prompt = (prompt, self.clock())
                        text = cached
                    cue = None if (cached is not None or fast is not None) else self._thinking_cue(to_ash)
                    t_model = time.time()
                    cold = bool(getattr(self, "_model_unloaded", False))                     # was the model out of memory when this question came? (a load is most of a minute)
                    self._last_model_at, self._model_unloaded = self.clock(), False
                    try:
                        if fast is not None:
                            response = fast
                        elif cached is None:
                            with self._model_route(prompt, image is not None, bool(context.strip())):
                                response = self.ash.think(prompt, image=image, context=context)
                    finally:
                        if cue is not None:
                            cue.cancel()
                self._last_tool_used = str(getattr(response, "tool_used", None) or "")
                text = clip_reply(response.text, self.cfg.max_response_chars)
                pathway = response.pathway.value
                if to_ash and self._user_source(ev) and pathway in ("slow", "escalated") and not self._last_tool_used and not meta.get("guest"):
                    self._last_model_prompt = (prompt, self.clock())
                    if image is None and not context.strip() and not is_failure_text(text):
                        self._answers().put(prompt, text)
                if to_ash and self._user_source(ev):
                    self._last_turn = {"took_s": time.time() - t_model, "pathway": pathway, "tool": self._last_tool_used,
                                       "timings": dict(getattr(getattr(response, "trace", None), "timings_ms", None) or {})}
                    from .nlu.unrouted import reason_of
                    if pathway in ("slow", "escalated"):
                        self._corpus_note(ev, "model", prompt)
                        self.unrouted.model_turn(prompt, reason_of(response), time.time() - t_model, bool(self._last_tool_used),
                                                 guest=bool(meta.get("guest")), note=self._slow_note(cold), **self._nearest_feature(prompt))
                    else:
                        self.unrouted.answered_elsewhere()
                if to_ash:
                    self._after_answer(prompt, response)
                    try:
                        text = self._clip_busy(text)
                    except Exception:
                        logger.debug("busy clip failed", exc_info=True)
                    try:
                        _tl = self._answer_tail(ev, text)
                        if _tl:
                            text = text.rstrip() + " " + _tl
                    except Exception:
                        logger.debug("answer tail failed", exc_info=True)
            except Exception:
                logger.exception("Response cycle failed")
                return

        # A plan the brain adopted while volunteering a remark is not
        # followed: the remark was spent against the hourly budget, and the
        # rest of the steps would speak with none.
        if not to_ash:
            self._drop_plan("unprompted")

        degraded = is_failure_text(text)
        if offer == "free_moment" and (degraded or is_generic_checkin(text)):
            # Needs no model: a plain line from how long they worked and in what.
            text = compose_check_in(float(meta.get("minutes", 5) or 5),
                                    str(meta.get("process", "")),
                                    time.localtime(self.clock()).tm_hour,
                                    subject=str(meta.get("subject", "")),
                                    project=str(meta.get("project", "")))
            pathway, degraded = "offer", False
        elif degraded:
            self._model_unavailable(ev, decision)
            return

        if not text:
            return

        # What the person asked for ("ask me something") is not a remark nobody wanted: it is never held back as one.
        if not to_ash and not meta.get("invited") and not self._may_volunteer(text, self.clock()):
            held = {"wonder": "_wonder_inflight", "moment": "_moment_inflight", "briefing": "_briefing_inflight"}.get(str(offer or ""))
            if held:
                setattr(self, held, None)            # not said, so not on its way: left set, every later question was blocked
            return
        try:
            self.response_sink(text, {
                "addressed": to_ash,
                "likely": bool(getattr(decision, "likely", False)),
                "source": ev.source,
                "attention": decision.as_dict(),
                "pathway": pathway,
            })
        except Exception:
            logger.exception("Response sink failed")
        if to_ash:
            try:
                self._wmem().put("last_answer", text)
            except Exception:
                pass

        if not to_ash:
            self._last_why = self._why_volunteered(ev, decision, offer, meta)
            if decision is not None and getattr(decision, "kind", ""):
                # what the learner knew when it decided: "why did you say that?" can say how such remarks have landed
                self._last_why["learn"] = {"kind": str(decision.kind), "ctx": str(getattr(decision, "ctx", "") or "")}
        if offer == "wonder":
            self._wonder_inflight = None
            if self.wonder is not None:
                self.wonder.mark_asked(str(meta.get("wonder_id", "")), self.clock())
            if self.moments is not None:
                self.moments.mark_spoken("gap_closure", self.clock())
        elif offer == "moment":
            self._moment_inflight = None
            if self.moments is not None:
                self.moments.mark_spoken(str(meta.get("moment", "")), self.clock())
        elif offer == "briefing":
            self._briefing_inflight = None
            if self.briefings is not None:
                self.briefings.mark(str(meta.get("briefing", "")), self.clock())

        if to_ash:
            self.gate.note_user_turn()
            # The exchange is now open: the next sentence is read as the other
            # half of it, with no need to say the name again.
            # A question anywhere near the end is a question asked ("Is this part of the chip? Tell me more." ends with a full stop).
            address.conversation.note_ash_spoke(self.clock(), asked="?" in text.rstrip()[-160:])
        elif self.reactions is not None:
            self._note_ask(text, offer, meta, self.clock())
            # Something was volunteered: watch what the user does with it.
            # And if it asked something, the next "yeah" is an answer to it
            # rather than a noise made to show someone is listening.
            address.conversation.note_ash_spoke(
                self.clock(), asked=bool(offer) or text.rstrip().endswith("?"))
            self.reactions.register(
                getattr(decision, "kind", "") or ev.source, getattr(decision, "ctx", ""),
                text, self.clock(),
                topic=str(meta.get("topic", "")),
                accept_context=str(meta.get("accept_context") or f"You had just said: {text}"))


    # ------------------------------------------------------------------
    @staticmethod
    def _default_sink(text: str, meta: Dict[str, Any]):
        tag = "ANSWER" if meta.get("addressed") else "REMARK"
        logger.info("[%s] %s", tag, text)
        print(f"\nASH ({tag.lower()}): {text}\n", flush=True)

    # ------------------------------------------------------------------
    def healthy(self) -> bool:
        """Watchdog predicate: has the loop ticked recently?"""
        if not self.alive():
            return False
        return (time.time() - self.last_tick) < self.cfg.watchdog_stall_s

    def status(self) -> Dict[str, Any]:
        up = time.time() - self.started_at if self.started_at else 0
        return {
            "alive": self.alive(),
            "healthy": self.healthy(),
            "uptime_h": round(up / 3600, 2),
            "stats": dict(self.stats),
            "queue": len(self._queue),
            "user_busy": round(self._user_busy, 2),
            "attention": self.gate.status(),
            "social": ({"learner": self.learner.status() if self.learner else None,
                        "reactions": self.reactions.status() if self.reactions else None,
                        "flow": self.flow.status() if self.flow else None}),
            "wondering": self.wonder.status() if self.wonder else None,
            "where_engine": (self._temlink.engine.status() if getattr(self, "_temlink", None) is not None else None),
            "activity": self.activity.status() if self.activity else None,
            "taste": self.taste.status() if self.taste else None,
            "unrouted": self.unrouted.status(),
            "game_mode": self.game.status() if self.game else None,
            "governor": self.governor.status() if self.governor else None,
            "browsing": (lambda sn: sn.status() if sn is not None else None)(self.browsing._s()),
            "vision": ({**self.looking.status(), "presence_stuck": self.presence_stuck} if self.looking is not None else None),
            "notes": self.notes.status() if self.notes is not None else None,
            "pcdoctor": self.pcdoctor.status() if self.pcdoctor is not None else None,
            "asks": self.asks.status() if self.asks is not None else None,
            "dwell": self.dwell.status() if self.dwell is not None else None,
            "availability": ({"state": self._avail.state, "can_talk": self._avail.can_talk, "why": self._avail.why,
                              "score": round(self._avail.score, 2)} if self._avail is not None else None),
            "nudger": self.nudger.status() if self.nudger is not None else None,
            "filesearch": self.filesearch.status() if self.filesearch is not None else None,
            "phone": self.phone.status() if self.phone is not None else None,
            "guard": self.guard.status() if self.guard is not None else None,
            "feelings": self.feelings.status() if self.feelings is not None else None,
            "fun": self.fun.status() if self.fun is not None else None,
            "kids": self.kids.status() if self.kids is not None else None,
            "photobooth": self.booth.status() if self.booth is not None else None,
            "free_moments": self.moments.status() if self.moments else None,
            "followups": self.followups.status() if self.followups else None,
            "routines": self.routines.status() if self.routines else None,
            "briefings": self.briefings.status() if self.briefings else None,
            "watch": self.watcher.status() if self.watcher else None,
            "desktop": self.desktop.status() if self.desktop else None,
            "research": self.research.status() if self.research else None,
            "calendar": self.calendar.status() if self.calendar else None,
            "smarthome": self.smarthome.status() if self.smarthome else None,
            "samsung_notes": self.samsung.status() if self.samsung else None,
            "timetable": self.timetable.status() if self.timetable else None,
            "voice": self.voice.status() if self.voice else None,
            "reminders": self.reminders.status() if self.reminders else None,
            "arrivals": self.arrivals.status() if self.arrivals else None,
            "play": self.play.status() if self.play else None,
            "media": self.media.status() if self.media else None,
            "control": self.control.status() if getattr(self, "control", None) else None,
            "skills": self.skills.status() if getattr(self, "skills", None) else None,
            "inventory": self.inventory.status() if getattr(self, "inventory", None) else None,
            "remarks": {"logging": self.remarks is not None},
            "focus": self.focus.status() if self.focus else None,
            "weather": self.weather.status() if self.weather else None,
            "email": self.inbox.status() if self.inbox else None,
            "drafts": self.drafts.status() if self.drafts is not None else None,
            "weekly": self.weekly.status() if self.weekly else None,
            "crashes": self.crashwatch.status() if self.crashwatch else None,
            "facts": self.facts.status() if self.facts else None,
            "cheer": self.cheer.status() if self.cheer else None,
            "care": self.care.status() if self.care else None,
            "story": self.storybook.status() if self.storybook else None,
            "speech": self.speech.status() if self.speech else None,
            "tasks": self.tasks.status() if self.tasks else None,
            "context": self.context.status() if self.context else None,
            "corrections": {"heard": self.stats.get("corrections", 0), **_corrections().status()},
            "privacy": self.privacy.status(),
            "journal": self.journal.status(),
            "periphery": self.periphery.status(),
            "brain": self.brain.status(),
        }
