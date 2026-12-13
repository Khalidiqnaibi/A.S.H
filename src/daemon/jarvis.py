"""
src/daemon/jarvis.py

The one handler the JARVIS-direction features share (documentation/ideas-2026-12-01c.md). ambient._jarvis_request asks `answer(rt, label, text, now)` for the line a meaning label stands for; a feature
that needs a yes keeps `rt._jarvis_pending` (what, the way to do it, when) and `reply(rt, text, now)` takes the yes or the no. Features live in their own modules; this only routes.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, Optional

PENDING_S = 180.0


def pending_set(rt, what: str, do: Callable[[], str], now: float, no: str = "Okay, I won't.") -> None:
    rt._jarvis_pending = {"what": what, "do": do, "at": now, "no": no}


def reply(rt, text: str, now: float) -> Optional[str]:
    """A yes or a no to what a JARVIS feature offered; None when nothing is pending or the line is neither."""
    from . import yesno
    p = getattr(rt, "_jarvis_pending", None)
    if not p or not (yesno.is_yes(text) or yesno.is_no(text)):
        return None
    rt._jarvis_pending = None
    if now - p["at"] > PENDING_S:
        return None
    if yesno.is_no(text):
        return p["no"]
    try:
        return p["do"]() or "Done."
    except Exception:
        return "I couldn't do that one."


def answer(rt, label: str, text: str, now: float) -> Optional[str]:
    fn = HANDLERS.get(label)
    return fn(rt, text, now) if fn else None


def _notif_recent(rt, text: str, now: float) -> Optional[str]:
    """What the latest notifications were (toasts.py): the app and who from, in the person's words ('the latest notification', 'any messages from Linda')."""
    tz = getattr(rt, "toasts", None)
    if tz is None:
        return None
    return tz.reply(text, now)


def _doc_ask(rt, text: str, now: float) -> Optional[str]:
    """'What does the book say about making a wheel': the passage of what was read that answers it, with the title and the page (docask.py, passages.py); None when nothing was read (the line goes on)."""
    from .learn import docask
    say, more = docask.answer(rt._passages(), text)
    if say is None:
        return None
    if more:
        rt._learn_more = (more, now)               # 'more' says the next passage (the same follow-up as a long lesson)
    return say


def _video_said(rt, text: str, now: float) -> Optional[str]:
    """'What did he just say': the captions of the last half minute before where the player is (its time display on screen), or before the time said ('at 12:30') -- online, a YouTube page with captions, said where it came from (youtube.py)."""
    from .learn import youtube
    from .agenda import net as net_mod
    url = rt._front_url()
    if not url or not youtube.is_video(url):
        return None                                   # not a YouTube page in front: the line goes on (it may be about ASH's own words)
    if not net_mod.online():
        return "I'm offline, so I can't read the video's captions."
    pos = youtube.position_said(text)
    if pos is None:
        pos = youtube.position_from(rt._screen_texts(40))
    if pos is None:
        return "I can't tell where you are in the video. Say it with the time: “what did he say at 12:30”."

    def fetch(u, why):
        r = net_mod.fetch(u, why, 10.0, headers={"Accept-Language": "en"}, limit=3_000_000)
        if not r.ok:
            raise OSError(r.status)
        return r.text
    try:
        cues = youtube.timed(url, fetch)
    except Exception:
        cues = []
    if not cues:
        return "This video has no captions I can read, so I can't say what was said."
    said = youtube.said_between(cues, pos, 30)
    if not said:
        return f"The captions have nothing in the 30 seconds before {youtube.clock(pos)}."
    return f"From the captions, {youtube.clock(max(0, pos - 30))} to {youtube.clock(pos)}: {said[:360]}"


def _lecture_start(rt, text: str, now: float) -> str:
    """Lecture notes ON, said plainly, and only on the person's word (lecture.py)."""
    from .learn import lecture
    if rt.privacy.paused:
        return "I'm paused for privacy, so I'm not listening."
    if getattr(rt, "notes", None) is None:
        return "My notes are switched off, so I can't keep lecture notes."
    if getattr(rt, "_lecture", None) is not None:
        return f"I'm already taking lecture notes ({rt._lecture.count} lines so far). Say “stop the lecture notes” to finish."
    rt._lecture = lecture.Session(now)
    extra = rt._scene_event("lecture_start", now) if hasattr(rt, "_scene_event") else ""
    return "Taking lecture notes: what the microphone hears that isn't said to me is kept in memory only, nothing leaves this machine, and I stop on my own after three hours. Say “stop the lecture notes” to finish." + extra


def _lecture_stop(rt, text: str, now: float) -> str:
    sess = getattr(rt, "_lecture", None)
    if sess is None:
        return "I wasn't taking lecture notes."
    rt._lecture = None
    ended = rt._scene_event_end("lecture_start") if hasattr(rt, "_scene_event_end") else ""
    if sess.count == 0:
        return "I stopped, but I didn't hear anything to note." + ended
    body = sess.body("Lecture notes")
    rt.notes.keep_note(body[:900])
    it, q = sess.items(), sess.questions()
    bits = [f"Kept {sess.count} lines as one note."]
    if it:
        bits.append("Action items: " + "; ".join(i[:100] for i in it[:4]) + ".")
    if q:
        bits.append("Questions that came up: " + "; ".join(x[:80] for x in q[:3]) + ".")
    if not it and not q:
        bits.append("No action items or questions stood out.")
    return " ".join(bits) + ended


def _code_answer(label):
    def f(rt, text, now):
        from .selfaware import codegraph
        taught = {}
        try:
            st = rt._learn_store()
            taught = {n: str((v or {}).get("source") or "your lessons") for n, v in st.items.items()}
        except Exception:
            taught = {}
        return codegraph.answer(label, text, taught=taught)
    return f


def _habits(rt, text: str, now: float) -> Optional[str]:
    co = getattr(rt, "coact", None)
    if co is None:
        return None
    m = re.search(r"\bafter\s+(?:i\s+)?(?:opening|open|using|starting|launching)?\s*(?:my\s+|the\s+)?([a-z0-9 .+#]{2,30}?)(?:\?|$|\s+(?:what|do|i)\b)", text.lower())
    if m:
        from . import coactivate
        nxt = co.next_after("app:" + m.group(1).strip())
        if nxt:
            return f"After {m.group(1).strip()} you usually {coactivate.describe_token(nxt)}."
    return co.describe()



def _misses(rt, text: str, now: float) -> Optional[str]:
    ml = getattr(rt, "misslog", None)
    return ml.report() if ml is not None else None


def _needs(rt, text: str, now: float) -> Optional[str]:
    """'What should you get better at': from the miss ledger (missdrive.py), with what it will do about it."""
    ml = getattr(rt, "misslog", None)
    if ml is None:
        return None
    from .learn import missdrive
    kb = getattr(getattr(rt, "wonder", None), "kb", None)
    known = (lambda t: bool(kb.term_known(t) or kb.person_known(t))) if kb is not None else None
    return missdrive.describe_needs(ml, known)


def _week_report(rt, text: str, now: float) -> str:
    import time as _time
    from .companion import digest
    return digest.report_card(rt.cfg.repair_path, rt.cfg.unrouted_path, _time.time(), 168.0)


def _to_phone(rt, text: str, now: float) -> Optional[str]:
    """'Send my last lesson / today's recap to my phone': a notification on the paired phone (phone.py; KDE Connect), what it carries named plainly; nothing sent without a paired phone."""
    ph = getattr(rt, "phone", None)
    if ph is None or not getattr(ph, "ready", False):
        return "Your phone isn't connected to me (KDE Connect isn't paired), so I can't send anything to it."
    t = text.lower()
    what, body = "", ""
    if re.search(r"\b(?:recap|summary|debrief|today|learned)\b", t) and not re.search(r"\blesson\b", t):
        body, what = _debrief(rt, text, now), "today's recap"
    else:
        st = rt._learn_store()
        name = ""
        for n in st.items:
            if re.search(r"\b" + re.escape(re.sub(r"^(?:use|how to use)\s+", "", n.lower())) + r"\b", t):
                name = n
        if not name:
            last = getattr(rt, "_last_lesson", None)
            name = last[0] if last and last[0] in st.items else (list(st.items)[-1] if st.items else "")
        if name:
            body, what = f"{name}: " + " ".join(str(st.items[name].get("summary", "")).split())[:240], f"the lesson “{name}”"
        elif getattr(rt, "_last_out", ""):
            body, what = str(rt._last_out)[:280], "what I just said"
    if not body.strip():
        return "I don't have a lesson or a recap to send yet."
    ok = bool(ph.notify(body))
    return f"Sent {what} to your phone." if ok else "I couldn't reach your phone just now."


def occasions(rt):
    o = getattr(rt, "_occasions_obj", None)
    if o is None:
        import os
        from .agenda.occasions import Occasions
        base = getattr(rt.cfg, "life_dir", None)
        o = rt._occasions_obj = Occasions(os.path.join(base, "occasions.json") if base else None, clock=lambda: rt.clock())
    return o


def _birthdays_soon(rt, text: str, now: float) -> str:
    from .agenda import occasions as oc
    return oc.say_upcoming(occasions(rt).upcoming(now, 30))


def _gift_idea(rt, text: str, now: float) -> Optional[str]:
    """'What should I get Omar for his birthday': what Omar is known to like (taste.py) and how long is left; no invented product (occasions.py)."""
    from .agenda import occasions as oc
    if not re.search(r"\b(?:gift|present|birthday|like|enjoy|want)\b", text, re.I):
        return None                    # "what should I buy my mother" is not a gift question unless it says so
    who = oc.person_in(text)
    if not who:
        return None
    likes = []
    tz = getattr(rt, "taste", None)
    if tz is not None:
        try:
            key = tz.find(who)
            likes = [str(r.get("item", "")) for r in tz.items(key, polarity=1, limit=4)] if key else []
        except Exception:
            likes = []
    rec = occasions(rt).for_person(who)
    days = occasions(rt).days_until(rec["month"], rec["day"], __import__("datetime").datetime.fromtimestamp(now).date()) if rec else None
    return oc.gift_line(who, [l for l in likes if l], days)


def _decide(rt, text: str, now: float) -> Optional[str]:
    """'Should I learn Rust or Go': what is held on each option side by side, with your constraints checked; None (the line goes on) when nothing is held and nothing applies (decide.py)."""
    import os
    from .agenda import decide
    from .learn import maker
    opts = decide.parse_options(text)
    if not opts:
        return None
    lessons = rt._learn_store().items
    try:
        claims = rt._claims().all()
    except Exception:
        claims = []
    facts = {o: decide.facts_for(o, lessons, claims) for o in opts}
    mk = getattr(rt, "maker", None)
    if mk is None:
        base = getattr(rt.cfg, "corpus_path", None)
        mk = rt.maker = maker.Maker(os.path.join(os.path.dirname(base), "maker.json") if base else None)
    cons = {}
    for o in opts:
        try:
            c = mk.check_buy(o)
        except Exception:
            c = None
        if c:
            cons[o] = c.split(" Want me")[0]
    return decide.compose(opts, facts, cons)


def _ask_other(rt, text: str, now: float) -> str:
    """'Ask that to Gemini': say exactly what will be opened and passed on, and do it only on a yes (askother.py)."""
    from .agenda import askother
    from .devices import clipboard
    if not askother.is_ask(text):
        return None                    # a command that names an app ('switch to Claude then shut down') is not a request to send a question there
    key = askother.assistant(text)
    if key is None:
        return "Which assistant -- Gemini, ChatGPT, Claude or Copilot?"
    q = askother.last_question(list(getattr(rt, "_said_log", ())))
    if not q:
        return "I don't have a question of yours to pass on yet."
    if clipboard.looks_secret(q):
        return "That looks like it has a password or a key in it, so I won't pass it on."
    d = getattr(rt, "desktop", None)
    ex = getattr(d, "ex", None)
    if ex is None:
        return "I can't open a browser from here."
    name = askother.NAMES[key]

    def do() -> str:
        ok = bool(ex.open(askother.url_for(key, q)))
        cb = getattr(rt, "clipboard", None)
        copied = bool(cb is not None and getattr(cb, "write", None) and cb.write(q))
        if not ok:
            return f"I couldn't open {name}." + (" Your question is on the clipboard." if copied else "")
        return f"Opened {name}." + (" Your question is on the clipboard too, in case the page didn't take it -- paste it." if copied else "")
    pending_set(rt, "ask " + name, do, now, no="Okay, I won't send it.")
    return f"I'll open {name} in your browser with: “{q[:120]}”. That passes your question to them. Go ahead?"


def _debrief(rt, text: str, now: float) -> str:
    """Wrap up: what was learned and told today, the quiz, the reviews due, and tomorrow (debrief.py)."""
    from .agenda import debrief
    from .learn import study
    st = rt._learn_store()
    try:
        due = study.due(st, now)
    except Exception:
        due = []
    try:
        score = study.score(st)
    except Exception:
        score = ""
    try:
        claims = rt._claims().all()
    except Exception:
        claims = []
    return debrief.build(now, st.items, claims, due, score)


def _what_did(rt, text: str, now: float) -> str:
    return rt.undo.describe(3, now)


# ---- the recommender (recsys.py): items 1-5 -------------------------------------------------------------------------------------------------
def recsys(rt):
    r = getattr(rt, "_recsys", None)
    if r is None:
        import os
        from .agenda.recsys import Recommender
        base = getattr(rt.cfg, "life_dir", None)
        r = rt._recsys = Recommender(clock=lambda: rt.clock(), path=os.path.join(base, "recsys.json") if base else None)
    return r


def rec_ctx(rt, now: float):
    from datetime import datetime
    from .agenda.recsys import Ctx
    try:
        sitting = rt.care.at_it(now) / 60.0 if rt.care is not None else 0.0
    except Exception:
        sitting = 0.0
    try:
        act = str(rt.occasion.now() or "")
    except Exception:
        act = ""
    return Ctx(hour=datetime.fromtimestamp(now).hour, activity=act, sitting_min=sitting)


def _do_candidate(rt, c) -> str:
    """What a yes does: through the desktop executor, like any open (a fake in tests)."""
    from urllib.parse import quote
    kind, _, arg = c.do.partition(":")
    ex = getattr(rt.desktop, "ex", None) if getattr(rt, "desktop", None) is not None else None
    url = {"play": "spotify:search:" + quote(arg), "search": "https://www.youtube.com/results?search_query=" + quote(arg),
           "learn": "https://www.youtube.com/results?search_query=" + quote(arg + " explained"), "open": arg}.get(kind, "")
    recsys(rt).taken(c)
    if not url or ex is None:
        return "Okay."
    ok = ex.open(url)
    if kind == "learn":
        return (f"Opened a video on {arg}. Say “quiz me” when you have watched it." if ok else f"I couldn't open that; look up {arg} yourself, then say “quiz me”.")
    return "Done." if ok else "I couldn't open that one."


def _offer(rt, kinds, now: float, empty: str) -> str:
    from .agenda.recsys import gather
    r = recsys(rt)
    ctx = rec_ctx(rt, now)
    got = r.pick(gather(rt, ctx), ctx, 2, kinds)
    if not got:
        return empty
    lead = got[0]
    if lead.do:
        pending_set(rt, "recommendation", lambda c=lead: _do_candidate(rt, c), now, no="Okay, not that one.")
    tail = " Say yes and I'll do the first." if lead.do else ""
    if len(got) == 1:
        return f"I'd suggest {lead.line()}.{tail}"
    return f"Two ideas: {lead.line()}; or {got[1].line()}.{tail}"


def _rec_now(rt, text: str, now: float) -> str:
    t = text.lower()
    kinds = (["music"] if re.search(r"listen|music|song|play", t) else ["video"] if re.search(r"watch|video|show", t)
             else ["break", "music", "learn", "file", "build"])
    return _offer(rt, kinds, now, "I don't know your taste well enough yet -- tell me what you like (“I love lofi”) and ask again." if kinds == ["music"] else "I have nothing good to suggest yet.")


def _rec_learn(rt, text: str, now: float) -> str:
    return _offer(rt, ["learn"], now, "Nothing stands out: you have no lessons you keep missing. Learn something first (“learn how a stack works”).")


def _rec_why(rt, text: str, now: float) -> Optional[str]:
    r = recsys(rt)
    if not r.last:
        return None                    # nothing was suggested: 'why did you say that' is about the last reply, and explain answers it (2 Dec 13:31: 'I haven't suggested anything lately.')
    return r.why()


def _rec_less(rt, text: str, now: float) -> str:
    r = recsys(rt)
    c = r.less()
    if c is None:
        return "I haven't suggested anything lately to take back."
    if c.kind == "music":
        try:
            rt.taste.observe(f"I don't like {c.title}", now=now)          # written into taste.py: it shows in the Learned pane and can be forgotten there
        except Exception:
            pass
    rt._jarvis_pending = None
    return f"Okay, less {c.kind} like that -- I won't suggest {c.title.split(':')[0]} for a day, and I'll lean away from that kind."


# ---- anticipation (anticipate.py): items 6-10 -----------------------------------------------------------------------------------------------
def anticipation_context(rt, now: float, idle_s: Optional[float] = None):
    from .agenda.anticipate import AnticipationContext
    nudge_context = rt._nudge_context(now, idle_s)
    context = AnticipationContext(now=now, idle_s=float(idle_s or 0.0), activity=str(nudge_context.activity or ""))
    context.events = [(s, t, 0.0) for s, t in nudge_context.events]
    try:
        context.sitting_min = rt.care.at_it(now) / 60.0 if rt.care is not None else 0.0
    except Exception:
        pass
    notes = getattr(rt, "notes", None)

    def find_notes(title: str):
        words = [x for x in re.findall(r"[a-z0-9]{4,}", title.lower())]
        out = []
        for n in list(getattr(notes, "items", []) or []):
            text = " ".join(str(getattr(n, a, "") or "") for a in ("front", "back"))
            if words and any(x in text.lower() for x in words):
                out.append(str(getattr(n, "back", "") or text))
        return out
    context.notes = find_notes
    away_seconds = now - getattr(rt, "_jv_last_active", now) if (idle_s or 0) < 60 else 0.0
    context.gap_s = max(0.0, away_seconds)
    projects = getattr(rt, "projects", None)
    if projects is not None and getattr(projects, "items", None):
        p = list(projects.items.values())[-1]
        todo = [t["text"] for t in p.get("todo", []) if not t.get("done")]
        note = (p.get("note") or [{}])[-1].get("text", "")
        where = (f"the {p.get('name')} project" + (f", next to do: {todo[0]}" if todo else "") + (f"; the last note says {note}" if note else ""))
        apps = list(getattr(getattr(rt, "_jv_apps", None), "__iter__", lambda: iter(()))())
        context.restore = {"apps": apps, "where": where, "do": lambda: "Okay -- " + where + "."}
    try:
        context.usual = rt._habits.usual(now)
    except Exception:
        context.usual = []
    try:                                                    # the where-engine: what usually follows the app open now, and what this hour usually is (temlink.py)
        where_engine = rt._tem_link()
        if where_engine is not None:
            if context.activity:
                where_engine.day(now, context.activity)
            if where_engine.may_speak("pc"):
                p = where_engine.next_app()
                env = where_engine.engine.envs.get("pc:general")
                if p is not None and env is not None and env.cur:
                    n = env.count.get((env.cur, "switch_app", p.node), 0)
                    context.next_app = (p.obs, f"after {env.nodes[env.cur]['obs']}, {n} times out of {sum(c for (u, a, _w), c in env.count.items() if u == env.cur and a == 'switch_app')}")
            context.expect = where_engine.day_expect(now, context.activity) or ""
    except Exception:
        pass
    return context


def anticipate_step(rt, now: float, idle_s: Optional[float] = None) -> None:
    """Every half minute or so: at most one prepared offer, through the attention gate, once, with its reason; none when quiet (a game, a call, private mode...)."""
    from .agenda.anticipate import Anticipator, Habits
    from src.senses.base import Modality, SensorEvent
    a = getattr(rt, "_anticipator", None)
    if a is None:
        a = rt._anticipator = Anticipator(clock=lambda: rt.clock())
        rt._habits = Habits()
    if (idle_s or 0) < 60:
        try:
            aw = rt.periphery.sensors.get("active_window")
            cur = aw.current() if aw is not None else None
            if cur and len(cur) > 1 and cur[1]:
                rt._habits.observe(str(cur[1]).lower().removesuffix(".exe"), now)
        except Exception:
            pass
    quiet = quiet_now(rt)
    deliver_step(rt, now, quiet)
    n = a.step(anticipation_context(rt, now, idle_s), quiet)
    if (idle_s or 0) < 60:
        rt._jv_last_active = now
    if n is None:
        return
    do = n.do
    if n.kind == "predict":
        app = n.key.split(":")[1]
        do = lambda: (rt.desktop._open_one(app), "Opening " + app + ".")[1] if rt.desktop is not None else "Okay."
    if do is not None:
        pending_set(rt, n.kind, do, now, no="Okay, I won't.")
    rt.submit(SensorEvent(source="flow", modality=Modality.TEXT, text=n.say, salience=0.6, urgency=0.3, ts=now, persistable=False,
                          meta={"offer": "situation", "offer_strength": 0.7, "say": n.say, "topic": n.kind, "situation": n.kind, "reason": n.reason}))


# ---- delegation (delegate.py): items 11 and 12 ----------------------------------------------------------------------------------------------
def goals(rt):
    g = getattr(rt, "_goals", None)
    if g is None:
        import os
        from .agenda.delegate import Goals
        base = getattr(rt.cfg, "life_dir", None)
        g = rt._goals = Goals(os.path.join(base, "goals.json") if base else None, clock=lambda: rt.clock())
    return g


def _research(rt, text: str, now: float) -> Optional[str]:
    from .agenda import delegate, net as net_mod
    p = delegate.parse_goal(text)
    if p is None:
        return None
    g = goals(rt).add(p["goal"], p["when"])
    st = rt._learn_store()
    fetch = rt._learn_fetch() if net_mod.online() else None        # online only because the goal was handed over; offline it is queued, private mode never goes out

    def work():
        g["state"] = "running"
        return delegate.run_goal(g, st, fetch, rt._learn_history, teach=lambda l: rt._skills_obj().teach(l, source="learned"), embed=getattr(rt.cfg, "chooser_embed", None))

    def done(out):
        goals(rt).save()
        if g["state"] == "done" and getattr(rt, "notes", None) is not None:
            try:
                rt.notes.keep_note(f"Research on {g['goal']}: " + " | ".join(g["sources"]))
            except Exception:
                pass
        return ""                                                    # said at the next free moment (deliver_step), not the instant it ends

    when = {"tomorrow": " tomorrow morning", "tonight": " this evening"}.get(p["when"], " at the next quiet moment")
    ack = rt.jobs.start("researching " + p["goal"][:40], work, done, ack=f"Okay, I'll look into {p['goal']} (up to {g['budget']} lookups) and tell you{when}.")
    return ack or f"Okay, I looked into {p['goal']}; I'll tell you{when}."


def _webwatch(rt, text: str, now: float) -> str:
    from .agenda import delegate
    ww = getattr(rt, "_webwatch", None)
    if ww is None:
        ww = rt._webwatch = delegate.WebWatchers(clock=lambda: rt.clock())
    m = re.search(r"https?://\S+", text)
    url = m.group(0).rstrip(".,") if m else (rt._front_url() or "")
    if not url:
        return "Which page? Open it in the browser first, or say its address, and ask again."
    appears = ""
    am = re.search(r"\b(?:says|mentions|shows|has)\s+[\"“']?([\w .'-]{3,40}?)[\"”']?\s*(?:\.|$)", text, re.I)
    if am:
        appears = am.group(1).strip()
    w = ww.add(url, "that page" if not m else url.split("/")[2], appears=appears)
    if w is None:
        return "I'm already watching five pages; say “stop watching” first."
    return f"Okay -- I'll check {url.split('/')[2]} every {int(w['interval'] // 60)} minutes for a day and tell you once when it {'mentions ' + appears if appears else 'changes'}. Each check goes on the network record. Say “stop watching” to end it."


def deliver_step(rt, now: float, quiet: bool) -> None:
    """Finished research goals whose time has come, and web watchers that are due: one line each, through the gate, once."""
    from src.senses.base import Modality, SensorEvent
    from .agenda import net as net_mod
    if quiet:
        return

    def offer(line: str, topic: str) -> None:
        rt.submit(SensorEvent(source="flow", modality=Modality.TEXT, text=line, salience=0.6, urgency=0.3, ts=now, persistable=False,
                              meta={"offer": "situation", "offer_strength": 0.7, "say": line, "topic": topic, "situation": topic}))
    g = goals(rt).ready(now)
    if g is not None:
        g["said"] = True
        goals(rt).save()
        offer(g["summary"], "research")
    ww = getattr(rt, "_webwatch", None)
    if ww is not None and not rt.privacy.paused and net_mod.online():
        for w in ww.due(now)[:1]:
            def fetch(url, why):
                r = net_mod.fetch(url, why, 8.0)
                return r.text if r.ok else None
            line = ww.check(w, fetch, now)
            if line:
                offer(line, "watch")


HANDLERS: Dict[str, Callable[[Any, str, float], Optional[str]]] = {"notif_recent": _notif_recent, "doc_ask": _doc_ask, "habit_patterns": _habits, "miss_report": _misses, "needs_report": _needs, "code_about": _code_answer("code_about"), "code_weak": _code_answer("code_weak"), "code_next": _code_answer("code_next"), "video_said": _video_said, "lecture_start": _lecture_start, "lecture_stop": _lecture_stop, "week_report": _week_report, "to_phone": _to_phone, "birthdays_soon": _birthdays_soon, "gift_idea": _gift_idea, "decide": _decide, "ask_other": _ask_other, "debrief": _debrief, "research_goal": _research, "watch_web": _webwatch,"what_did": _what_did, "rec_now": _rec_now, "rec_learn": _rec_learn, "rec_why": _rec_why, "rec_less": _rec_less}


def quiet_now(rt) -> bool:
    """True when a proactive line must not be offered: private or paused, muted, focus, and busy moments (a game, a call, a presentation). The rule lives in moment.py."""
    try:
        from .companion.moment import Moment
        return not Moment.capture(rt, None, rt.clock()).speak.ok
    except Exception:
        return False