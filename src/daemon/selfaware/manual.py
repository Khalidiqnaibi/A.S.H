"""
src/daemon/selfaware/manual.py

ASH's own manual, kept in its core memory.

Core memory holds who ASH is and the rules it keeps (core_memory.json). This
adds what it can and cannot do and the words that make it do them, one entry
per area, category "capability". Retrieval is by meaning, so when someone asks
"can you remind me when I get home?" the reminders entry comes back, and the
model answers from it instead of guessing. Entries are plain statements of
fact written to match what the code really does, including the limits.

`seed(core)` writes them under fixed ids: new ones are added, changed ones
updated, ones the user edited by hand under a different id are left alone.
It runs at start-up, so the manual never falls behind the code. What is
actually switched on *here* is answered live by "what can you do?" (honest.py).
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Tuple

logger = logging.getLogger("ash.daemon.selfaware.manual")

# (id, priority, text)
ENTRIES: List[Tuple[str, int, str]] = [
    ("overview", 6,
     "ASH manual, overview. ASH can: set reminders, timers and alarms; remind you when you get home; watch things and "
     "tell you when they happen; open, switch to and close apps; control music; do several steps after you approve a "
     "plan; keep scenes, quiet time and focus mode; answer short who/what facts from Wikipedia; read your calendar, "
     "weather and mail when set up; remember people, what you tell it and what you like; play games and tell stories; read or copy "
     "your clipboard when asked; show a face and clock. ASH cannot browse the web, make calls, "
     "buy things or see your location. Emails and texts: drafted, read back, sent only on \"send it\". Ask \"what can you do?\" for what is switched on right now."),
    ("control", 5,
     "ASH manual, computer control. By voice, for whatever is in front of you: \"press space\" / \"click space\" / \"press enter\" / \"press control S\", \"full screen\", "
     "\"scroll down\" / \"scroll up a lot\", \"click\" / \"double click\" / \"right click\", \"move the mouse left\", \"click subscribe\" (it finds the words on the screen), "
     "\"type hello there\", \"copy\", \"paste\", \"undo\", \"new tab\", \"close this tab\", \"go back a page\", \"minimize\", \"show the desktop\", \"take a screenshot\", "
     "\"what devices are connected\", \"what games do I have\", \"open <a game or app>\", \"restart yourself\". Delete, closing a window and long typing ask first. "
     "Never into a window on the privacy blocklist or while privacy mode is on, and never lock, Run or Ctrl+Alt+Delete."),
    ("dictation", 5,
     "ASH manual, dictation. \"Start dictating\" and everything you say is typed into the window in front, with \"comma\", \"full stop\", \"question mark\", \"new line\", \"new paragraph\", \"open quote\" / "
     "\"close quote\"; \"scratch that\" removes the last phrase, \"read that back\" says it; \"stop dictating\" ends it. It also ends on its own after ten quiet minutes, in a window on the privacy "
     "blocklist, or in privacy mode. Nothing typed is kept in memory."),
    ("reminders", 5,
     "ASH manual, reminders/timers/alarms. Say: \"remind me in 20 minutes to check the oven\", \"remind me tomorrow at 9 "
     "to send the report\", \"set a timer for 5 minutes\", \"wake me up at 7\". Right after one goes off, \"snooze\" or "
     "\"snooze 10 minutes\" brings it back. \"What are my reminders?\" lists them; \"cancel the timer\" drops them. They "
     "survive a restart and are said even in quiet time, but not while muted or paused. They are one-time, not repeating."),
    ("home", 5,
     "ASH manual, \"remind me when I get home\". Say \"this is home\" once while on your home Wi-Fi, then \"remind me "
     "when I get home to water the plants\". ASH says it when the laptop rejoins that network after being away a few "
     "minutes. \"What's waiting for me at home?\", \"cancel my home reminders\". It knows home only as a network name: "
     "it has no GPS or location, and only works while ASH is running on the laptop."),
    ("watch", 5,
     "ASH manual, watching. Say \"tell me when the download finishes\", \"let me know when Chrome closes\", \"tell me when "
     "the battery is charged\" (or \"at 80%\"), \"tell me when the CPU calms down\", \"tell me when report.docx changes\". "
     "It says it once, drops it after a day, and \"stop watching\" cancels. It can't watch a website or a build it has no "
     "view of, and says so. It also warns once a day if the disk will fill within two days."),
    ("apps", 5,
     "ASH manual, apps. Say \"open Outlook\", \"switch to Chrome\", \"close Word\" (it asks first, and closing is a polite "
     "request so the app can still ask to save). Only apps it knows by name, plus any added under desktop.apps in "
     "daemon.json. \"Run my morning check\" runs a routine you kept. It cannot click inside apps or type for you."),
    ("music", 5,
     "ASH manual, music and photos. \"Pause the music\", \"play\", \"next song\", \"previous track\", \"turn it up\", \"mute "
     "the sound\", \"make it louder\", \"lower the volume a bit\", \"play some music\": sent as media keys, so it works with Spotify or a browser video without knowing which. \"Take a "
     "photo\" saves one webcam frame to Pictures/ASH, only when asked and never while privacy is on. It can't pick a "
     "specific song or playlist."),
    ("plans", 5,
     "ASH manual, several steps at once. \"Open Outlook, set a timer for 25 minutes and turn off the desk lamp\": ASH "
     "shows the plan and asks \"Go ahead?\"; yes runs each step and says what came of each. \"When I say get me ready for "
     "the meeting, open the agenda and set a 25 minute timer\" keeps it as a named task. Or just do it, then say \"save that as start work\" (or \"save the last three things as "
     "quiet desk\") and it keeps what you just did; saying the name later shows the plan and asks once. \"What tasks do "
     "you know?\" lists them, \"forget start work\" removes one. Only steps it can already do."),
    ("samsung", 4,
     "ASH manual, Samsung Notes. Say: \"new Samsung note called Lecture 5 saying hash tables are fast\", \"write buy milk "
     "in Samsung Notes\", or \"start a Samsung note\" and dictate until \"that's the note\". ASH reads back what it will "
     "write and waits for a yes, then drives the app for a few seconds (it takes the mouse) and checks the note really "
     "arrived; if not, the text stays on your clipboard. \"Add X to my Groceries Samsung note\" works only for plain text "
     "notes with one match. Never into a PDF, handwritten or picture note. \"List/read/find ... in my Samsung notes\" "
     "reads the app's database, read-only. Your own voice only."),
    ("timetable", 5,
     "ASH manual, your timetable. Tell it once: \"my NoSQL class is on Sunday and Tuesday from 10 to 11:30\" (or \"I have "
     "databases every Monday at 2pm for 2 hours\"). Then \"when is my next class?\", \"when is my NoSQL class?\", \"do I have "
     "class tomorrow?\", \"how long until my class?\", \"what's my timetable?\". It says so 10 minutes before a class starts, "
     "stays quiet while you are in one, and never guesses a class time it was not told. \"Remove my NoSQL class\" or "
     "\"clear my timetable\" take them off."),
    ("home_devices", 4,
     "ASH manual, lights and plugs. \"Turn on the living room lights\" works through Home Assistant, and only if a Home "
     "Assistant address is set up in daemon.json; otherwise ASH can't. A guest's voice can't do this."),
    ("quiet", 6,
     "ASH manual, quiet and focus. \"Quiet for an hour\", \"quiet for forty five minutes\", \"quiet until 9\", \"go to sleep\" (wake up ends it): ASH stops "
     "volunteering but still answers you. \"Focus for 45 minutes\", \"do not disturb until 3\", \"I'm done focusing\": "
     "same, and it tells you in one line what it held back. So does saying where you are (\"I'm in lecture\", \"I'm in a "
     "meeting\", \"I have an exam\", \"I'm driving\") or \"stop interrupting me\"; \"I'm done\" ends it. Reminders and watches still go off. It silences itself "
     "only, not other apps' notifications."),
    ("scenes", 5,
     "ASH manual, scenes. \"Work mode\" (quiet 90 minutes, curious face), \"wind down\" (quiet 2 hours, sleepy), \"break "
     "time\" (quiet 15 minutes). A scene can also open listed apps and say a line, and the reply names only what really "
     "happened. \"End work mode\" or \"I'm back\" ends it; \"what scenes do you have?\" lists them. Add your own under "
     "scenes in daemon.json."),
    ("pretend", 4,
     "ASH manual, pretend play. \"Be a pirate for ten minutes\", \"talk like a robot\", \"pretend you're a detective\" "
     "(pirate, robot, wizard, detective, butler, cowboy, grandma, kid, BMO, or any \"a ...\" character): the model words "
     "its answers in that voice, still true. Timers and facts stay plain. Ends on time (default 10 minutes, at most an "
     "hour) or at \"be yourself\"."),
    ("greetings", 4,
     "ASH manual, greetings. \"Good morning\" gets a greeting by the real clock plus the morning briefing the first time "
     "that day; \"good night\" gets a recap of the day. \"Brief me\" or \"what's my day look like\" gives the briefing "
     "any time; \"how was my week?\" gives the weekly review."),
    ("facts", 5,
     "ASH manual, facts. \"Who was Ada Lovelace?\", \"what is a black hole?\", \"what does ephemeral mean?\" are answered with "
     "the first sentences of the Wikipedia article, quoted, with \"(Wikipedia)\" after. Only the topic is sent to "
     "en.wikipedia.org. It cannot search the open web or give news; \"look into X\" researches in the background "
     "from Wikipedia, your own files and what you've told it, and reports later."),
    ("memory", 5,
     "ASH manual, memory. \"Remember Lieth is my friend\", \"remember my brother is Omar\": parsed and stored as people and "
     "relations, and the reply says exactly what was stored. \"Who am I?\" and questions about people it knows answer "
     "from that. \"Undo that\" reverses the last thing it learned or set up (within ten minutes); \"forget what I said "
     "about Omar\" removes that subject. It mentions events you say are coming (\"I have an interview Thursday\") and "
     "asks how they went."),
    ("face", 5,
     "ASH manual, the face. It reacts by itself: thanks gets love, a laugh gets a big smile, bad news gets sad, "
     "\"good night\" gets sleepy, and it looks around and blinks when idle. Ask for one: \"smile\", \"look surprised\", "
     "\"wink\"; \"what faces can you make?\" lists them. Clicking the face in the console pats it. The console tints with "
     "its mood and turns into a clock after two minutes untouched."),
    ("privacy", 6,
     "ASH manual, privacy and senses. \"Privacy mode\" turns the microphone, camera and screen capture off at once; "
     "\"privacy off\" in the console restores them. \"Turn off the mic\", \"turn on the camera\" (camera and screen only "
     "come on when said to ASH). Nothing is sent anywhere except what a feature says it sends. \"Learn my voice\" lets "
     "it tell you from a guest. A guest still gets answers, but is refused anything that acts or is private: opening or "
     "closing apps, scenes, plans, clipboard, home reminders, turning the mic/camera/privacy or ASH itself off, and "
     "changing or forgetting your voice."),
    ("clipboard", 4,
     "ASH manual, clipboard. Only when switched on in daemon.json and only when asked: \"what's on my clipboard\", "
     "\"summarize my clipboard\", \"copy that\" (copies what ASH last said), \"clear my clipboard\". It never watches the "
     "clipboard and never reads out or passes on anything that looks like a password or key."),
    ("info", 4,
     "ASH manual, weather, calendar and mail. Weather, calendar (an .ics file or link) and mail need setup in "
     "daemon.json; without it ASH can't tell you. Mail is read-only: who wrote and when, never sending or replying. "
     "\"What's on my calendar today?\" and the briefing use it; the console's heads-up cards show what starts within "
     "the hour."),
    ("games", 4,
     "ASH manual, games and stories. \"Let's play a game\": guess the number, a quiz about your own people, word "
     "association, twenty questions, riddles and trivia; \"stop\" ends it. It can tell stories. It sometimes offers a "
     "game when it's been quiet and you seem well."),
    ("care", 4,
     "ASH manual, looking after you. After long stretches at the computer it may suggest a stretch, water or a break "
     "(at most once an hour, only at a free moment). \"No more nudges\" stops it until restart. It celebrates "
     "birthdays and long streaks, and \"tell me something good\" recalls good moments."),
    ("routines", 4,
     "ASH manual, routines. ASH notices when you open the same apps in the same order on several days and asks once "
     "if it should remember that as a routine; yes saves it, and \"run my <name>\" opens them in order."),
    ("explain", 5,
     "ASH manual, explaining itself. Every reply in the console has a small tag saying how it was made (model, tool, "
     "rule, Wikipedia...); tapping it shows why. Things ASH sets up or learns appear with an Undo button."),
    ("models", 4,
     "ASH manual, which model answers. Facts, timers and commands are done by rules and tools, not the model. The "
     "language model words the rest. If a small second model is set (llm.light_model in daemon.json, or "
     "ASH_OLLAMA_LIGHT_MODEL), small talk like hello, thanks, how are you gets the small model for a faster reply, and "
     "questions, tasks, pictures and pretend play get the main one. Neither can browse the web."),
    ("taste", 5,
     "ASH manual, likes and dislikes. Say \"I love Interstellar\", \"I can't stand horror films\", \"my favourite band is "
     "Radiohead\", \"I listen to lo-fi when I'm coding\", or about someone else, \"Ali likes jazz\", \"he hates cilantro\" "
     "(he/she is whoever you just mentioned). Ask \"what do I like?\", \"what do I hate?\", \"what music do I like?\", "
     "\"what does Ali like?\", \"do I like jazz?\": answered from what you said, never guessed. Saying the opposite later "
     "replaces it. \"Undo that\" reverses the last one; \"forget Interstellar\" or \"forget Ali\" removes it. It is used "
     "only to suggest what to watch, listen to or eat. Learned from what is said and, more weakly, from what you "
     "play (see the playing entry). A guest's voice never adds to it."),
    ("playing", 4,
     "ASH manual, what is playing. ASH sees what song or video is on from player window titles only (Spotify, a "
     "YouTube, Netflix or SoundCloud tab, VLC, mpv, foobar2000), never the screen or sound. Played to the end counts "
     "a little for it, skipped within thirty seconds against it; what you said always stands. \"What's playing?\" "
     "tells you; \"I love this song\" or \"I can't stand this\" keeps that song; \"do I like this?\" answers. "
     "Limits: a title says what is open, not that it is audible, so a paused tab looks playing; a browser shows its front tab only; Stremio has no "
     "title; a guest's music counts as yours. sensors.now_playing turns it off."),
    ("browsing", 4,
     "ASH manual, browser tabs. Off until switched on (sensors.browser_tabs in daemon.json, plus the ash-tabs "
     "extension). Then a local ledger of time per site and category, no model; never private windows, banks, mail, "
     "chat, health or adult pages, nor page text or addresses. Ask \"what have I been browsing this week?\", \"when do "
     "I focus best?\", \"how many tabs do I have open?\", \"compare today with yesterday\", \"any suggestions?\". "
     "Control it: \"don't record the next hour\", \"never track youtube\", \"tag acme.dev as work\", \"keep social "
     "under 3 hours a week\", \"export my browsing data\", \"forget my browsing\". A guest is refused."),
    ("camera", 4,
     "ASH manual, the camera. Looking when asked is on (vision.enabled in daemon.json, on by default; background watching needs "
     "sensors.camera, which is off). When asked: \"look around\", "
     "\"what am I holding?\", \"remember this as my blue mug\", \"remember Omar's face\", \"who's this?\", \"is this my "
     "mug?\", \"where are my keys?\", \"what have you saved?\", \"forget Omar's face\", \"save that photo\". It keeps "
     "labels and numbers, not pictures, only on this computer, and never looks in privacy mode or for a guest. Things are "
     "told apart by colour and shape and can be mixed up; faces need the face models (python ashctl.py vision install). "
     "With presence on it knows who is here and holds private read-outs while a stranger is in view."),
    ("learning", 4,
     "ASH manual, what ASH learns about you. It learns likes and dislikes (what you say, and what you play), how you "
     "browse (if tabs are on), and how welcome its own remarks are, per kind and per what you're doing (coding, "
     "gaming, leisure). \"How are your nudges landing?\" says what it learned; \"forget how I react\" resets it. The "
     "console's \"What I'm learning about you\" panel lists it all. Learned by counting, not by a model; every part can "
     "be forgotten by voice."),
    ("screen", 5,
     "ASH manual, the screen. With screen capture on, ASH knows which window is focused and what it is called (the file "
     "or page, the project, the app). \"What do you see?\" or \"what's on my screen?\" makes it look at that window, say "
     "what kind of screen it is and read out the gist of the words. It never looks at its own window or terminal, at "
     "windows on its blocked list (passwords, banking, calls). Chats and mail on screen it may read: protection for those "
     "is off by default, and privacy.protect_private_content in daemon.json turns it on. It cannot click or type."),
    ("activity", 4,
     "ASH manual, what you do. ASH keeps one short sentence for each real stretch of work (\"spent 12 minutes on brain.py "
     "in A.S.H\"), keeps topics that connect to something it already knows, and at a free moment may ask what one of "
     "them is. It uses window titles and a few keywords, never the text on screen. \"What was I doing this morning?\" "
     "is answered from it. activity.enabled in daemon.json turns it off; ashctl activity shows it."),
    ("occasion", 4,
     "ASH manual, what goes with what. ASH links what you play to what you were doing: once a song or show has played "
     "through at least three times, mostly with the same kind of program in front, it keeps \"you listen to this while "
     "coding\". It can tell editors and IDEs (coding), Word and Obsidian (writing), Office and chat tools (working), PDF "
     "readers (reading), Figma and Photoshop (designing) and games (gaming); a browser or terminal says nothing, so it "
     "guesses nothing, and idle time is not an activity. Ask \"what do I listen to while coding?\". What you say, like "
     "\"I listen to lo-fi while I'm studying\", stands over what it saw. It uses program names only, never titles or "
     "screen text."),
    ("game", 5,
     "ASH manual, when you game. When a game is up -- a known one like League of Legends or Valorant, or any program "
     "that fills the whole screen -- ASH gets out of its way: it drops to idle priority, pauses the screen sensor and "
     "the microphone, lets go of its vision model, tells Ollama to unload, and says nothing unprompted. It waits 8 "
     "seconds before acting and 45 after the game ends, then everything comes back by itself. \"ashctl game\" says what "
     "it is doing; game_mode in daemon.json turns any part off. Limits: with the mic paused it cannot hear you, and "
     "the first question after a game takes a few seconds while the language model loads again."),
    ("limits", 7,
     "ASH manual, what ASH cannot do. It cannot browse the web or open links, send chat messages, make calls, buy or order "
     "anything, know your location, control other people's devices, or see the screen unless screen capture is on (or you "
     "say \"look at my screen\"). Email and texts it can send, only after reading the draft back and hearing \"send it\" "
     "(email needs email.allow_send; texts need KDE Connect). It must never say it did one of these: only say something "
     "was done when a tool really did it."),
]


def _rid(slug: str) -> str:
    return f"manual_{slug}"


def seed(core: Any) -> Dict[str, int]:
    """Write the manual into core memory (a CoreMemoryEngine). Idempotent."""
    stats = {"added": 0, "updated": 0, "same": 0}
    store = getattr(core, "store", None)
    if store is None:
        return stats
    from src.memory.core.core_model import CoreRule
    now = time.time()
    changed = False
    for slug, priority, text in ENTRIES:
        rid = _rid(slug)
        cur = store.rules.get(rid)
        if cur is None:
            store.rules[rid] = CoreRule(rule_id=rid, category="capability", text=text, priority=priority,
                                        hard=False, created_at=now, updated_at=now)
            stats["added"] += 1
            changed = True
        elif cur.text != text or cur.priority != priority:
            cur.text, cur.priority, cur.category, cur.updated_at = text, priority, "capability", now
            stats["updated"] += 1
            changed = True
        else:
            stats["same"] += 1
    if changed:
        try:
            store._save()
            core._rebuild_index()
        except Exception:
            logger.exception("Could not save the manual into core memory")
    return stats
