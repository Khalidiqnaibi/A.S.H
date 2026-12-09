# 8 Dec 2026, night: wishes, what went right and wrong, and how the brain should work

Follows `session-2026-12-08-evening-dissection.md`. Three parts: (1) what the user asked for and what was done about it, (2) the hippocampus (where-engine) tonight, right and wrong, (3) the design for a BMO/JARVIS-style ASH and a review of the brain's structure.

## 1. The user's wishes and the faults they pointed at

Wishes on record (`state/wishes.json`):
1. "Just switch to a tab."
2. "Add your own commentary on things, not be so stale."

Said in chat tonight:
3. "Make it suggest downloading the stuff it needs that is not on the PC."
4. "The yeses were all mine, it keeps dropping them."
5. "Linda is my sister and it heard it wrong."
6. "ASH should be like BMO or JARVIS: more talkative when I'm in the mood, tells me about Raspberry Pi then suggests something, asks a curious question, brings up a memory."

| # | Fault | Cause | State |
|---|---|---|---|
| 4 | "Yes." dropped | the echo guard matched a one-word reply against ASH's longer sentence that contained the word | **Fixed, pushed** (`bac0091`): a short reply after ASH finished is an echo only if ASH said just that; tested |
| 5 | "Linda is my sister" heard as "assistant" | speech recognition; "assistant" is also a real role, so it was kept as heard; a plain statement without "remember" was not handled by the right handler | **Fixed, pushed** (`03f23ad`): plain statements are kept; "assistant" is offered back as "Did you mean sister?" and kept only on a yes; tested |
| 3 | Missing tools never mentioned (screen reader rapidocr, webrtcvad, the second-pass speech model) | the doctor knew, nothing else asked it; "can't see it" blamed the screen | **Coded and tested, committed with this document**: "what are you missing?" names each piece and what it is for and asks to download; a yes installs exactly what was offered (pip, in a thread, injectable installer in tests); a click that fails because the reader is absent says so. Not yet done: the proactive once-only suggestion at a calm moment; the speech model download (not a pip package) |
| - | Hippocampus not saved at shutdown | `Ambient.stop()` does not save the temlink engine; 21:26-21:33 lost | **Not fixed** |
| 1, 2, 6 | Switch to a tab; commentary; talkativeness | see part 3 | **Not built** |

## 2. The hippocampus (where-engine) tonight

**Right**
- The pc map and the people map were built.
- The people environment was correct (you, your sister, Linda and the others).
- It spoke no wrong guesses and stayed silent when unsure.
- The file stayed small (244 KB).

**Wrong**
- It never answered anything aloud tonight.
- "Linda is my assistant" never reached it (now fixed upstream).
- The conversation map was polluted with mishearings: "huh yo", "botted", "breath f11", "assistant".
- The pc map had only 4 nodes and 5 edges: the last save was 21:26 and there is no save on stop.
- No shadow log was produced.
- The free-moment gap question never fired.
- The saved question was handled by a different system and refused five times.
- "again" and "that" were not resolved by it.
- The day and place maps are empty.

## 3. Making ASH like BMO / JARVIS

### What the popular AIs do
| AI | Trait worth copying |
|---|---|
| JARVIS / FRIDAY | brief answer, then one relevant thing tied to what you are doing; dry wit |
| BMO | curious, playful, naive questions, says how it feels, brings up shared history |
| TARS | the personality is a setting you control |
| Samantha (Her) | follows up on what you care about, remembers details |
| Baymax | checks on you, offers once, does not nag |
| Data | curious about human things, and says so |

### The mechanism: an engagement dial and an answer tail
- **Dial:** one number about the user with three tiers: quiet (answer only), normal (answer plus one fact), chatty (answer plus a tail).
- **Up:** the user answers a tail ASH offered, messages get longer or faster, affect words or laughter, evening, a topic the user chose to expand.
- **Down:** "ok" or no reply to a tail, busy or focus mode (zero).
- **Tail:** exactly one extra thing after the answer, chosen from what ASH really holds on the topic: a suggested next step, a curious question, a memory callback ("last time you were wiring the camera"), or its own short comment.
- **Example, Raspberry Pi:** the user asks about the Pi, ASH answers, then in chatty mode adds one of: "You mentioned a Pi project on the 3rd. Is this the same one?" or "Want me to look up which Pi model fits it?"
- **Guard rails:** at most one tail; never after a command; a tail only states things ASH holds; three ignored tails in a row drop a tier; the kind of tail the user accepts becomes a learned preference.
- **Rules choose, the model only words it** (consistent with: the model never routes).
- Wishes 2 and 6 are this one feature.

### Review of how the brain is wired
1. **Order of a hand-written chain decides behaviour.** `ambient.py` is 13.6k lines with about 166 handlers in one `if` chain, 89 regex-only. Fix: a registered router with priorities and a per-turn trace of which handler took the turn and why.
2. **Too many separate "waiting for a yes" slots** (jarvis, guess, wonder, and the two added tonight: the sister offer and the install offer). Fix: one pending-offer stack that every yes goes to first.
3. **Mic filters do not know the conversation state.** Echo, address and attention gates each have their own thresholds. Fix: while ASH waits for an answer, short replies skip the echo drop and the wake-word requirement.
4. **Mood is scattered** (`feelings`, freemoment mood, `personality` flavor, `affect` gate, `answerctx`) and only touches free moments and a one-word remark. Fix: one user-state record (mood, energy, busy, engagement) updated every turn and used everywhere, including the dial.
5. **Memory is spread over at least six stores** with copy functions between them, and mishearings go straight in. Fix: a confidence gate before anything is written, and one recall call that returns cited items (needed by callbacks).
6. **The hippocampus is a shadow, not a participant.** Wire it to callbacks, next-app suggestions and a cleaned conversation map (content words only); save on stop; feed the day and place maps.
7. **Failures are logged but not learned from.** Fix: a per-user mishearing lexicon learned from corrections (assistant to sister), and bias the speech model with names the user told it.
8. **The doctor's knowledge is not used by the rest.** Fix: a capability registry every "can't" answer consults and every suggestion draws from.
9. **Dissections do not become tests.** Fix: a replay harness that feeds a day's transcript through the runtime with fake executors and asserts what ASH said.

### Suggested build order
1. Save the hippocampus on stop, plus the write gate for mishearings.
2. Dialogue-aware mic (the yes fix, generalised).
3. One user-state record and the engagement dial.
4. The tail picker (suggest, curious question, callback, comment), Pi flow as first test.
5. The single pending-offer stack.
6. The handler router with a per-turn trace.
7. The capability registry (finishing the download suggestion, including a once-only calm-moment suggestion).
8. The replay harness.

## 4. Built the same night (the build order, steps 1-8)

Every step is its own commit on master, with its tests.

| Step | Commit | What it does now |
|---|---|---|
| 1 | `4c5f025` | The where-engine is saved in `Ambient.stop()`. A subject that is the recogniser's noise (filler words only, a word glued to digits, no word of 4+ letters: "huh yo", "breath f11") never enters the conversation map. |
| 2 | `8e7a0f5` | For 20 s after ASH asks a question, the answer is heard without the wake word (`echo.guard.awaiting`). The recogniser's hint said "Talking to Ash, my assistant." -- that is the likely reason "sister" came out as "assistant"; it is now "Talking to Ash." |
| 3 | `734add6` | `userstate.py`: one record of the person (engagement, mood). The dial rises when they take up what ASH offered, falls on "ok" and on three ignored offers, drifts back over ~20 min, and is set by "talk more" / "talk less" (held for an hour). Focus mode is always quiet. |
| 4 | `671e6ab` | `tail.py`: after an answer about a subject, at most one more thing. Quiet: nothing. Normal: only a real memory ("We talked about X on 3 December too.", from the where-engine's day maps). Chatty: a memory, an offer to look further (a yes really starts the look-up) or a curious question, ordered by which kind the person takes up most. Never after a command or ASH's own question; one per two minutes; a subject once per half hour. |
| 5 | `60bfeb5` | A bare yes or no answers the newest open question: older offers are closed first (`dialogue.newest_only`). The install, relation and JARVIS offers are now in the dialogue card. |
| 6 | `e4b9a83`, `b762160` | One log line per turn: `Turn: 'heard' -> handler (act, focus, dial): 'said'`. "Which part of you answered that?" says the handler and how the line was read. This is a trace on the existing chain, not the full router rewrite. |
| 7 | `1adf144` | Missing optional tools are offered once at a calm moment (a free-moment activity): not again for a day, nor for a week after a no. "What are you missing?" asks any time. |
| 8 | `4096819`, `9ca8d37` | `tests/replay_log.py` (beside the older journal-based `tests/replay_day.py`): a day's heard lines from `logs/ashd.log`, said again to the test runtime (fake executors, fake model), as a table, checked against `tests/replay/*.json`. Tonight's file checks "Ash, Linda is my assistant." and the "Yes." lines. |

### What the replay of tonight (19:00-21:33, 93 lines) found
- "Ash, Linda is my assistant." -- the real line had "Ash," in front, which the new relation handler did not accept. Fixed in `4096819`.
- The replayed "Yes." to the download offer started a **real** pip install in a background thread. The process ended first and nothing was installed (checked: none of the packages is present; onnxruntime dates from August). Fixed in `9ca8d37`: only `ashd.py` (which sets `ASH_ALLOW_INSTALL=1`) may install.
- "Ask." and "Ask me." still get no answer at all. Open.
- "A.S." (a mishearing of the name) goes to the model. Open.

### Not done
- The handler router as data (priorities instead of the hand-ordered chain): only the trace was added.
- One memory recall call over all stores, and a write gate beyond the topic filter (people and facts still take what was heard).
- A per-user mishearing lexicon learned from corrections (`misheard.py` exists for "I said X, not Y"; it is not fed by the relation offer).
- Day and place maps of the where-engine are still not fed.
- The speech-model (`small.en`) download is not part of the offer (it is not a pip package).
