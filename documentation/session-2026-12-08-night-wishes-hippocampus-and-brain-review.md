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
