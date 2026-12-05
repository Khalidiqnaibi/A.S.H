# The 5 Dec session (10:39 - 15:30), every part -- what is wrong, what went right, what to widen

Source: state/journal/2026-12-05.jsonl (what was heard), state/remarks/2026-12-05.jsonl (what ASH said), state/corpus.jsonl (via=rule / via=model), the code. Causes marked **(seen)** I read in the code or the record; **(likely)** I have not reproduced.

## The numbers
56 real lines kept for the day: **31 answered by a rule (55%), 25 by the language model (45%)**. About 75 of the roughly 100 things ASH said were model fillers ("Beep boop, thinking." / "Ooh. Okay, hold on." / "Still working on it. Say stop to drop it.") -- a model answer takes 8-14 s on this machine, so each of the 25 lines cost three messages and about ten seconds. **Eight fixes (below) cover 22 of those 25 lines.**

No emotion sentence anywhere in the day ("I understand you're frustrated" x0, it was x5 on 2 Dec).

## 1. The session, moment by moment
| Time | You | ASH | Verdict |
|---|---|---|---|
| 10:39 | "Your Ash, what's new with you?" | nothing | mis-heard "Hey Ash"; unanswered |
| 10:41 | "What's new with U.S.?" (= "you") | a Wikipedia paragraph on *prefigurative politics* | wrong: a stored lesson matched the sound-alike "U.S."; nobody checked it was about ASH |
| 10:41 | "whats new with you ash" | "I saved 2 more for a good moment and noticed 32 things..." | right, but opaque |
| 10:41 | "Like what?" | filler x2, then "You like what?" | **wrong**: a follow-up to ASH's own count; the 2 saved questions were right there |
| 10:43 | (briefing) "I have 2 questions for you" -> "Ask me, Ash." | asked what CBU and ARM stand for | **right, and the best moment of the day**: the CBU from 2 Dec became a question and you answered it |
| 10:44 | "It's CPU, I was wrong in saying CPU" | "Got it -- CBU is CPU, you was wrong in saying CPU." | kept, but the stored sentence is garbled |
| 10:44 | "It's a type of architecture for CPUs" | "Got it -- ARM is a type of architecture for CPUs." | right |
| 10:44 | "That ignores my VC." (= PC) | model: "ARM stands for Advanced Micro Devices..." | **wrong, twice**: it had just been told ARM is an architecture, and the model invented otherwise (the term ASH was told never reached the model), and "VC" for "PC" is a mishearing nobody mapped |
| 10:45-46 | "Ash, diagnose my B.C." / "Diagnose my PC." | the same ARM paragraph, x3 | **wrong**: the model echoed its own last answer to three different lines; "diagnose my pc" has no meaning route (the PC doctor answered "whats wrong with my pc" 30 s later by rule) |
| 10:46 | "whats wrong with my pc" | "slow mainly because drive C: has only 39.1 GB free. Also, drive E: has only 69 MB free." | rule answered, but **wrong wording**: no percentage (C: is flagged because it is 90%+ full, that is why "39 GB" looked like plenty), and E: (a tiny recovery partition) is noise |
| 10:47-48 | "c has ONLY 39.1 GB? thats alot man what u mean" -> "No, that's not a lot" -> "Not really." -> "If you see that's a little bit of storage, it's your idea of storage that's wrong." | model: "quite a bit of storage used" x4 | **wrong**: a four-line argument the model could not win, because the rule's sentence had left the number without its context |
| 10:49 | "What's your latest update?" | lists the 3 Dec commits | right |
| 10:51 | "I love it." / "I should mute Mike for one minute." (chatter) then "I'll see you next time." | a free-moment remark, then "Later." | fine |
| 11:00 | (tip: "Did you know? control...") -> "i know these and have used them often" | "One sec." ... "You know these and have used them often." "You go ahead, we can continue." | **wrong**: a reaction to a tip went to the model; it should mark the feature known and stop that tip |
| 11:43 | (away digest) "4 notifications: SamsungFlux: ..., WhatsApp from Linda..." | right, but the app is called **SamsungFlux** |
| 11:45 | (a remark) "You keep switching between the-book-the-ultimate-guide-to-rebuilding-civilization-1nbsp and Samsung Flow" | **wrong**: a raw window-title slug ("-1nbsp") said aloud |
| 12:08 | "LEARN FROM THIS C:\...\kb\books" -> "yes" -> "what did you learn from it" | read, kept, answered from the store | **right**; the lesson's name is garbled ("how to invent everything rebuild all of civilization with 96") |
| 12:37 | "what was that notification" | model: "a notification about Skyrim" | **wrong, invented** |
| 12:38 | "nope thats wrong" | "You're right to doubt it -- I can't back that up, so please ignore what I just said." | **right**: the honesty rule worked |
| 12:39 | "what was the latets notification i received" | "I don't know latest notification i received yet -- looking it up first" -> web junk -> model: "I don't have access to your latest notification... not something I store" | **wrong, three ways**: it looked the user's own data up on the web; the web gave junk; the model said it does not store notifications while the same session's digest had listed them. Asked again 15:25 (x2) |
| 13:13 | "its samsung flow not flux" | model: "You mentioned Samsung Flow not Flux. Is there anything specific..." | **wrong**: a correction of a name was not learned |
| 13:54-56 | "ask" / "ask me ash" / "what do you want to ask me" | "You're about to ask something, right?" / the capability list / "You haven't asked me to add anything yet..." | **wrong, three doors**: at 10:44 "Ask me, Ash." worked; the same wish with other wording hit the capability list and the wishes handler |
| 14:18 | (a remark) "You've spent a while on Samsung Flow. What is it?" -> "its an app i use to display my phone..." | "Got it -- Samsung Flow is an app you use to display your phone on your pc and connect." | **right**: curiosity -> a definition kept; it truncated "share files easily" |
| 14:57 | "thats funny" | "Heh -- glad that landed." | right |
| 15:21-24 | "Ugh." / trivia "Yes." / "Technically one." / "Tool." / "I said to bro." | "Not quite" / "Not quite -- it's 2" / **"Taking that as: to bro."** | **wrong**: "tool" and "to bro" are how "two" was heard; trivia knows "2" and "two" only; then **my correction code in front.py rewrote "Tool." to "to bro." and resubmitted it** -- it left the game and went to the model |
| 15:24 | "No, what?" | "I don't know No, what yet -- looking it up first." -> **"Kept: what -- A.S.H asked at 14:18 ..."** -> "Okay -- forgot 1 of them" | **wrong**: the knowing gate looked up "no, what", the learner kept a lesson made from ASH's *own remark* in its history, the next "No" forgot it |
| 15:24 | "I told you two, two, I like the number two bra, what the..." | "I only caught part of that -- say the rest?" then, for "Nothing.": "You haven't asked me to add anything yet..." | **wrong**: the wishes handler took a "never mind" |
| 15:25 | "Pause the music." | "Paused." | right |
| 15:25 | "What's the latest notification?" (again) | "I broke it into latest notification..." then "I don't know the latest notification yet. I'll check for you." | **wrong again**; "I'll check for you" is a promise nothing keeps |
| 15:26 | "Switch to Cloud, then shut down." / "Why are you telling me, just do it?" | the model parrots the line back; then repeats its notification answer | **wrong**: a compound command with a misheard app name; and the model echoed an old answer to an unrelated line |
| 15:26 | "What does your productive model do?" (= predictive) x3 | "Hmm, let me chew on that." / "I don't know... I don't have a specific predictive model." | **wrong**: `src/brain/predictive.py` exists |
| 15:28 | "what does youtube.py do" | "looking it up first" -> "Kept: youtube.py -- a YouTube video is a type of video..." -> "I don't know." | **wrong**: ASH's own source file looked up on the web and a junk lesson kept; the honest "I don't know" is what you praised, but the answer is in the file's docstring |
| 15:29-30 | "tell me the time then switch to Claude then shut down" / "make a plan: ..." | **"I'll open Claude in your browser with: 'tell me the time then switch to Claude then shut down'. That passes your question to them. Go ahead?"** x2 | **my regression**: the new "ask that to Gemini" label took any line naming Claude; the handler never checked there was an ask. It asked first (so nothing was sent -- the safety design held), and you said no twice |
| 15:30 | "shutdown" -> "yes" | confirm, bye | right |

## 2. What went right from earlier fixes (keep, and build on)
- **F1 / the emotion sentences**: none in ~200 lines of a mostly frustrating day.
- **Honesty** (12:38 "please ignore what I just said"; 15:28 "I don't know" -- which you praised as "huge progress").
- **Curiosity / the question queue**: "Good morning. I have 2 questions" -> "Ask me" -> CBU, ARM -> answers kept. Samsung Flow at 14:18 the same. This is the best learning loop ASH has: it came from your own words and was kept with your meaning.
- **Learn from a folder** (12:08) and answering from it with no model (12:09, 12:27).
- **Confirmations are safe**: the wrongly routed "ask Claude" asked first; "no" sent nothing; "shutdown" asked and obeyed "yes".
- **Reactions**: "thats funny" -> "Heh". **Away digest** with notifications. **Reply to a rule line**: "Pause the music." in 1 s.
- **The coverage system itself**: 31 of 56 by rule; `tests/replay_journal.py` (3 Dec) exists to replay a day.

## 3. What is wrong, grouped (seven causes, not 25)
1. **My regression: "ask that to <assistant>" takes any line that names one** (15:29, 15:30). The handler resolves the name and the last question (which was the line itself) and never requires an ask frame. Also, no compound-command plan: "tell me the time, then switch to Claude, then shut down" is three steps ASH can already do.
2. **The model is not given what ASH was just told** (10:44 ARM / "Advanced Micro Devices", 12:37 "Skyrim", 12:39 "not something I store"). Terms and definitions kept from your answers (CBU, ARM, Samsung Flow) are in the store, not in the prompt; and the notification list is not offered as a source.
2b. **The model repeats its last answer to a different line** (10:45-10:46 x3, 15:26). `repeat.check` replaces an answer only when the *same question* is asked again; a *different* question with the *identical* answer inside 90 s passes through as "an answer".
3. **Your own data is looked up on the web.** "latest notification", "youtube.py", "No, what" went through the knowing gate; the learner kept junk, once made from ASH's own remark. Own-data nouns (notification, message, file names, ASH's modules) and fragments must never reach the web.
4. **No door for notifications, for ASH's own modules, for tips, for "ask me".** Each is asked repeatedly across days (notifications 4 times today). The pieces exist: `toasts.py` (stores app + sender), the module docstrings, `_used_features`, the wondering queue.
5. **Mishearings with a stable pattern are not mapped**: PC -> VC / B.C., two -> tool / to bro, predictive -> productive, Flow -> Flux (that one is the notification app's own name, "SamsungFlux", which no one cleaned).
6. **Rules that are right but unexplained**: the PC doctor says "only 39.1 GB free" with no percentage and flags a 69 MB recovery partition.
7. **Fillers and waiting**: three messages and ~10 s for each of the 25 model lines.

## 4. The fixes, ranked by upside per change (each a small commit; the first eight cover 22 of the 25 model lines)
| # | Fix | Where | Size | Covers |
|---|---|---|---|---|
| 1 | `ask_other` requires an ask frame ("ask / put / send / see what ... <name>") and no switch/open/close verb; a compound line goes to the plan first | `jarvis._ask_other`, `askother.py` | 15 min | 15:26, 15:29, 15:30 (my regression) |
| 2 | Notifications by meaning: "what was the latest notification / that notification / any messages from Linda" from the `toasts` store (app + sender), and "notification" never reaches the knowing gate | `toasts.hear` -> a label in meaning_jarvis | 40 min | 12:37, 12:39, 15:25 x2 (4 lines, 3 days running) |
| 3 | Same answer to a different question within 90 s is replaced by "I don't have a better answer than what I just said." | `repeat.check` | 20 min | 10:45, 10:46, 15:26 |
| 4 | ASH explains its own modules: "what does youtube.py / the predictive model / the mind do" from the module docstring (fuzzy by name and sound: productive -> predictive); file-like and own-module names never go to the web | new `selfdoc.py`, knowing gate guard | 45 min | 15:26 x3, 15:28 |
| 5 | What ASH was told reaches the model: terms and definitions from the question queue (CBU, ARM, Samsung Flow) go into the briefing for every model call; "stands for" is never invented when a term is defined | `mindbrief`, `knowabout.gather` | 30 min | 10:44 x2 and every later "what is X" |
| 6 | Sound-alike table for stable mishearings (PC/VC/B.C., predictive/productive, Flux/Flow) and the seed "diagnose my pc" | `phonetic`/`misheard`, `meaning_more` | 20 min | 10:44, 10:45, 10:46, 15:26 |
| 7 | PC doctor says percentage and total ("C: is 91% full: 39.1 GB free of 435 GB"), ignores partitions under 5 GB, and answers "why / is that a lot" from the same numbers | `pcdoctor.py` | 25 min | 10:46-10:48 (the 4-line argument) |
| 8 | A reaction to a tip ("I know these", "I use them") marks the feature as known and stops that tip | `_tip_step`, `_used_features` | 15 min | 11:00 x2 |
| 9 | Names: clean the notification app name ("SamsungFlux" -> "Samsung Flow" by splitting and the apps list), "it's X not Y" is learned as an alias, window-title slugs humanised ("-1nbsp" dropped) | `toasts.app_name`, `desktop`, `misheard` | 35 min | 11:43, 11:45, 13:13 |
| 10 | Trivia: homophones of numbers (to/too/tool/tu = two) and "I said two" is an answer; my front correction never fires inside an active game or makes a 2-word line | `games.py`, `front.py` (my regression) | 20 min | 15:24 x3 |
| 11 | Knowing gate / learner: never learn a stopword or a 1-2-word fragment ("what", "no, what"); never keep a lesson sourced from ASH's own remarks | `knowing.py`, `learnweb._history` | 20 min | 15:24 |
| 12 | "ask me / what do you want to ask me / what are you curious about" go to the question queue; the wishes handler and the capability list do not take them; "Nothing." cancels "say the rest?" | `meaning` label, `wishes.py` guard, pending | 30 min | 13:54-56, 15:19, 15:24 |
| 13 | A follow-up to ASH's own count ("Like what?" after "I saved 2 more") lists them | follow-up on `_last_out` | 30 min | 10:41 |
| 14 | Compound plan: "tell me the time then switch to X then shut down" runs as three steps with the shutdown confirmation last | `tasks.py` step handlers (time, shutdown) | 45 min | 15:26, 15:29 |
| 15 | Fillers: one message, not three, for a model answer (and none for a line that is a statement) | speech/filler step | 30 min | 75 of the day's 100 remarks |

About 7 hours for all 15; fixes 1-8 are about 3.5 hours and cover 22 of 25.

## 5. Where to widen what already works (biggest upside)
- **The question queue is the best loop ASH has -- widen it.** It turned your own "CBU" into a definition in three days. Make every kept definition (CBU, ARM, Samsung Flow) an entry in the glossary *and* in the briefing (fix 5); let "what is Samsung Flow" answer from it instantly, no model; and let the queue ask about what the *model* got wrong today ("I said ARM was Advanced Micro Devices -- you said it is an architecture; keep yours?").
- **Notifications -> a small inbox.** The store already has app + sender: widen it to "any messages from Linda", "what did Omar send", "read my last WhatsApp sender", "what came while I was away" (exists) -- same data, four phrasings, one meaning label.
- **Self-knowledge by module** (fix 4) also answers "what does X do" for any file you point at, which is what you asked at 15:26-15:28 and on 30 Nov, 1 Dec, 2 Dec ("what do you know about your code").
- **Learn-from-folder -> name the lesson** after the book's title (the file's first heading) instead of a mangled sentence.
- **The replay**: `tests/replay_journal.py` should get today's 56 lines as a fixture, with each fix above adding its own expected line (the 2 Dec replay approach), so "fixed" means "this day replays clean".

## 6. My own errors today (so they are on the record)
- The "ask that to <assistant>" handler shipped without checking for an ask frame -- it fired on a compound command twice (fix 1).
- The front correction ("I said X") shipped without checking for an active game or a too-short result -- it hijacked trivia (fix 10).
- Both were caught by the safety design (ask-first, the model fallback) rather than by a test, because the tests used the wordings I expected, not the compound line you actually said. Fix 1 and 10 each add today's exact line as a test.
