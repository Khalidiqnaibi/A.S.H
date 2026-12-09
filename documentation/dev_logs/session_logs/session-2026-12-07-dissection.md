# The 7 Dec session (14:01 - 14:49) and the last 200 commits -- what is wrong, what went right, where the most upside is

Source: state/journal/2026-12-07.jsonl (what was heard), state/remarks/2026-12-07.jsonl (what ASH said), state/corpus.jsonl, `git log -200` (2 Dec to 7 Dec), and the code. **(seen)** = read in the record or the code; **(likely)** = not reproduced.

## 1. The numbers
- **113 real lines kept for the day: 90 by a rule (80%), 23 by the model (20%).** On 5 Dec it was 31 of 56 (55%). The routing got much better: this is the result of the 6-7 Dec work.
- The session is mostly *driving the computer by voice* (about 85 of ~110 lines: switch, click, scroll, tabs, keys, close, full screen). So the control layer is where the day was won and lost.
- **Latency is the new problem**: a click, scroll or key took **12-25 s** to be answered (14:03:57 -> 14:04:15, 14:04:26 -> 14:04:43, 14:21:19 -> 14:21:36, 14:44:36 -> 14:44:48, 14:45:01 -> 14:45:17); a model answer took up to **105 s** (14:16:44 -> 14:18:24) because memory was at 93% and the language model had been let go (14:10:32). Cause of the first (seen): `actlook.py` reads the screen (OCR) before and after every click/scroll/key to say "The screen changed after it" -- two OCR passes on a machine at 93% memory. Replies then arrive for the *previous* line, so they interleave ("Ash, switch to this code" at 14:04:44 is answered at 14:05:05 with "Scrolling down, but the screen looks the same").

## 2. The last 200 commits (2-7 Dec), read as a whole
| What | Commits | Meaning |
|---|---|---|
| New answers by rule for what/how questions ("what time is it in Tokyo", "how fast are you", "what are you unsure about", "what's left for today", "keep it simple", "how long has Chrome been open") | ~41 | Coverage went up (55% -> 80% by rule). Good: each one removed a 10-100 s model call. |
| Route / guard fixes (never look up the words of a command, "what?" says the last line again, "no" to a shutdown question, "stop" with nothing to stop, say control is off instead of acting) | ~46 | Each is a collision between two handlers found by a live run. They are the same bug class (below). |
| My 2-5 Dec work (JARVIS 15-22, lecture notes, passages for documents, fixes 1-13) | ~31 | Built; 13 fixes of the 5 Dec list pushed, **fix 14 (compound plans) and 15 (fillers) not finished**. |
| Live-run / replay tooling (replay_day, replay_journal, run_fast, parallel test runner, live harness that refuses every launch/click) | ~16 | The right direction: real lines replayed after each change. |
| Documentation / status notes (including "100 more proposals (143-242)") | ~6 | A checklist ASH reads for its own next steps. |
| Everything else (self-knowledge: forecasts, "how often are you right when you're sure", scored routes, codegraph; learn-how-to-learn-from-YouTube; Speak Japanese) | ~60 | Wide, mostly additive. |

**What the diff shows (seen):** +15,628 lines, -567 lines; `ambient.py` is now 13,100 lines (11,678 on 5 Dec); 224 modules, 414 test files. Almost nothing is removed or merged. The two commits that *remove* things ("Remove a method defined twice", "Remove values that were written and never read") each found a real bug. **The risk is not missing features: it is handlers colliding.** Every wrong answer of this session that was not a mishearing is two handlers (or a handler and the model) both able to take one line.

## 3. The session, in order (what went wrong, what went right)
| Time | You | ASH | Verdict |
|---|---|---|---|
| 14:01 | "Ash, Pause." / "Pause my video." x3 | "Nothing seems to be playing." x2, then "Paused." | **wrong x2**: the video was playing; the third try pressed the key. The "check something is playing" guard (6 Dec) refused a legitimate pause twice. |
| 14:02 | "Switch to the scroll." | "The Elder Scrolls V: Skyrim ... isn't open. Want me to open it?" | a mishearing taken as a game; acceptable as a question |
| 14:02-14:06 | "Click hot or cooler" / "click what are cooler" / "Click Quarter Cooler" / "Click water cooler" (4 tries) | "I can't see 'X' on the screen." each time | **wrong**: four mishearings of one target, no help. It never offered the nearest labels that ARE on screen, nor "say 'number the screen' then 'click 3'". |
| 14:03 | "Switch to yourself" x3 | "Here I am." (+ "Sorry -- that's been a mess.") | works; the repair apology fired 4 times in the session |
| 14:03-14:04 | "Fullscreen" -> "Full screen." | ok. "Scroll down" x2 | 18 s and 17 s to answer; replies out of order |
| 14:06-14:09 | "Learn from Google how to copy and paste" -> "Kept: copy -- Copy: Look up copy in Wiktionary, the free dictionary.; paste -- What it is: Paste: up paste in ..." | "Nope." -> "forgot 2"; again -> "forgot 3" | **wrong**: dictionary-page boilerplate kept as lessons, twice |
| 14:08 | "Ash, remember, copy is Ctrl plus C." -> "Noted: copy is Ctrl plus C." -> "How to copy?" -> "You can copy and paste using Ctrl plus C and Ctrl plus V." -> "Why did you say that?" -> a true explanation | **right**: teaching, using what was taught, and explaining (31 s for the model answer) |
| 14:10-14:11 | "Open on YouTube." / "Open up YouTube." x2 | nothing (three times) | **wrong**: said without "Ash", an imperative about a site with ASH clearly in the room; ignored while "Screen capture on." and "Mic off" at the same moment were taken |
| 14:13 | "Ash, Open Youtube in a new tab." | "I can't see your browser's tabs -- the ASH tabs extension isn't connected." | the extension is not connected, so every tab command that needs it fails (also 14:23:46) |
| 14:13 | "Look up YouTube." / "Google, YouTube." | "You told me: a YouTube video is a type of video that is on YouTube..." x2 | **wrong**: "look up / google" is a web search; the junk lesson from 5 Dec ("youtube.py -- a YouTube video is a type of video...") is still in the store and a read-back door took the line |
| 14:13 | "How can you open up tabs on my browser?" | **opened a new tab** | **wrong**: a *how* question taken as the command "open up tabs" |
| 14:14 | "Close it." | "Close Discord? ..." | **wrong**: "it" meant the tab ASH had just opened; ASH took the app switched to earlier |
| 14:14 | "Close the new tab and edge." | "Did you mean 'close this tab' or 'new tab'?" -> "New tab." -> **opened another new tab** | **wrong x2**: a two-step close not parsed; the "did you mean" offered the *opposite* action, and answering it ran it |
| 14:14 | "Close the new tabs." | filler x2, then "I see you've closed some new tabs." | **wrong**: the model claimed an action; 40 s |
| 14:15 | "Close this window." -> "Yes." | "Closed the window." | right (confirm, then act) |
| 14:16-14:18 | "Right, right YouTube." / "Right, YouTube." | model, 105 s: "You've mentioned YouTube. Do you want to look something up there, or was that a reference?" | **wrong**: "Right, YouTube" is "Write/Open YouTube" (a stable mishearing); a 105 s cold-model answer to a 2-word fragment |
| 14:18-14:19 | "Yes." / "Come on." | "Hmm, let me chew on that." / "I don't have anything new for that one..." / "I'm not sure I heard that right -- I got 'Come on'. Can you say it again?" | the echo guard (fix 3) fired correctly once; but asking someone to repeat "Come on" is absurd |
| 14:19-14:21 | "Click YouTube." | "'YouTube' is on the screen 3 times: 1 YouTube, 2 YouTube, 3 (122) YouTube. Say 'click' and a number." | **right**: the best moment of the control layer |
| 14:20 | "One." / "Click, YouTube number one." | "Sorry?" / filler / "Nevermind" | **wrong**: the number alone, said right after the numbered prompt, was not taken |
| 14:22-14:24 | "Click tool." / "Click to..." (= "two") | "I can't see 'tool'" / **"Clicked to."** | **wrong**: the homophone of 2 was clicked as a label called "to" |
| 14:24-14:27 | "That was horrendous, Ash." / "You did not switch to anything I wanted." | "Hmm, let me chew on that." / **"Better anyways. That's all shut, boy even."** | **wrong**: a negative feeling about ASH went to the model, which produced gibberish |
| 14:26 | "How can I teach you by doing?" / "Can I teach you by moving my mouse and you remembering the sequence?" | "Yes. Say 'from Google, learn how to <something>'..." x3 | **wrong**: that is web learning. The feature for learning by doing is "save that as <name>" (tasks.py). "That has nothing to do with what I said." |
| 14:27 | (a question from ASH) "Earlier you said video. I keep getting things about video wrong. In a few words, what is video to you?" | | **wrong**: a definition question about an everyday word |
| 14:27-14:28 | "Search YouTube." / "Search in the screen in front of me YouTube." | "You told me: a YouTube video is..." / "Searching Google for in the screen in front of me YouTube." | **wrong x2**: same junk-lesson door; a literal garbage query |
| 14:29-14:30 | "Click first result." -> "Clicked number 1: YouTube - Google Search." | | **wrong**: it clicked the *tab title*, not the first result; "No, it didn't" / "You clicked the tab name" went to the model (30 s) |
| 14:31 | "How does your web search work?" | "from Google how to chunk tasks to smaller tasks: Search the world's information, including webpages..." | **wrong**: the 28 Nov junk lesson, flagged "don't look like what they say" on 2 Dec and 5 Dec, is still there and was said as the answer |
| 14:34 | "Click on the thing." / "Click on think." | "Okay, I'm listening and keeping quiet. Say 'summarise that'..." x2 | **wrong**: thinking-out-loud mode started by a mishearing of "click on the thing" |
| 14:35-14:36 | "Right arrow three times." / "Click right arrow three times." | "Pressed right." (once) | **wrong**: the count was dropped |
| 14:36 | "Write that Ash should be able to see the HTML and use the HTML for the actual clicking and navigation of web pages." | model: "I don't know." | **wrong**: that is a wish ("Ash should be able to ...") or a note; the wish list (T3) did not take it |
| 14:39-14:44 | "Close Samsung Notes." -> yes | right. "You did not click anything." -> "I clicked with the mouse in Opera at 14:43. Want me to try again?" | **right** (honest account of what it did) |
| 14:40 | "You are frustrating me now, Lloyd Ash." / "What's your emotional telemetry?" | no reply / "A little short-tempered... frustration 10.0, sad 9.3, anxiety 9.3, happ..." | the engine is pegged at 10/10 frustration, 9.3 sad: it never decays |
| 14:41-14:43 | "Make your face." / "Just follow your emotion." | "I'm not sure I heard that right..." / "Sorry?" | wanted: the face follows the mood |
| 14:44 | "Get a five." / "Click F5." | "...unsure" / "Pressed f5, but the screen looks the same, so I can't tell it did anything." | refresh does not visibly change the screen for seconds: the check is wrong for F5 |
| 14:45 | "Click first video." / "Full screen." / "Pause." | clicked, full screen, paused | **right** |
| 14:45-14:46 | "Learn from this video." | "Stopped at stage 1 (read the video): I couldn't read that video (is a video in front, and am I online?)" | the message is misleading: online and a video in front; the cause is no address (extension not connected) and full screen |
| 14:46 | "Learn from this video." (after Escape) | "I learned '(2) Brain's Hidden Learning Limits' from what was on the screen..." | **right** (the ladder works) -- but "(2)" is YouTube's notification count, left in the name |
| 14:47-14:48 | "Drop what you learned." -> "Forgot the lesson..." / "Ash, fully learn from this video." | model: "You've mentioned learning from a video before..." | "fully" breaks the "learn from this video" rule |
| 14:49 | "Open Claude, then switch to Claude, then shut down." | "Opening Claude." / "Claude isn't open. Want me to open it?" / "Shut ASH down completely? Say yes" | **wrong**: step 2 ran before Claude existed, step 3 ran anyway; ASH shut down with Claude still opening |

## 4. What went right from earlier fixes
- **80% by rule** (from 55%): the 6-7 Dec routing work; most one-line questions now cost nothing.
- **Fix 3 (echo guard)** fired once, correctly (14:19:24). **F1**: no emotion sentence from the model all day (the only mood text is the asked-for telemetry).
- **The ladder for learn-from-screen** worked (14:46:51); **"why did you say that"** (14:09:12) gave a true explanation; **teaching "copy is Ctrl plus C"** was kept and used.
- **Confirmations are safe**: "Close Discord?" -> "No." -> left open; "Close this window?" -> yes; shutdown asked first.
- **Honest accounts of actions** ("I clicked with the mouse in Opera at 14:43. Want me to try again?") and the **numbered disambiguation** ("YouTube is on the screen 3 times ... say click and a number") are the best things the control layer does.
- **Memory pressure is announced** ("Memory is at 93%, so I let the language model go"): honest, but see 105 s.

## 5. Root causes (nine, not forty)
1. **Verifying every action costs two OCR passes (12-25 s), and the answer waits for it.** (14 lines) Replies then arrive for earlier lines.
2. **Numbers and targets by voice are brittle**: a bare "one" after the numbered prompt, the homophones "to/too/tool" for 2, a target that is not found (5 tries) with no nearest-label help, "three times" dropped, F5 verified as if it were a click.
3. **Two doors for one line** (the class of bug of the whole week): "look up / search / google X" vs "you told me X"; "how can you open tabs" vs the command; "close the new tab and edge" vs "new tab"; "write that ASH should be able to..." vs the model; "click on think" vs thinking mode; "ask me" vs wishes (fixed 5 Dec). Each costs a wrong action or a model call.
4. **Junk lessons stay** (the YouTube one, "chunk tasks", Wiktionary copy/paste): they are said as answers four times today. The audit exists ("these don't look like what they say"), has been offered three times, never run on its own.
5. **The model under memory pressure**: 105 s cold start, one nonsense answer ("Better anyways. That's all shut, boy even."), one false claim ("I see you've closed some new tabs"). Nothing checks a model answer for sense or for claiming an action.
6. **Feelings about ASH go to the model** ("That was horrendous", "You did not switch to anything I wanted", "No, you don't.").
7. **Plans do not wait**: "open X, then switch to X, then shut down" ran step 2 before X existed and step 3 regardless.
8. **Stable mishearings of the same words recur** ("Right YouTube" = open/write YouTube, "Breath Escape" = press escape, "Get a five" = F5, "clod" = Claude (works), "hot or cooler" = ?): ASH asks to *repeat* instead of offering the nearest command ("Did you mean 'press escape'?").
9. **The tab extension is not connected**: every tab/URL command that needs it fails the same way; no keyboard fallback is offered.

## 6. The fixes, by upside per change (the first nine are about 4.5 hours and cover ~70 of the day's ~110 lines)
| # | Fix | Where | Size | Lines it covers today |
|---|---|---|---|---|
| 1 | **Answer first, verify after**: say "Scrolling down." / "Clicked 1." at once; run the before/after look in the background and speak only when it says "it didn't work"; skip it for F5/refresh and scroll | `actlook`, the control reply path | 40 min | ~14 (all the 12-25 s waits) |
| 2 | **Numbers**: a bare "one"/"2"/"first one" right after a numbered prompt selects it; "to/too/tool/tu" = 2, "for" = 4, "won" = 1 while numbers are on screen; "N times" repeats a key | `control.py` | 45 min | 14:20:05, 14:20:13, 14:22:23, 14:22:43, 14:24:28, 14:35:50, 14:36:04 |
| 3 | **Click target not found**: list the 3 closest labels by sound ("Did you mean Discord / Down / Docs?"), and after the second miss say "say 'number the screen' and click a number" | `control.py` + `phonetic.py` | 40 min | 14:02:41, 14:03:01, 14:05:35, 14:06:05 |
| 4 | **Junk lessons**: reject dictionary / search-engine boilerplate when learning ("Look up X in Wiktionary", "What it is:", "Search the world's information"); run the audit once at start and forget the junk after saying what it dropped; "look up / google / search X" always searches the web, never reads lessons | `learnweb.sound`, start-up step, the lookup door | 40 min | 14:06:58, 14:07:31, 14:13:33, 14:13:44, 14:27:58, 14:31:50 |
| 5 | **Questions are not commands**: a line that starts how/can you/what/why is explained, not run ("How can you open up tabs"); "close X and Y" is two steps; "did you mean" never offers the opposite of the verb | control parse, `ctlhear`, tasks | 30 min | 14:13:57, 14:14:31, 14:14:44, 14:14:52 |
| 6 | **Model safety**: under memory >= 90% say "my model is unloaded; asking it takes about 90 s -- say 'ask it' to wait" instead of a silent 105 s; refuse nonsense (no verb/low overlap with the question) and replies that claim an action ("I see you've closed...") -> "I don't know" | `ambient` model path, `groundcheck` | 60 min | 14:16:44, 14:25:37, 14:14:52 |
| 7 | **Feelings about ASH by rule**: "that was horrendous", "you did not switch to anything I wanted", "no, you don't" -> one line ("What did you want? I'll undo that / try again"), never the model; cap the apology to once per 10 minutes | `front.py`, `repair.py` | 30 min | 14:25:21, 14:25:37, 14:27:36, 14:40:23, 4 apologies |
| 8 | **Plans wait and stop**: after "open X" wait until its window exists (<= 8 s) before "switch to X"; a failed step stops the plan and says which | `ambient._run_steps` | 35 min | 14:49:32 |
| 9 | **Teach by doing and wishes**: "can I teach you by doing / by moving my mouse" -> "Yes: do it, then say 'save that as <name>'"; "write that Ash should be able to ..." is a wish | capability text, `wishes.py` | 25 min | 14:26:03-14:26:44, 14:36:58 |
| 10 | **Thinking mode needs an explicit frame** ("let me think out loud", "I'm going to think"); never a line that starts with click | `thinking.py` | 15 min | 14:34:16, 14:34:37 |
| 11 | **Unsure hearing offers the nearest command**: "Breath Escape" -> "Did you mean 'press escape'?", "Get a five" -> "F5", "Right YouTube" -> "open YouTube"; interjections ("Come on", "Mm", "Ha", "Huh") get no reply | `phonetic` + command grammar | 40 min | 14:19:25, 14:41:43, 14:44:28, 14:46:28, 14:16:26 |
| 12 | **Imperatives with a known site or app are for ASH** when ASH spoke in the last 5 minutes: "Open up YouTube" x3 | `_meant_for_ash` | 20 min | 14:10:03, 14:10:28, 14:11:12 |
| 13 | **"it" = the last thing ASH did** ("Close it" after "New tab" closes the tab); one "last action" object for it/that/again/undo | `ledger` + pronouns | 40 min | 14:14:15 |
| 14 | **Video and tabs without the extension**: say so plainly ("the browser extension isn't connected, so I can't see the address; I can read the screen text"), keyboard fallbacks for tabs (Ctrl+Tab, Ctrl+1..8); strip "(2)" from titles; "fully/properly learn from this video" | `youtube`, `desktop`, `pipeline` | 40 min | 14:23:46, 14:45:38, 14:46:51, 14:48:00 |
| 15 | **"Click first result" ignores the title bar and tab strip** (top of the screen); prefers long text lines in the page body | `control.py` | 25 min | 14:29:17 |
| 16 | **Smaller**: the emotion engine decays (frustration 10 / sad 9.3 at start); the question queue never asks what an everyday word ("video") means; "Make your face" follows the mood; pause repeated twice presses anyway | `feelings`, `wondering`, `media` | 60 min | 14:01:27, 14:27:02, 14:40:44, 14:41:43 |

About 9 hours for all sixteen; fixes 1-9 are 4.5 hours.

## 7. Where to widen what already works (the most upside for the least change)
- **A claims-conflict report over every real line.** This week's bugs are all "two handlers can take this line". `replay_day` / `replay_journal` already replay real lines; add one test that, for every real line in the journals, lists *every* handler that would accept it and fails when more than one does without a stated order. It turns the whole bug class into a failing test, and it is cheap.
- **Number the screen as the universal recovery.** The numbered prompt is the best control feature; make it the answer to *any* failed click (fix 3) and to "which one" for tabs, results, buttons.
- **A shortcut knowledge table** (copy, paste, cut, undo, redo, save, find, select all, refresh, new tab, close tab, switch tab, screenshot, lock, task manager): "how to copy", "learn how to copy and paste" and "teach me shortcuts" answer instantly and offline, and become runnable steps ("do it for me") -- the web learn of 14:06-14:09 becomes unnecessary.
- **The teach-by-doing path** (`tasks.py` "save that as <name>") is built and never advertised: it is exactly what you asked for at 14:26 ("can I teach you by moving my mouse and you remembering the sequence?").
- **One "last action" object** for it / that / again / undo / why: the ledger and `ctl_why` exist; give them a shared referent.
- **Fillers**: 75 of ~100 messages on 5 Dec and again today are "Beep boop, thinking" / "Still working on it". With 80% by rule, drop the filler entirely when the answer is expected in under 3 s, and merge the two cues into one.
- **Consolidate before adding**: +15.6k / -0.6k lines in 200 commits. A week of removal (merge duplicate doors, delete rules the meaning router now covers, split `ambient.py` into the handler groups it already has in `coverage.py`) would remove more wrong answers than a week of new rules.

## 8. My own errors on the record
- Fix 14 (compound plans) and 15 (fillers) of the 5 Dec list were not finished: today's 14:49 failure is the compound-plan case (step order and waiting), and the fillers are still three messages per model line.
- The front correction and "ask other" regressions of 5 Dec are fixed; nothing of mine fired wrongly today, but I have not replayed today's lines through the new fixes.
