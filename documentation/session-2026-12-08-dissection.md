# 8 Dec 2026, 14:30-15:31: the session dissected

Source: `state/journal/2026-12-08.jsonl` (163 microphone lines), `state/remarks/2026-12-08.jsonl` (176 things ASH said), and the 55 commits since `72fd69a`.

## 1. The numbers

| | 7 Dec | 8 Dec |
|---|---|---|
| Real lines | 113 | 163 |
| Answered by a rule (`wonder`, `speech`, `explain`) | 80% | 70% (130 of 176 replies) |
| Answered by the model (`slow`) | 20% | 13% (23) |
| Filler cues in front of a model answer ("Beep boop, thinking", "Ooh. Okay, hold on") | -- | 22 |
| Lines that were driving the computer | ~85 | ~110 |

The session was a test of the 7 Dec fixes plus the new learn-from-video and teach-by-doing features. About two thirds of it was voice control again.

## 2. The commits since 7 Dec (55)

- **~20 commits, 11:36-12:12: the "where-engine"** (a Tolman-Eichenbaum hippocampus: apps in order, kinship, places, 'what comes after'). +3,866 lines in 54 files.
- **~16 commits, 03:54-06:06: learning.** wikiHow how-tos as numbered steps, shortcuts learned by the words asked ("make a new folder" is Ctrl+Shift+N), 'study X' / 'read up on X', Spanish phrasebook fixes, transcripts from the original audio track.
- **My 11 commits (7-8 Dec):** junk lessons, shortcuts as skills, combined skills, bare numbers, typing and scrolling by label, answer-first scrolls, plans that stop, teach-by-doing labels, the page-structure extension.
- `ambient.py` is 13,467 lines (+367 since 7 Dec), over 227 modules.

## 3. What went right (and which earlier fix it was)

| Line | Result | From |
|---|---|---|
| 14:44 "Switch to Obra, then click the Modular Architecture" | Said it couldn't see it, offered "Closest: 1 (2) The Modular Architect", and "Click one" then clicked it | nearest labels, bare number |
| 14:53 "Click intern's chat" | Closest: 1 interns-chat, 2 ..., then "Click 1" worked | same |
| 15:04 "Scrolling down" x4, "Refreshing" | Answered at once, no 12-25 s wait | answer first |
| 14:32 "Switch to Oprah" | "Switching to Opera." | learned alias |
| 14:38 "Restart yourself" / 15:31 shutdown | Both asked first and only then acted | confirmation |
| 15:28 "Open Claude, switch to Claude, then shut down" | "Claude isn't open", then "Here's the plan: 1) Open Claude, 2) switch to Claude. Go ahead?" and shutdown held back until answered. Yesterday it shut down anyway | plans stop/wait |
| 14:36:51 "Nope" / 14:48 "That's correct" | "Forgot 1 of them. Tell me what's wrong" / "Good, I'll keep them" | feedback on lessons |
| 14:47 learn from the link, whole video | Transcribed 2 minutes of audio into a lesson | video pipe |
| 15:09 "Searching Google for keyboard shortcuts" | Searched | |

## 4. What is wrong (each with the line that shows it)

### A. ASH clicks its own transcript (the biggest new bug)
ASH's console window shows what it heard, and the screen reader reads that. So the target list includes ASH's own text:

- 14:56 "'YouTube' is on the screen 4 times: 1 YouTube, **2 $ Ash?click, youtube., 4 Click YouTube.**"
- 15:11 "'keyboard shortcuts' is on the screen 2 times: **1 Click keyboard shortcuts.**, 2 G keyboard shortcuts - Goog", then "**Clicked Click keyboard shortcuts.**"
- 15:14 "fandom is on the screen 2 times: **1 $ click fandom.**", 15:17 "ultimate ... **1 $ click ultimate.**", 15:22 "Gemini ... **1 $ Click Gemini., 2 >Understood.I'llswitchto Gemini**", 15:29 "chatbot ... **1 chatbot.**"

Nearly every "N times" question today was caused by this, so ASH asked for a choice it should never have needed, and sometimes clicked its own echo.

### B. Each click still waits for three OCR passes
`find_click` runs `find_all`, then `find_text`, then `nearest_labels` (`screen_items`). Nothing caches the screen read, so 'Click intern chance' took 26 s (14:51:18 to 14:51:44), 'Click intern's chat' 22 s, and the compound switch-then-click 21 s.

### C. Learn from a video does not know which video
- 14:32, 14:34, 14:45: "Stopped at stage 1: I couldn't read that video (is a video in front, and am I online?)". It was online and the video was in front. The extension is not connected, so ASH has no address.
- When it did take the screen text (14:45) the lesson was named after the tab with its notification count, "(2) The Modular Architecture of Intelligence", and the user said "Nope".
- With the link (14:36) it kept only the description, which was the title repeated ("From the video's description I kept 'The Modular Architecture of Intelligence': The Modular Architecture of Intelligence").
- The transcript lesson (14:47) is named "**3.6K**", picked from some number on screen. Its content was fine.
- `control.address_bar()` already copies the address with Ctrl+L and Ctrl+C. Nothing uses it here.

### D. Junk still reaches the user
- 14:32 "What did you learn?" -> "**I've learned youtube.py** (your own history): a YouTube video is a type of video that is on YouTube that can teach you a lot of things". `learnweb.py` line 419 lists `store.items` without the `sound()` check, so my junk filter never applies to the list.
- 15:00-15:02 "About my conspiracy theory", "I said: About my conspiracy theory I told you about: what you told me -- You told me: 'Recommend me videos about my conspiracy t...'". ASH's own replies and the user's questions were stored as things the user told it, and are quoted back and nested.

### E. The extension is not connected, and nothing helps
- 14:39 "I can't see your browser's tabs -- the ASH tabs extension isn't connected." 14:40 "How can I connect the extension?" -> filler, then a generic model answer ("If you've installed the extension..."). 14:40 "What extension?" -> "You mentioned an extension."
- Without it, the new page-structure feature (HTML navigation) never switches on. ASH has the exact steps in `extension/ash-tabs` but cannot say them.

### F. Family questions
- 14:42 "whos afif's daughter" -> model: "I don't have information about that specific person."
- 14:42 "Who is Afif's daughter?" -> "I couldn't find a Wikipedia page for 'Afif's daughter'."
- 14:43 "Afif's daughter is Linda." -> "Linda Iqnaibi is your sister." (a statement was answered as a question, and not kept). "Yes, that's right" -> model: "You have the right of it."
- ASH already knows Afif is your father and Linda your sister. The where-engine's kinship rules were built exactly for this.

### G. Stale numbers
- 15:10:16 and 15:20:44: "**Clicked number 1: (2) The Modular Architect**". A bare "one" (or "first result", misheard) was taken as a pick from a list that was minutes old and about another page. My bare-number fix made this possible: the list lives 180 s and survives window switches and other clicks.

### H. Plain mishearings are not offered
- "Switch to this card" / "this chord" / "this card and make it full screen" (x4, 14:50-14:52) for "Discord": model cues ("Hmm, let me chew on that", "Working on it") and "Stopped at stage 1: nothing answered it". Window names it knows were available.
- "Breath Escape" -> "Can you say it again?" (right; "Press Escape" came next). "Deep-learn it" likewise. "Click intern chance" clicked something called "intern chance".
- "Ash, click, youtube." -> **"I don't know."** (14:55:50). Commas split an addressed control command.

### I. The model invents or claims
- 15:05 "You're building something fun, huh? I see you've been clicking around."
- 15:21 "Understood. I'll switch to Gemini now." (no switch; the user said "Gemini" as a click target)
- 15:28 "You have a plan already?" and "I don't know." three times (14:55, 14:59, 15:14), "You might be able to click that, but I'm not sure how."
- 15:26 the pasted feature list ("Make ash learn each task alone...") was answered with an HTML lecture. A statement of wishes was treated as a question.

### J. False doubts and wrong advice
- 14:37 and 14:38 "Close this tab / this terminal tab" -> "Tab closed, but the window title did not change, so I can't tell it worked." (the title check cannot work in a terminal).
- 14:44 "Play the video" -> "I pressed play, but nothing seems to be playing -- is a music app open? Say 'open Spotify'" while YouTube was in front.
- 14:57 / 15:03 "Clicked YouTube, but the screen looks the same" and 15:15 "Click, but the screen looks the same".

### K. Fillers and noise
22 filler cues in an hour, e.g. 14:33:14 "Working on it." followed 15 s later by "I dropped what I learned. What did you learn?" (a model reply to "Yes" after "Drop what you learned"). "Sorry -- that's been a mess" was said twice (14:52, 15:10), triggered by "Never mind" bursts.

## 5. Fixes, ranked by upside per change

| # | Fix | Size | Removes |
|---|---|---|---|
| 1 | **Drop ASH's own text from the click targets.** Ignore OCR lines that match the last ~20 things heard or said (normalised, ignoring a leading "Click", "$", ">", "Ash"), and any line inside ASH's own window rectangle. | small | A entirely: ~12 of today's "N times" prompts, and clicks on its own echo |
| 2 | **Read the screen once per action.** One OCR pass cached for ~2 s, shared by `find_all`, `find_text`, `nearest_labels`, `screen_items` and the verify step. | small | B: 20-26 s clicks become ~5-8 s |
| 3 | **Learn from the video in front: get the address from the address bar** (`address_bar()`), then run the link path. Name the lesson from the page title with "(2)" prefixes and "- YouTube" stripped, never a number like "3.6K". If the description equals the title, say "no description" and go on to transcribe or read captions. | small | C |
| 4 | **Apply `sound()` to the "what did you learn" list**, and never store ASH's own replies or the user's questions as "things you told me" (skip a told-fact whose text starts with "About my..."/"You told me"/"I said"). Run the lesson audit at start. | small | D (and the nested "I said: About my...") |
| 5 | **Answer "how do I connect the extension" by rule:** load `extension/ash-tabs` unpacked in the browser's extensions page (developer mode), reload ASH, and the config is written for you. Offer it once when a tab request fails. Add "what extension" and "is the extension connected" to self-knowledge. | small | E (and turns on the page-structure feature) |
| 6 | **Kinship questions by rule:** "who is X's daughter/son/brother..." and "X's daughter is Y" go to the people graph and the where-engine's kinship rules, with Wikipedia only for unknown names. Say "X's daughter is Linda, your sister" and keep a told relation. | medium | F |
| 7 | **Numbers expire properly:** clear the numbered list when the window changes, after any click, and after 60 s; a bare "one" with no fresh list is just "one". | tiny | G |
| 8 | **Offer the nearest window or app for a mishearing:** "Switch to this card/chord/card" -> "Did you mean Discord?" using the open windows list; "Ash, click, youtube" strips commas before parsing. | small | H |
| 9 | **Never let the model claim an action or describe the user's behaviour** ("I'll switch...", "I see you've been clicking"). Refuse a model reply that starts with "Understood. I'll" or "I see you". Statements of wishes ("Make ash learn...", "ASH should be able to...") are saved as wishes, not answered. | small | I |
| 10 | **Drop doubtful title checks for terminal and tab-close keys,** and never suggest Spotify when a video site is in front. | tiny | J |
| 11 | **One filler per answer, and none under ~1.5 s expected.** Cache a plain "Working on it" so it is not said before every model call. | tiny | K |

Fixes 1, 2, 3, 4 and 7 are about two hours together and remove most of today's wrong and slow moments.

## 6. Where to widen what already works

- **Number-the-screen is the best thing in the control layer, and it was undermined by its own echo (A).** Once the echo is gone, "N times" prompts become rare and meaningful.
- **Shortcuts as skills:** teach the table to "how do I..." lines ("how do I select all", "what is the shortcut to rename") and have the learn-from-Google path look in it first, before the web.
- **Teach by doing is built but invisible.** ASH should offer "want me to watch you do it?" after any failed "I don't know how to X", and say "say 'watch me'" when asked "can I teach you by doing".
- **Wishes list:** one place where "write that ASH should be able to..." lands, readable with "what do you want to be able to do?". It is a way to collect the pasted requirements without lecturing.
- **Consolidate before adding.** Both sessions added shortcut, how-to and learning code in the same hours (wikiHow how-tos, shortcuts by words asked, my atomic shortcuts). A claims test over every real line from the last three journals would show where two handlers still compete.
- **Use the where-engine for the user's own questions.** It built kinship, "what comes after" and app sequences, but today's family questions did not reach it.

## 7. What I will not claim

- I did not replay today's lines against the new code. The nearest-label, bare-number, scroll and plan-stop fixes show in the journal as working; the rest of section 4 is read from the journal and the source, not reproduced.
- The page-structure extension (HTML navigation) could not have run today: the extension was not connected (section 4E).

---

# Addendum 1: everything wrong with learning (from the stored lessons and today's replies)

Source: `state/life/learned.json` (14 lessons), `state/life/passages.db`, today's remarks, the code.

## L-A. What it stores (the garbage)

| Lesson | Problem |
|---|---|
| `(2) The Modular Architecture of Intelligence` | The body is text from a different window ("Makemea sleeproutinebased on all the expert advice frommatthewwalker..."): the screen reader read a chat window, not the video, with words glued together. |
| `3.6K` | Named after a number on the screen. The text is a real transcript piece but cut to about 300 characters. |
| `from Google how to chunk tasks to smaller tasks` | Named after the whole spoken request. The body is Google's own blurb ("Search the world's information, including webpages, images, videos and more"), which the junk filter missed. |
| `youtube.py` | A file name. The body ("a YouTube video is a type of video that is on YouTube that can teach you a lot of things") is something said in chat, not knowledge. |
| `make matrix multiplication faster`, `use fpga's`, `use Linux pipes` | Names keep the verb of the request. Bodies are encyclopedia intros that do not answer "how". `use Linux pipes` has no steps. |
| `what an ARM chip is` and `ARM chip` | Two lessons for one subject. |
| All | One blob of about 300 characters: no steps, no sections, no page or time, no link to the source. |

## L-B. What it says back

1. "What did you learn?" lists the newest lessons cut mid-sentence. `learnweb.py` line 419 lists `store.items` with no `sound()` check, so `youtube.py` leads the answer and the junk filter never applies to the listing.
2. Asking about one thing returns the whole lesson, or the model's paraphrase. "What did you learn from the last video?" gave the first 300 characters of the transcript; "what can we take?" was a model guess ("some logical reasoning and perhaps some machine learning concepts"). Nothing finds the one relevant sentence, although the passage store does that for folders.
3. Remarks are truncated at about 120 characters when stored, so journals show cut-off sentences.
4. ASH's own replies are stored as things you told it ("About my conspiracy theory I told you about: what you told me -- You told me: ...") and then quoted back nested ("I said: ...").
5. "Yes" after "Drop what you learned" went to the model, which said "I dropped what I learned. What did you learn?".

## L-C. How it learns

6. "Learn from this video" cannot find the video: "I couldn't read that video" three times, because the tab extension is not connected and nothing reads the address bar (`control.address_bar()` exists).
7. The screen-text fallback reads whatever window is in front (a sleep-routine chat was learned as the video).
8. Description-only learning keeps the title repeated ("I kept 'The Modular Architecture of Intelligence': The Modular Architecture of Intelligence").
9. Names come from the tab title with "(2)" notification counts, or from a number on screen ("3.6K").
10. The whole transcript is not kept: `passages.db` has no documents, so only about 300 characters of two minutes can be searched. One lesson per section did not happen.
11. Learning is one search result of about 300 characters, not understanding.
12. A request is learned by its wording ("use X", "make X faster"), giving a definition where a method was wanted.
13. "Nope" forgets everything from the last learning ("forgot 1 of them"), not the one thing that was wrong.
14. Telling it a fact ("Afif's daughter is Linda") is answered, not learned; "Yes, that's right" with nothing attached went to the model.

## L-D. What it does with what it learned (the new requirements)

15. Lessons are not used for anything:
    - **Pipes** (`pipeline.py`) cannot take a lesson as input, so "take what you learned from the video, compare it with your code, list what to add or remove" cannot run.
    - **Self-knowledge and the code graph** (`codegraph.py`) cannot be combined with a lesson. "From the video you transcribed, what can we take and add to your code" went to the model with 300 characters and no code.
    - **Conversation** does not use lessons unless asked for by name; a related question does not retrieve one.
    - **Skills** are only made from how-to text, so knowledge from a video never becomes something it can do.
16. Knowledge is spread over `learned.json`, concepts, claims, passages, the graph, notes and the corpus; a lesson reaches them only sometimes.
17. No trust or freshness: a Wikipedia intro, a chat window's text and your own chat history have the same weight. Only "Nope" corrects.

## L-E. Fixes, most upside first (not started)

1. **Pipe-ready lessons.** Keep a lesson as sections with a source (video, time, page), stored as searchable passages. Add pipe verbs `learned(X)` and `recommend(code, lesson)` so "from the video, what should I add to your code" runs: retrieve the relevant passages, find the matching modules in the code graph, list add / change / remove with the reason.
2. **Answer from the relevant part.** For "what did you learn about X" and any related question, search the passages and reply with the one or two best sentences and their section or time; list only titles for "what did you learn". Weave a matching lesson into ordinary conversation.
3. **Clean what is stored.** One audit at start with rules: a name never comes from a number, a file name or the request wording; a search-engine blurb, a chat message or ASH's own reply is rejected; a body with no spaces between words is rejected; one subject with two names is merged. Fixes the four bad lessons.
4. **Video source of truth.** Get the address from the address bar; make sure the window in front is the video before reading the screen and refuse screen text whose title does not match; name the lesson from the video title.
5. **Store the whole transcript as passages** and write one lesson per section, each with its source and time.
6. **Fix the listing:** apply `sound()`, show names with a short gist, never cut mid-sentence.
7. **Never store ASH's own replies or your questions as things you told it.**
8. **Make "Nope" precise:** "Nope, the second one" or "the screen one"; by default forget only the newest lesson and ask which.
9. **Learn a statement as a fact:** "Afif's daughter is Linda" goes to the people graph and is said back.

Order: 3, 6, 7 (cleanup, about an hour), then 4 and 5, then 1 and 2 (the real features).

---

# Addendum 2: the where-engine, what worked and what did not

Source: `state/brain/tem.json`, `state/tem_shadow.jsonl`, `documentation/review-2026-12-08-tem.md`, `temlink.py`, the `_tem_request` handler, and a direct run of the engine on today's family facts. The engine had almost no effect on today's session: none of the 176 replies came from it, and it was never wrong out loud, because it mostly stayed silent.

## W-A. What worked

- **The engine on the video's own tests (`tst_tem.py`):** on an unseen grid it predicted links it had never crossed 64 of 68 times; with under half the links seen, 43 of 45; from "John's sister is Mary; Mary's daughter is Kate" it worked out Kate's uncle is John; it found every uncle and aunt in a new family tree; 0.05 ms per event.
- **Silence when unsure:** next-app accuracy on real logs was 47% (71 of 151), under its 80% bar, so the app map said nothing. From two stated relatives it made no guess.
- **Shadow log:** `tem_shadow.jsonl` recorded today's guesses without speaking them, so nothing wrong reached you.
- **People map from today's facts:** told Afif is your father and Linda your sister, it predicts Afif's daughter is Linda (confidence 1.0), checked by running it directly.
- **Persistence and refusals:** the map and the asked/rejected lists are saved; a refused guess stays refused across restarts.

## W-B. What did not work

1. **Today's family questions never reached it.** "Who is Afif's daughter?" got "I couldn't find a Wikipedia page" and "whos afif's daughter" went to the model. The handler only answers "who is [NAME]" for someone never described to you, and the shortest chain between two people. Nothing handles "who is [PERSON]'s [relation]", where the engine already has the answer. "Afif's daughter is Linda" was answered as a question, so no link was learned.
2. **The conversation map is fed junk.** The shadow log shows 4 wrong guesses of 4 for the next subject ("click", "breath escape", "keyboard shortcuts"); its score today is 2 hits in 11. One environment has 48 nodes after an hour, made of control commands and mishearings ("click", "click youtube", "build fun shit"), so "where were we?" would say "We were on click".
3. **The app map is thin and fragmented.** Five of 8 environments have 0-1 nodes ("youtube", "bindersoft", "a.s.h", "google search", "tuesday"); `pc` is 5 of 11.
4. **The day map has no data;** it speaks only after being right 20 times at 80% or better.
5. **`tem.json` is 1.3 MB for 98 events,** almost all of it the saved kinship prior (made-up families), rewritten every 25 events.
6. **Two items the review itself lists as not done:** "it"/"that" resolved by the engine (step 20) is not wired; rooms and devices are not fed into the place map.
7. **Order from videos and documents** only exists for things learned after the change; today's video lesson has no order, so "what comes after the part about X" has nothing to read.
8. **Skills by analogy** only swap the one differing word, only where steps use it.
9. **The log is in the wrong place:** the review says `logs/tem_shadow.jsonl` but the file is `state/tem_shadow.jsonl`, because the folder comes from the repair path.
10. **Nothing used it for what was asked today;** the free-moment question and the "I think X is your sister, is that right?" guess never fired.

## W-C. Fixes, most upside first (not started)

1. Answer "who is [PERSON]'s [relation]" and "[PERSON]'s [relation] is [NAME]" from the engine: say "Afif's daughter is Linda, your sister" and keep a told relation as a new link. (small, biggest visible win)
2. Feed the conversation map real subjects only: skip control commands, mishearings and filler. (small; 48 nodes become about 5)
3. Drop the empty per-project maps or merge them into the one computer map. (tiny)
4. Build the kinship prior on start and do not save it. (small; 1.3 MB becomes a few KB)
5. Put the shadow log in `logs/` so the review's own command finds it. (tiny)
6. Store video and document order when reading, and rebuild it for existing lessons. (medium)
7. Hour-conditioned app map, the review's own idea: "after Edge" has three equally likely answers and the hour of day splits them.

Do 1 to 5 now; the review plans a second look around 22 Dec.

---

# Addendum 3: what was done about it (8 Dec, evening)

Each item is its own commit on master, with its own test, all fake hands.

| Dissection item | Done |
|---|---|
| W-C 1, F: "who is Afif's daughter", "Afif's son is Hadi" | `Link.relative_of` and `told_relative`; answered from the people map with the path when worked out; a stated relative is kept as a link |
| W-C 2: junk conversation nodes | commands and 3-letter mishearings are not subjects; the reading act "command" is not pushed |
| W-C 3: thin project maps | a project gets its own map after 20 switches; sleep drops any under 3 places |
| W-C 4: the 1.3 MB `tem.json` | evidence from the made-up families is not saved (about 230 KB); it is learned again the first time people are needed |
| W-C 5: shadow log place | goes to `logs/` when that folder exists |
| D, L-E 6-7: junk in the list, ASH's words as things you told me | the list skips junk, number or file names and chat-made lessons; gists end at a sentence; `is_telling` keeps requests and quoted replies out of "what did I tell you" |
| G: stale numbers | a list lasts 60 s, is spent by one pick, and is dropped on a window change |
| E: the extension | "how do I connect the extension" / "what extension" answered by rule, with the steps |
| A: ASH clicks its own transcript | `EchoGuard`: marked lines (a `$`, `>`, "Click", "Ash") that match what was just heard, and long lines matching what ASH just said, are dropped from what is read |
| B: three OCR passes per click | one read of the screen is shared for 2 s, cleared on any key, click, type or scroll |
| C: video named "3.6K" or "(2) ..." | `clean_title`; a description equal to the title is not kept |
| I: the model claims | "Understood. I'll switch..." and "I see you've been clicking" are replaced by what is true |
| J: false doubts | a terminal's title is not doubted; play with a video site in front does not suggest Spotify |
| H: commas | "Ash, click, youtube." is parsed |
| L-E 5, 2: transcript and answering | the whole transcript is kept as passages by the minute; a lesson is answered from the sentence that answers, with its minute or page |
| L-E 1: pipes | `take what you learned about X, then ...` is a pipe source |
| Backspace characters | two older patterns held a backspace instead of a word boundary (README files read as algorithms; "what I told you" notes never matched) |

Not done: the number-the-screen window rectangle check (A's second half), the near-window offer for mishearings like "this card" (H), the one-filler rule (K), wishes list, "Nope" naming which lesson (L-C 13), and `recommend(code, lesson)`. Order for videos learned before this change is not rebuilt (W-C 6 second half).
