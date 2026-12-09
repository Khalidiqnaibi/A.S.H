# 9 Dec 2026 (13:23-14:04 and 16:13-16:48): the sessions dissected

Sources: `state/journal/2026-12-09.jsonl` (116 lines heard), `state/remarks/2026-12-09.jsonl` (139 things ASH said), `logs/ashd.log`, `skills.json`, `state/life/learned.json`, and the 50 commits since `7797e4d`.

## 1. The numbers

| | 8 Dec | 9 Dec |
|---|---|---|
| Lines heard | 163 | 116 |
| Replies by rule (`wonder`, `speech`, `explain`) | 70% | 63% (88 of 139) |
| Replies by the model (`slow`) | 13% | 17% (24) |
| Filler cues before a model reply | 22 | 21 |
| Driving the computer | ~110 lines | ~25 lines |

Today was mostly conversation: self-knowledge, learning, people, wishes. That is where ASH is weakest, so the model share went up.

## 2. The commits since 8 Dec (50, +2,900 lines, `ambient.py` now 14,140 lines)

- **8 Dec 16:32-16:55, 17 commits: the 8 Dec dissection's fixes.** Afif's daughter from the people map, where-engine cleanup (no commands as subjects, prior not saved, log path), the learned list skips junk, ASH's own words not stored as "you told me", numbered lists expire, extension questions by rule, ASH's own echo dropped from click targets and one shared screen read, video lessons named from the title, model claims replaced, terminal and Spotify false advice, commas in clicks, whole transcripts kept as passages, answers from the matching part, lessons as a pipe source, near mishearings of an app offered as "Did you mean".
- **8 Dec evening (19:00-21:33) session and its dissection (`4948afa`),** then fixes: "Linda is my sister" kept and "assistant" offered back as "sister", short yes/no after a question is the user and not an echo.
- **8 Dec 23:02 to 9 Dec 01:16, about 25 commits: "fifty changes to how ASH thinks".** Engagement dial, one more thing after an answer, a bare yes/no answers the newest question, one log line per turn and "which part answered", working memory slots, the encoding gate for unsure relations, the next turn as reward (hold back a handler that went badly twice), episodes and one recall over every store, curiosity and patience, metacognition ("how sure are you?"), state that survives restarts, and a missing-tools offer.
- **Two of those commits restored modules another commit had overwritten** (`situation`, the journal replay tool). The two sessions are still writing over each other.

## 3. What went right (and which earlier fix it was)

| Line | Result | From |
|---|---|---|
| 13:27 "Click how I met your mother" | "Closest: 1 HowIMetYour, 2 met.your", then "Click one" clicked it. "Last Used" likewise | nearest labels, bare numbers |
| 16:20 learn from the video link | Lesson named "The Modular Architecture of Intelligence", not "3.6K" or "(2) ..." | video naming (`a49ae4a`) |
| 16:30-16:33 three wishes | "Noted as request 1/2/3 ... Say 'what have I asked you to add'" | wishes |
| 13:25 "Diagnose my PC" | "Drive C: is 91% full (42 GB free)" | pcdoctor |
| 16:24 "thats cool that you know that much about your code" | "I'm 309 modules, about 94,489 lines. The biggest are ambient..." | self-knowledge |
| 16:28 "what does hippocampus.py do in your code" | The module's own description | codegraph |
| 14:03 "Learn about Turing machines" | Kept the right definition | learnweb |
| 16:43 "whos hadi" after "Hadi is Linda's brother" | "Hadi is Linda's brother." The told relation was kept | relation statements (`0868d3a`) |
| 13:35 a joke, then "That's funny, Ash" | "Ha." | |
| 16:47 "Switch to cloud" / shutdown | "Switching to Claude", and shutdown asked first | aliases, confirmation |

## 4. What is wrong (each with the line that shows it)

### A. "How are you doing?" gets the teach-by-doing advert (my regression)
- 13:24:56 and 13:25:07 "How are you doing, Ash?" -> "say 'watch me', open the programs and pages you use for the job...". I added "doing" to the `watch` capability's head words on 7 Dec (`5b6dbf7`), so any "how ... you doing" is now a capability question. Reproduced: `capabilities.match("How are you doing?")` returns `watch`.
- Right after it, "Sorry -- that's been a mess" fired after only two lines.

### B. Shortcuts and key teaching do not work in real use
- 13:45 "What shortcuts do you know?" -> "You haven't taught me any tasks yet" (the task list, not skills or the shortcut table). "What keyboard shortcuts do you know?" -> model, "I don't have a good answer".
- 13:47 "Open Clipboard" -> model. Win+V is not in the shortcut table.
- Five ways of teaching it failed:
  - "This is how you open your clipboard." -> model: "I see you want to open the clipboard."
  - "Learn this as opening your clipboard. Windows plus V." -> "I couldn't find a thing to learn in that."
  - "How to teach you a key combination" -> the learn-from-Google advert.
  - "remember this is how you open your clipboard: win + v" -> "Noted: is how you open your clipboard: win + v." (a note, with the subject cut off)
  - "remember open clipboard: press win and v" -> a note again.
- Then "Open, clipboard" -> "You told me open clipboard: press win and v (this afternoon)", and "Do it" -> "Go ahead with what?". It quoted the steps back and would not run them.
- My teach rule only takes "X is <chord>", and a note never becomes a skill.

### C. `skills.json` is full of junk, and a skill called "true" was invented
- All 17 skills are web searches made from learned concepts: "3.6K", "youtube.py", "(2) The Modular Architecture of Intelligence", "who is baymax", "from Google how to chunk tasks to smaller tasks", and so on. `learnweb._save` teaches a "search google, click the first result, read the title" skill for every concept that has no steps.
- 16:35 "true" -> "true: search google for 'true', then click the first result, then read the title. Go ahead?". That skill's source is `analogy`: the where-engine's skills-by-analogy made a skill from the word "true".
- None of the shortcut skills from 7 Dec are in the file. They are only made when a shortcut is learned through the web path, which never ran live.

### D. People and family
- 16:39 "whos Linda's family" -> model: "**Linda has a daughter named Sara.**" Invented. ASH knows Linda is your sister, and Afif and Hadi.
- 16:40 "whos Linda's family" again -> "I've come across 'Linda's family' in things like 'who's Linda's family', but nothing more"; "from what you know whos Linda's family" -> "From what you've said before: 'whos Linda's family'". It quotes the question back as knowledge.
- 16:42 "whos my family" -> "I looked in the people I know and there's nothing about 'Linda's'" (a stale subject from working memory).
- 16:43 "whos hadi" -> "Hadi is Linda's brother", but not "your brother", which it also knows.
- 16:44 "does he have any other known relatives?" -> a web lookup of "any other known relatives".

### E. "Why did you say that" loops
- 16:39-16:41 "why did u say that" -> "Did you mean 'why did you say that'?"; "yes" -> an explanation of the wrong line. "why did you say that" typed exactly -> "**Did you mean 'why did you say that'?**" three times. The did-you-mean offers the same sentence that was said.
- The person ended with "I'm gonna kill you, Ash."

### F. Self-knowledge answers the wrong question
- 16:23 "what can you do that i never used" / "what features you have i never used" -> "2 of my 309 modules are imported by no other module". Unused features are in the turn log and capabilities, not the import graph.
- 16:25 "what do you recommend i add / fix to your code" -> "My last status note (2026-12-06) lists as not built: ...". A three-day-old note, while three dissections since list the real gaps.
- 16:27 "what does your hippocampus do" -> model: "Your hippocampus helps with memory" (the human one). "hippocampus.py" worked.
- 16:29 "what are the stuff i dont have downloaded here that you need" -> "I don't know." The missing-tools offer (`1adf144`) knows exactly this.
- 13:30 the free-moment question "what is scroll to you?" -> "It's an navigation command" went to the code index ("commands (src/daemon/commands.py...)"), and the second answer was kept as "scroll is Scroll is a command for navigation".

### G. It crashed and cannot say so
- The log stops at 14:04:30 mid-transcription, with no error and no shutdown line, and ASH came back at 16:12. `state/crashes.json` has no record of it.
- 16:18 "Why did the VC crash?" -> web lookup "VC crash". "What's the crash report?" -> a Wikipedia definition of crash reporters. "when did you crash last and why?" -> "I don't know."

### H. Pipes and comparison are never used
- 16:33 "what are the similarities between you and baymax" -> model: the media-control capability text ("Yes -- play, pause, next song...").
- 16:34 and 16:35 "get me who you are from your documentation and then compare that to baymax" -> model, twice. It is a pipe in plain words (self-description, then compare) and nothing recognised it.
- 16:35 "learn who is baymax" -> kept "who is baymax": the Baymax TV miniseries, not the character. The lesson is named after the question.
- 16:45 "and why didnt you use it today" -> "I looked in the people I know and there's nothing about 'Linda's'" (stale subject again).

### I. The new engagement features misfire
- 16:38 "when i tell you dumbass im rarely meaning it in an aggressive way .. i just like to use it as an endearing playful comment" -> "**Want me to look into playful comment more and tell you what I find?**" A statement about how you talk was taken as a subject to research. It should be kept as a preference.
- 16:36 "dumbass im asking you" -> model: "You seem frustrated, let's check your last interactions with Khalid."
- 16:31 a wish -> model: "You asked about Khalid, what would you like to know about him?" (the same wish was noted when said again).
- "Sorry -- that's been a mess" three times (13:25 after two lines, 13:50, 16:19).

### J. The model still claims and invents
- 16:46 "switch to claude write: ..." -> "You have requested I switch to Claude for this task. **I'll proceed as you instructed.** First, let's dissect..." The claim filter (`5cf594f`) misses "I'll proceed". The compound "switch to X, write Y" was not split.
- 16:39 "Linda has a daughter named Sara" (D).
- 14:04 "Yellow" -> "Yellow. It seems like you're looking for information on something related to yellow."
- 13:24 "Okay, never mind" -> "Sure thing, if you're just wrapping things up, I'm right here when you're ready to continue. How about we touch base aga..."

### K. Control
- Clicks still take 12-17 s (13:27:32 -> 13:27:49; 13:28:07 -> 13:28:19), even with the shared screen read.
- 13:52 "Play." with Stremio in front -> "Playing The Modular Architecture of Intelligence." The media key went to the paused YouTube video, not the show in front.
- 13:26 "Urban Streamio" (Open Stremio) -> "I don't know"; the app did-you-mean did not catch it.
- 13:26 "What's your recommendation?" (after the PC diagnosis) -> an explanation of how the line was read, twice. A follow-up to the diagnosis should give the fixes.
- 13:23 "What's up, Ash?" twice -> no reply for 30 s.
- 13:50 "Click..." -> "Click, but the screen looks the same" (a bare click with no target).

### L. Learning
- Kept today: Turing machines (good), "The Modular Architecture of Intelligence" (good name, transcript kept), "who is baymax" (wrong Baymax, bad name).
- The four bad lessons from 8 Dec are still in `learned.json` ("3.6K", "youtube.py", "(2) ...", the Google blurb). The list now hides them; they were never deleted.
- 16:35 "true" after a lesson ran the invented "true" skill instead of confirming the lesson.

## 5. Fixes, ranked by upside per change

| # | Fix | Size | Removes |
|---|---|---|---|
| 1 | **Take "doing" out of the `watch` capability heads;** match teach-by-doing only on "teach you by doing / by showing / watch me". | tiny | A (my regression) |
| 2 | **Stop making web-search skills for learned concepts,** delete the 17 junk skills, and only let analogy make a skill from a skill that has run successfully. | small | C, the "true" skill |
| 3 | **Seed the shortcut table as real skills at start** (copy, paste, clipboard = Win+V, screenshot, new folder...), and answer "what shortcuts do you know" from them. | small | B |
| 4 | **Teach a key combination in any wording:** "X: win + v", "this is how you X: press win and v", "learn this as X. Windows plus V", "remember X is ...". All become a skill, read back once, and "do it" right after runs it. | small | B |
| 5 | **Family by rule:** "who is X's family", "who is my family", "does he have other relatives" answered from the people map and the where-engine (Linda: your sister; Afif's daughter; Hadi's sister). The model never answers a people question. Say "Hadi is your brother and Linda's brother". | small | D |
| 6 | **Never offer "did you mean" for the line itself;** an explanation request with a stale subject explains the last answer. | tiny | E |
| 7 | **Crash record:** write a "running" marker at start and a "clean stop" at shutdown; on start, an unclean end is kept with the last log lines and the memory use. "When did you crash last and why" answers from it. | small | G |
| 8 | **Self-knowledge routing:** "features I never used" from capabilities minus the turn log; "what should I fix in your code" from the newest dissection's open fixes; "your hippocampus" means `hippocampus.py`; "what do I need to download" from the missing-tools list. | small | F |
| 9 | **Plain-words pipes:** "get X from Y and then compare that to Z" and "similarities between you and X" become a pipe (self-description, lesson, compare). | medium | H |
| 10 | **A statement about how the person talks is a preference** ("when I say dumbass I mean it playfully"): keep it, never research it. Do not offer "look into X more" for a statement. | small | I |
| 11 | **Widen the claim filter** ("I'll proceed", "as you instructed", "let's dissect") and split "switch to X write Y" into two steps. | tiny | J |
| 12 | **Media keys go to the app in front:** a player in front (Stremio, VLC) gets the key itself (space), not the system media session. | small | K play |
| 13 | **Run the lesson audit and delete what fails,** and name a "learn who is X" lesson after X. | small | L |
| 14 | **The apology at most once per 30 minutes,** and never before the tenth line. | tiny | A, I |

Fixes 1, 2, 3, 4, 6 and 14 are about an hour and a half together. They remove the regression and make shortcuts and key teaching work the way you tried today.

## 6. Where to widen what already works

- **The self-knowledge index is impressive and underused.** "309 modules, 94,489 lines" and module descriptions work. Route every "your X" (hippocampus, pipes, memory) to it before the model, and let it read the dissection documents so "what should we fix" has a real answer.
- **Wishes work.** Feed them into the code recommendations: "what do you recommend I add" should list your own wishes first.
- **The people map is right and half-used.** Everything about family should come from it, with the where-engine filling in relations never said.
- **Teaching should be one door.** Notes, tasks, skills, shortcuts and lessons are five places. "Remember", "learn this", "this is how you" and "when I say" should all ask "is this something to do or something to know?" and keep it in the right one.
- **Consolidate the two sessions' work.** Today two commits restored modules another commit had overwritten. Before adding, run the suite and the replay of the last three days on every commit.

## 7. What I will not claim

- I reproduced A (the `watch` capability match) and C (`skills.json` contents) directly. The rest is read from the journal, the remarks, the log and the source.
- I don't know why ASH stopped at 14:04. The log just ends, which looks like the process was killed or crashed natively, not a Python error.
