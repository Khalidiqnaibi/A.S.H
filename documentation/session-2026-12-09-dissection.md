# 9 Dec 2026: every turn of both sessions dissected

Sessions: **13:23-14:04** (ended by a crash) and **16:13-16:48** (ended by "Shut down").

Sources:
- `state/journal/2026-12-09.jsonl`: 116 lines heard.
- `state/remarks/2026-12-09.jsonl`: 139 things ASH said.
- `logs/ashd.log`: the full replies, and the new one-line-per-turn log ("Turn: '<line>' -> <handler> (act=..., focus=...)") that names which part of ASH took each line. It also has the working-memory rewrites ("Resolved 'X' -> 'Y'").
- `skills.json`, `state/life/learned.json`, `state/crashes.json`.
- The 50 commits since `7797e4d`.

Verdicts: ✅ right, ⚠️ half right, ❌ wrong, 🔇 nothing said.

---

## Part 1. Every turn

### Session 1, 13:23 start-up

| Time | You said | ASH (handler) | Verdict | What went wrong / why | Fix |
|---|---|---|---|---|---|
| 13:23:06 | (start) | "I'm up. I'm watching the window you're in, what's playing, whether you're at the computer, the machine's load and the screen." | ✅ | | |
| 13:23:39 | "What's up, Ash?" | nothing | 🔇 | Heard with address 1.0, but no Turn line: dropped before any handler. It arrived 2 s before the model finished preloading (43.5 s). | A greeting needs no model: answer it by rule ("Hey. All quiet here." plus one live fact) at any time, preload or not. |
| 13:24:07 | "What's up, Ash?" | nothing | 🔇 | Dropped again, with the model loaded. Nothing in the chain takes "what's up". | Same. Also log every addressed line that no handler took. |
| 13:24:16 | "Okay, never mind." | model (22.8 s): "Sure thing, if you're just wrapping things up, I'm right here when you're ready to continue. How about we touch base again later for more?" | ❌ | Read as a statement about "mind". 22.8 s of model, 49 words, for "never mind". `_courtesy` takes "Nevermind." but not "Okay, never mind." | Strip "okay/ok/alright" before courtesy matching; "never mind" alone is always "Okay." |
| 13:24:56 | "How are you doing, Ash?" | `_capability`: "say 'watch me', open the programs and pages you use for the job..." | ❌ | **My 7 Dec regression.** I added "doing" to the `watch` capability's head words; `capabilities.match("How are you doing?")` returns `watch`. | Remove "doing"; take teach-by-doing only from "teach you by doing / by showing / can you watch me". A "how are you" goes to the ritual (mood, load, a real thing it noticed). |
| 13:25:07 | "How are you doing?" | "Sorry -- that's been a mess. I'll keep it short..." then the same advert | ❌ | The apology fired after two lines, because both previous replies counted as failures. | The apology at most once per 30 min and not in the first 10 lines. |
| 13:25:23 | "That gonna last my BC." | model, nothing said | ⚠️ | A mishearing (probably "that's gonna lag my PC"); the model stayed silent. Fine to say nothing, but it cost a model call. | A line under 0.5 recogniser confidence with no handler: say "Sorry?" by rule, no model. |
| 13:25:28 | "Nevermind." | "Okay." | ✅ | | |

### PC diagnosis

| Time | You said | ASH (handler) | Verdict | Why | Fix |
|---|---|---|---|---|---|
| 13:25:35 | "Diagnose my PC." | `_pcdoctor`: "It's slow mainly because drive C: is 91% full (42.1 GB free of 477.9 GB); Windows slows down when a drive is above about 90% full." | ✅ | Fast and true. | Add the top two folders using the space and one action ("say 'clean temp files'"). |
| 13:26:06 | "What's your recommendation?" | `_explain`: "You asked me to: 'Diagnose my PC.'. I understood it as: statement; about pc ... 'PC.' is yer." | ❌ | "What's your recommendation" was read as "why did you say that". The explanation itself is gibberish ("'PC.' is yer"). | A follow-up asking for a recommendation after a diagnosis gives the fixes the diagnosis has. The explain handler only takes "why". |
| 13:26:20 | "What's your diagnosis?" | `_pcdoctor`: the same diagnosis | ✅ | | |
| 13:26:30 | "What's your recommendation?" | `_explain`: "...Your line brought to mind haven't, gypsies up.. Part by part: 'diagnosis' is haven't; 'What's' is What?." | ❌ | Same; the explanation text is nonsense ("haven't, gypsies up"). It shows the corpus neighbours, which mean nothing to a person. | Same fix; and the explanation should say which handler and why in plain words ("I read it as asking why I said the last thing"), never corpus neighbours. |
| 13:26:38 | "Stop." | nothing | ✅ | | |

### Stremio

| Time | You said | ASH | Verdict | Why | Fix |
|---|---|---|---|---|---|
| 13:26:56 | "Urban Streamio." | model (14 s): "I don't know" | ❌ | "Open Stremio" misheard. The app did-you-mean (`ad70c48`) didn't fire: it only compares the whole line to app names, and "urban" isn't close to "open". | Match the last word(s) against installed apps; a line that ends in an app name is "open <app>?". |
| 13:27:24 | "Open Streamio." | `_desktop`: "Opening Stremio." | ✅ | | |
| 13:27:32 | "Click how I met your mother." | `_control` (17 s): "I can't see 'how I met your mother'. Closest: 1 HowIMetYour, 2 met.your." | ⚠️ | Right in the end, slow. The screen reader glues words ("HowIMetYour"), so the exact match fails. | Compare labels with spaces and case removed ("howimetyour" contains "howimetyourmother" minus one word) before falling back to nearest labels. |
| 13:28:07 | "Click one." | "Clicked HowIMetYour. The screen changed after it." | ✅ | Bare number, 12 s. | One screen read per click (still not achieved). |
| 13:28:19 | "Click Last Used." | "I can't see 'Last Used'. Closest: 1 LASTUSED." | ⚠️ | Same glued-word problem. | Same. |
| 13:28:42 | "Click one." | "Clicked LASTUSED." | ✅ | | |
| 13:28:52 | "Fullscreen." | "Full screen." | ✅ | | |

### Free-moment question

| Time | You said | ASH | Verdict | Why | Fix |
|---|---|---|---|---|---|
| 13:30:22 | | "Earlier you said scroll. I keep getting things about scroll wrong. In a few words, what is scroll to you?" | ⚠️ | A fair question, but "scroll" worked every time today and yesterday. | Only ask about a word that really failed (the turn log now knows). |
| 13:30:40 | "It's an navigation command." | `_jarvis`: "commands (src/daemon/commands.py, 348 lines): Saying a command any reasonable way..." | ❌ | The answer to ASH's own question went to the code index, because "command" matched a module. | Right after ASH asks a question, the next line is its answer (the commit `8e7a0f5` does this for the wake word, not for routing). |
| 13:31:12 | "Scroll is a command for navigation." | `_rules_chain`: "Got it -- scroll is Scroll is a command for navigation." | ⚠️ | Kept, but the reply repeats the subject. | Strip "X is" from the kept text: "Got it -- scroll is a command for navigation." |

### Joke

| Time | You said | ASH | Verdict | Why | Fix |
|---|---|---|---|---|---|
| 13:35:24 | | "A SQL query walks into a bar, sees two tables, and asks: can I join you?" | ✅ | | |
| 13:35:50 | "That's funny, Ash." | "Ha." | ✅ | | Remember the joke landed; prefer that kind. |

### Shortcuts and the clipboard (the worst stretch)

| Time | You said | ASH | Verdict | Why | Fix |
|---|---|---|---|---|---|
| 13:45:10 | "What shortcuts do you know?" | `_task`: "You haven't taught me any tasks yet. Try: 'when I say start work...'" | ❌ | "Shortcuts" is a synonym for tasks in `tasks.py`. The shortcut table (`shortcuts.py`, ~30 chords) and skills are not consulted. | "Shortcuts" / "keyboard shortcuts" lists the keyboard table plus taught skills. |
| 13:45:22 | "What short cuts do you know?" | model, after "Give me a second": "Sure, here's that again in one short sentence: You haven't taught me any tasks yet." | ❌ | The new quick-run feature (`29592cc`) rewrote it as "Say that again in one short sentence" and sent it to the model. | Same as above; never send a repeat to the model. |
| 13:46:08 | "What keyboard shortcuts do you know?" | model: "I don't have a good answer to that one" | ❌ | No handler. | Same. |
| 13:46:53 | "Pause." | "Paused." | ✅ | | |
| 13:47:00 | "Open Clipboard." | model: "You haven't taught me any tasks yet..." | ❌ | "Clipboard" is not an app; Win+V isn't in the shortcut table. | Add Win+V (clipboard history), Win+. (emoji), Win+Shift+S and other Windows chords; "open clipboard" presses Win+V. |
| 13:47:17 | "Nevermind." | "No problem." | ✅ | | |
| 13:47:31 | "This is how you open your clipboard." | model: "I see you want to open the clipboard." | ❌ | Teaching phrase not recognised. | "This is how you X" with nothing after it: "Show me (say 'watch me') or tell me the keys." |
| 13:47:58 | "Learn this as opening your clipboard. Windows plus V." | `_learn`: "Looking that up -- I'll tell you what I find." then "I couldn't find a thing to learn in that." | ❌ | Went to web learning. | "Learn this as X. <keys>" is a key-combination lesson. |
| 13:48:08 | "I'm God." | nothing | ✅ | Unaddressed noise. | |
| 13:48:27 | "I'm gonna teach you how to open your clipboard when this brush fits." | model, then "Nevermind" | ❌ | "I'm gonna teach you how to X" not recognised (only "let me teach you how to X"). | Accept "I'm going to / I want to teach you how to X" and ask for the steps. |
| 13:48:38 | "How to teach you a key combination." | `_capability`: the learn-from-Google advert | ❌ | Wrong capability; nothing describes key teaching. | A `keys` capability: "Say 'remember <name> is Ctrl plus C' or 'watch me' and press it." |
| 13:49:44 | "remember this is how you open your clipboard: win + v" | `_notes`: "Noted: is how you open your clipboard: win + v." | ❌ | Kept as a note, with "this" eaten. My teach rule only takes "X is <chord>". | "remember <anything>: <chord>" and "<name>: press <keys>" are skills. |
| 13:50:02 | "Oven, clipboard." | "I'm not sure I heard that right -- I got 'Oven, clipboard'." | ✅ | Honest. | Could offer "Open clipboard?" (one known word plus one unknown). |
| 13:50:11 | "Open, clipboard." | rewritten to "what's on my clipboard" -> `_notes`: "You told me is how you open your clipboard: win + v (this afternoon)." | ❌ | It quoted the steps back instead of doing them. | A note that contains a key chord and is asked for as an action runs it (and offers to make it a skill). |
| 13:50:18 | "Do it." | `_go_ahead`: "Go ahead with what? I'm not waiting on anything right now." | ❌ | The last reply was about doing something, but it wasn't an offer. | "Do it" after a reply that names a doable step runs that step. |
| 13:50:27 | "Click..." | "Click, but the screen looks the same" | ❌ | A cut-off line clicked the mouse where it was. | A bare "click" with trailing dots (cut off) asks "Click what?". |
| 13:50:30 | "Nevermind." | "Sorry -- that's been a mess..." then "Sure." | ⚠️ | Second apology in 25 min. | Apology limit. |
| 13:51:06 | "remember open clipboard: press win and v" | `_notes`: "Noted: open clipboard: press win and v." | ❌ | Same: a note. | Same. |
| 13:51:14 | "Open Clipboard." | rewritten to "what's on my clipboard" -> "You told me open clipboard: press win and v (this afternoon)." | ❌ | Same. | Same. |
| 13:51:24 | "Do it." | "Go ahead with what?" | ❌ | Same. | Same. |

### Media

| Time | You said | ASH | Verdict | Why | Fix |
|---|---|---|---|---|---|
| 13:51:33 | "Play the video." | `_media`: "Playing The Modular Architecture of Intelligence." | ⚠️ | It played the YouTube video, while you had just been in Stremio. | The player in front gets the key. |
| 13:51:39 | "Stop." | nothing | ✅ | | |
| 13:51:45 | "Pause the video." | "Paused." | ✅ | | |
| 13:51:54 | "Switch to how I met your mother on Stremio." | `_desktop`: "Switching to Stremio." | ✅ | | |
| 13:52:01 | "Full screen." / "Again." | "Full screen." twice | ✅ | | |
| 13:52:13 | "Play." | `_media`: "Playing The Modular Architecture of Intelligence." | ❌ | Stremio was in front; the system media key went to the paused YouTube tab. | With a player window in front (Stremio, VLC, mpv), press space in it; use the media session only when nothing playable is in front. |

### Learning and the end of session 1

| Time | You said | ASH | Verdict | Why | Fix |
|---|---|---|---|---|---|
| 14:03:39 | "Learn about Turing machines." | `_learn`: "Kept: Turing machines -- A Turing machine is a mathematical model of computation describing an abstract machine that manipulates symbols on a strip of tape according to a table of rules. (the web). Say 'no' to drop it." | ✅ | Good name, good content. | It also made a junk web-search skill "Turing machines" (see Part 2). |
| 14:03:57 | "Stop." | nothing | ✅ | | |
| 14:04:13 | "Yellow." | model: "Yellow. It seems like you're looking for information on something related to yellow." | ❌ | A one-word noise line sent to the model. | One unaddressed word with no handler: nothing. |
| 14:04:30 | | **crash** | ❌ | The log stops mid-transcription: no error, no shutdown line. ASH was gone until 16:12. `state/crashes.json` has nothing. | See Part 2, G. |

### Session 2, 16:13: the crash

| Time | You said | ASH | Verdict | Why | Fix |
|---|---|---|---|---|---|
| 16:18:43 | "Why did the VC crash?" (PC) | `_knowing_gate`: "I don't know VC crash yet -- looking it up first." then "What the web gave for VC crash was not about it, so I didn't keep it." | ❌ | Looked up the web for its own crash. | "Why did you / the PC crash" is about ASH's own runs. |
| 16:18:51 | "Nevermind." | "Okay." | ✅ | | |
| 16:18:55 | "What's the crash report?" | `_facts`: "A crash reporter is usually a system software whose function is..." (Wikipedia) | ❌ | Encyclopedia definition. | Same. |
| 16:19:28 | "when did you crash last and why" | `_dangling`: "I only caught part of that -- say the rest?" | ❌ | A full sentence read as cut off. | Same. |
| 16:19:44 | "when did you crash last and why?" | apology, then model: "I don't know." | ❌ | ASH has no record of its own crashes. | Crash record. |

### The video, again

| Time | You said | ASH | Verdict | Why | Fix |
|---|---|---|---|---|---|
| 16:20:15 | "learn from this video: <link>" | `_pipeline_go` (77 s): "I learned 'The Modular Architecture of Intelligence' from the video's sound, transcribed here: In the second task, C2, ... Is that right?" | ⚠️ | Good name (fix `a49ae4a` held). But it re-transcribed a video it already learned yesterday, took 77 s, and the gist is one random sentence from the middle. | Know it already has the video ("I learned this video yesterday; want me to read it again?"). Gist from the summary, not the first passage. |
| 16:21:30 | "number the screen" | 11 s later: "I see: 1 speaking, 2 using screen + mic, 3 WhatI'mlearningaboutyou, 4 apps..." | ⚠️ | Numbered ASH's own console, which was in front. Asked during the learning wait, answered after it. | Skip ASH's own window when numbering (use the window behind it). |
| 16:21:45 | "that is correct" | `_learn`: "Good, I'll keep them." | ✅ | | |

### Self-knowledge

| Time | You said | ASH | Verdict | Why | Fix |
|---|---|---|---|---|---|
| 16:23:44 | "what can you do that i never used" | `_jarvis`: "2 of my 309 modules are imported by no other module: editor_server (392 lines), __main__ (142 lines)..." | ❌ | "Never used" was read as "unused code". | Capabilities minus what the turn log shows you used: "You've never used reminders, the timer, recall, the decision helper..." |
| 16:24:17 | "what features you have i never used" | same | ❌ | Same. | Same. |
| 16:24:41 | "thats cool that you know that much about your code" | "I'm 309 modules, about 94,489 lines. The biggest are ambient (14,141 lines)..." | ⚠️ | Compliment answered with a size report. Fine, but "thanks" first. | Praise gets a thanks plus one fact. |
| 16:25:00 | "what do you recommend i add / fix to your code" | "My last status note (2026-12-06) lists as not built: The frame parser: verb lexicon, typed objects, composition | One pipeline with a visible trace..." | ❌ | Three-day-old note, read with the separators ("|"). Three dissections and your wishes since are ignored. | Answer from the newest dissection's open fixes and your wishes list. |
| 16:27:32 | "what was your latest surprise" | "The last one was WhatsApp, at 16:21." | ⚠️ | True but cryptic. | "A WhatsApp window came up at 16:21 when I didn't expect it." |
| 16:27:51 | "what does your hippocampus do" | model: "Your hippocampus helps with memory and spatial navigation." | ❌ | "Your" read as yours, not ASH's. | "Your <module name>" from ASH's point of view is its own module. |
| 16:28:23 | "what does hippocampus.py do in your code" | "hippocampus (src/concepts/hippocampus.py, 424 lines): The fast learner. One-shot, sparse, temporary. Used by (package), bindings, temlink. Covered by tst_neuro.py, tst_tem.py, tst_temlink.py." | ✅ | | Explain what it does for the person ("it keeps today's moments, and where they happened"). |
| 16:28:48 | "what does it do" | rewritten to "what does hippocampus.py do" -> the same | ✅ | Working memory resolved "it" correctly. | Say something new the second time. |
| 16:29:07 | "what are the stuff i dont have downloaded here that you need" | model: "I don't know." | ❌ | The missing-tools list (`1adf144`) has the answer. | Route "what do you need / what's missing / what should I download" to it. |

### Wishes

| Time | You said | ASH | Verdict | Why | Fix |
|---|---|---|---|---|---|
| 16:30:07 | "it would be cool if you could have a full on theme system..." | `_wish`: "Noted as request 1: ..." | ✅ | | |
| 16:31:18 | "also it would be super cool if you could be able to add voices by recording stuff..." | model: "You asked about Khalid, what would you like to know about him?" | ❌ | "Also" at the start and "super" broke the wish pattern. The model invented "you asked about Khalid". | Allow leading "also / and / oh" and adverbs before "cool". |
| 16:31:41 | (same, without "also") | "Noted as request 2" | ✅ | | |
| 16:32:12 | "you should be able to mute the voice only for you" | `_wish`: "I can already do that -- say 'turn off the mic'." | ❌ | Voice confused with mic. | Muting ASH's speech ("be quiet", "text only") exists? If yes, say it; if not, note the wish. |
| 16:32:27 | "not the mic .. the voice" | model, nothing | ❌ | A correction of the last reply went to the model. | "Not X, the Y" after a reply redoes it with Y. |
| 16:33:10 | "you should be able to mute the voice (text to speech) only." | "Noted as request 3" | ✅ | | |
| 16:33:29 | "Hello." | "Hello, Immortal." | ✅ | | |

### Baymax

| Time | You said | ASH | Verdict | Why | Fix |
|---|---|---|---|---|---|
| 16:33:56 | "what are the similarities between you and baymax" | model (17 s): "Yes -- 'play', 'pause', 'next song', 'volume up', 'mute', and 'what's playing?'" | ❌ | The model's answer was replaced by the media capability text (the correction step picked "media"). | "Similarities between you and X": a comparison pipe (self-description, X's lesson, compare). |
| 16:34:36 | "get me who you are from your documentation and then compare that to baymax" | model: "I'm here, ready to assist. What similarities would you like to explore between me and Baymax?" | ❌ | A pipe in plain words, unrecognised. | Plain-words pipes: "get X from Y and then Z". |
| 16:35:07 | "learn who is baymax" | `_learn`: "Kept: who is baymax -- Baymax! is an American computer animated superhero science fiction comedy television miniseries..." | ❌ | Named "who is baymax"; the TV series, not the character. | Name after X; for a person or character, prefer the character article. |
| 16:35:24 | "true" | `_skill`: "true: search google for 'true', then click the first result, then read the title. Go ahead?" | ❌ | A skill called "true" exists, made by the where-engine's analogy. "True" was an agreement with the lesson. | Delete the skill; analogy only from skills that ran; "true / right / correct" after a lesson confirms it. |
| 16:35:36 | "no" | "Okay, not doing it." | ✅ | | |
| 16:35:47 | (pipe again) | model: "I found Baymax is a character from a Disney/Pixar film, voiced by James Hong. How might his characteristics relate to mine?" | ❌ | Wrong (Baymax is voiced by Scott Adsit), and it asks you to do the comparison. | Same pipe fix; the model must not state facts not in its context. |
| 16:36:28 | "dumbass im asking you" | model: "You seem frustrated, let's check your last interactions with Khalid." | ❌ | Invented "Khalid" (your name used as a third person). | A rephrase-with-insult means "answer the last question": retry it. |
| 16:38:00 | "when i tell you dumbass im rarely meaning it in an aggressive way .. i just like to use it as an endearing playful comment" | model: "Want me to look into playful comment more and tell you what I find?" | ❌ | The engagement add-on (`671e6ab`) offered to research "playful comment". | A statement about how you talk is a preference; keep it ("Got it: 'dumbass' is playful from you.") and use it in the insult handler. |
| 16:38:26 | "what?" | "I said: Want me to look into playful comment more..." | ✅ | | |
| 16:38:32 | "why" | `_explain`: "...focus dumbass im rarely. Your line brought to mind What?, yer, Hmm. My answer is about sentiment analysis, visit., Hmm." | ❌ | Explanation is gibberish. | Plain explanation (handler and reason). |
| 16:38:40 | "stop" | nothing | ✅ | | |

### Family

| Time | You said | ASH | Verdict | Why | Fix |
|---|---|---|---|---|---|
| 16:39:13 | "whos Linda's family" | model: "Linda has a daughter named Sara." | ❌ | Invented. The family handler takes "X's <relation>", not "X's family". | "X's family" lists every relation the people map and where-engine have for X: "Linda is your sister, so her family is yours: Afif (father), Hadi (brother)." |
| 16:39:36 | "why did u say that" | rewritten to "why did u say whos linda family" -> `_loose_command`: "Did you mean 'why did you say that'?" | ❌ | Working memory replaced "that" with the last question, then the did-you-mean offered the original. | Never resolve "that" in "why did you say that"; it means the last reply. |
| 16:39:41 | "yes" | `_explain`: "You asked me to: 'why did u say whos linda family'... brought to mind didn't, yer, opposite Adi.." | ❌ | Explained the rewritten line, in gibberish. | Same. |
| 16:39:57 | "why did u say whos linda family" | "Did you mean 'why did you say that'?" | ❌ | Loop. | Same. |
| 16:40:08 | "whos Linda's family" | `_who`: "I've come across 'Linda's family' in things like 'who's Linda's family', but nothing more." | ❌ | Quotes your question as evidence. | Never count your own questions as knowledge. |
| 16:40:41 | "from what you know whos Linda's family" | `_who`: "From what you've said before: 'whos Linda's family'" | ❌ | Same. | Same. |
| 16:40:53 / 16:41:06 | "why did you say that" / "why did you say that ?" | "Did you mean 'why did you say that'?" twice | ❌ | Loop. | Same. |
| 16:41:22 | "I'm gonna kill you, Ash." | model: "I see you're feeling pretty intense about something. Is this about something specific?" | ⚠️ | Calm, but frustration after four loops should end the loop and own it. | Frustration after repeats: "Sorry, I was stuck on 'why did you say that'. Linda is your sister; I don't know her family beyond yours." |
| 16:41:48 | "Yes, you're being good. Did you say that?..." | model, nothing said | ❌ | | |
| 16:42:28 | "Hadi is Linda's brother" | `_who`: "From what you've said before: 'from what you know whos Linda's family' / 'who's Linda's family'" | ❌ | A statement was answered as a question (the 8 Dec fix covered "X's son is Y", not "Y is X's brother"). | Both forms are relation statements. |
| 16:42:42 | "whos my family" | `_who`: "I looked in the people I know and there's nothing about 'Linda's'." | ❌ | Stale subject from working memory. | "My family" lists your relations. |
| 16:43:02 | "why" | `_explain`: "...brought to mind user's sister., father's name bro., user's father.. Part by part: 'family' is user's sister... My answer is about Linda., Wikipedia., Charlotte.." | ❌ | Gibberish, but it shows the knowledge was there ("user's sister", "user's father"). | Same. |
| 16:43:41 | "whos hadi" | `_who`: "Hadi is Linda's brother." | ⚠️ | Kept, but it knew Hadi is your brother and didn't say it. | Say every relation: "Hadi is your brother (and so Linda's brother)." |
| 16:44:02 | "and does he have any other known relatives?" | `_knowing_gate`: web lookup of "any other known relatives" | ❌ | | "Relatives of X" from the people map. |

### Pipes, Claude, shutdown

| Time | You said | ASH | Verdict | Why | Fix |
|---|---|---|---|---|---|
| 16:45:26 | "how to use your pipe feature" | `_capability`: "Each step's output becomes the next step's input... 'find the lease, summarize it, then save it as a note'..." | ✅ | | |
| 16:45:44 | "and why didnt you use it today" | model (32 s): "I looked in the people I know and there's nothing about 'Linda's'." | ❌ | Stale subject; 32 s. | "Why didn't you use X" about a feature: say when it would have applied ("for the Baymax comparison; I didn't recognise it as a pipe"). |
| 16:46:25 | "switch to claude write : '<the dissection request>'" | model (24 s): "You have requested I switch to Claude for this task. I'll proceed as you instructed. First, let's dissect..." | ❌ | Not split into switch + type; the claim filter missed "I'll proceed". | "switch to X (and) write/type Y": switch, wait for the window, type Y. Widen the claim filter. |
| 16:47:13 | "Squad." | "Sorry?" | ✅ | | |
| 16:47:20 | "Switch to cloud." | "Switching to Claude." | ✅ | | |
| 16:47:57 | "Shut down." / "Yes." | "Shut ASH down completely? Say yes to confirm." / "Shutting down. Bye." | ✅ | | |

**Tally (95 handled turns plus the dropped and silent ones):** about 36 ✅, 12 ⚠️, 53 ❌, 2 🔇.

---

## Part 2. What the turns have in common (root causes)

### A. A single change can break an unrelated line (my regression)
"How are you doing" -> the teach-by-doing advert. Capability matching scores single words, so adding a head word anywhere changes unrelated questions. No test covers "how are you".

### B. Teaching has five doors and none of them makes a skill from your words
Notes (`_notes`), tasks (`_task`), skills (`_skill`), shortcuts (`shortcuts.py`), and web learning (`_learn`). Today you tried six wordings and every one landed in a door that keeps text, not actions. Then "Do it" had nothing to run.

### C. `skills.json` is polluted
All 17 skills are "search Google, click the first result, read the title", made automatically for every learned concept by `learnweb._save` (including "3.6K", "youtube.py", "(2) The Modular...", "who is baymax", "Turing machines"). One more, "true", was made by the where-engine's skill analogy. So the skill matcher can fire on ordinary words.

### D. Working memory rewrites lines it should leave alone
Four rewrites today; one right ("what does it do" -> hippocampus.py), three wrong ("why did you say that" -> "why did you say whos linda family"). Also "Open, clipboard" -> "what's on my clipboard". And stale subjects ("Linda's") answered "whos my family" and "why didn't you use it today".

### E. Your own questions are counted as knowledge
"From what you've said before: 'whos Linda's family'" and "I've come across 'Linda's family' in things like 'who's Linda's family'". The 8 Dec fix (`ddcfe02`) removed requests from "you told me"; the `_who` handler and the corpus search still read them.

### F. The explanation handler shows internals as if they were reasons
"'PC.' is yer", "brought to mind haven't, gypsies up", "My answer is about sentiment analysis, visit., Hmm". Six explanations today; none was understandable. It also fires for "what's your recommendation" and for "why" after anything.

### G. Crashes are invisible
The process died at 14:04:30 without a Python error. Nothing records an unclean end, so "when did you crash" can only say "I don't know".

### H. Comparison and pipes in plain words are not recognised
"Similarities between you and X", "get X from Y and then compare". Pipes need "then" between known verbs.

### I. The new engagement features act without judgment
The research offer for "playful comment", the "Say that again in one short sentence" rewrite, "You asked about Khalid", "You seem frustrated, let's check your last interactions with Khalid". The model is being asked to add something, and it invents.

### J. Clicks still slow, and glued words
12-17 s per click; "HowIMetYour", "LASTUSED", "WhatI'mlearningaboutyou". The OCR joins words, so exact matching fails and the nearest-label fallback rescues it.

### K. Media keys go to the wrong player
The system media session plays the last browser tab, not the app in front.

### L. Small-talk and noise go to the model
"What's up" (dropped), "Okay, never mind" (22.8 s), "Yellow", "That gonna last my BC". About a third of model calls today were for lines that needed no model.

---

## Part 3. What went right, and which earlier fix it was

| What | From |
|---|---|
| Nearest labels plus a bare "Click one" (twice) | 7 Dec control fixes |
| Video lesson named "The Modular Architecture of Intelligence", not "3.6K" | `a49ae4a` (8 Dec) |
| Wishes noted and numbered (three) | wishes handler |
| "Hadi is Linda's brother" kept, "whos hadi" answered from it | `0868d3a` |
| "what does it do" resolved to hippocampus.py | working memory (`16c70a9`) |
| PC diagnosis, joke and "Ha.", "Hello, Immortal.", switching, full screen, shutdown with confirmation | older features |
| "Turing machines" learned with the right definition and name | learning fixes |
| The one-line-per-turn log, which made this dissection possible | `e4b9a83` |

---

## Part 4. The commits since 8 Dec (50, +2,900 lines; `ambient.py` 14,140 lines)

1. **8 Dec 16:32-16:55 (17 commits), the 8 Dec dissection's fixes:** Afif's daughter, where-engine cleanup, learned list skips junk, ASH's own words not "you told me", numbered lists expire, extension questions by rule, own echo dropped from click targets and one shared screen read, video naming, model claims replaced, terminal and Spotify advice, commas in clicks, whole transcripts as passages, answers from the matching part, lessons as pipe sources, app did-you-mean.
2. **The 8 Dec evening session and its fixes:** "Linda is my sister" kept, "assistant" offered back as "sister", short yes/no after a question.
3. **"Fifty changes to how ASH thinks" (about 25 commits, 8 Dec night):** engagement dial, one more thing after an answer, the newest question gets the bare yes/no, the turn log and "which part answered", working memory, the encoding gate, holding back a handler that went badly twice, episodes and one recall, curiosity and patience, "how sure are you", state across restarts, a missing-tools offer.
4. **Two restore commits** (`situation`, the journal replay tool) after another commit overwrote them.

How today rated them: the turn log, video naming and relation statements helped; working memory and the engagement add-ons caused more wrong turns than right ones; the missing-tools offer, "how sure are you", recall and the where-engine were never reached by anything you said.

---

## Part 5. Fixes, ranked by upside per change

| # | Fix | Size | Turns it fixes today |
|---|---|---|---|
| 1 | Remove "doing" from the `watch` capability; add "how are you", "what's up" and "never mind" variants to the ritual and courtesy handlers by rule. | tiny | 13:23 x2, 13:24, 13:24:56, 13:25:07 |
| 2 | Never resolve "that" in "why did you say that"; never offer did-you-mean for the line as said. | tiny | 16:39-16:41 (6 turns) |
| 3 | Delete the 17 junk skills; stop `learnweb._save` making web-search skills; analogy only from skills that ran. | small | 16:35 "true", and future false skill matches |
| 4 | One teaching door for keys: "remember X: <keys>", "X: press <keys>", "this is how you X: <keys>", "learn this as X. <keys>", "I'm going to teach you how to X". All make a skill, read back once; "do it" runs it. | small | 13:47-13:51 (10 turns) |
| 5 | Seed Windows chords (Win+V clipboard, Win+. emoji, Win+Shift+S, Win+E, Win+D...) as skills; "what (keyboard) shortcuts do you know" lists them and taught skills. | small | 13:45-13:47 (4 turns) |
| 6 | Family from the people map: "X's family", "my family", "relatives of X", "Y is X's brother" as a statement, and every known relation said ("your brother"). The model never answers a people question. | small | 16:39-16:44 (8 turns) |
| 7 | Your own questions are never evidence (`_who`, corpus search). | tiny | 16:40 x2, 16:42 |
| 8 | Explanations in plain words: which handler took it and why, never corpus neighbours; "what's your recommendation" is not "why". | small | 13:26 x2, 16:38, 16:39, 16:43 |
| 9 | Crash record: a "running" marker at start, "clean stop" at shutdown; an unclean end is kept with the last log lines and memory use; "when did you crash / why did you crash / crash report" answers from it. | small | 16:18-16:19 (4 turns) |
| 10 | Self-knowledge routing: "features I never used" (capabilities minus turn log), "what should I fix" (newest dissection plus wishes), "your hippocampus" (the module), "what do I need to download" (missing tools). | small | 16:23-16:29 (5 turns) |
| 11 | The engagement add-on never offers research for a statement about how you talk; a statement like "when I say X I mean Y" is a kept preference. The quick-run rewrite never goes to the model. | small | 16:38, 13:45:22 |
| 12 | The next line after ASH's own question is the answer to it (not routed elsewhere). | small | 13:30:40 |
| 13 | Wish pattern takes a leading "also / and / oh" and "super cool". | tiny | 16:31:18 |
| 14 | Plain-words pipes and comparison: "get X from Y and then compare that to Z", "similarities between you and X". | medium | 16:33-16:35 (3 turns) |
| 15 | Media keys go to the player in front (space in Stremio/VLC). | small | 13:52 |
| 16 | Compound "switch to X write Y"; widen the claim filter ("I'll proceed", "as you instructed", "let's dissect"). | small | 16:46 |
| 17 | Glued OCR words: match labels with spaces removed before the nearest-label fallback; skip ASH's own console when numbering. | small | 13:27, 13:28, 16:21 |
| 18 | The apology at most once per 30 min and not in the first 10 lines. | tiny | 13:25, 13:50, 16:19 |
| 19 | Noise lines (one word, unaddressed, low confidence) never go to the model. | tiny | 13:25:23, 14:04 |
| 20 | Already-learned videos are recognised before re-transcribing; the gist comes from a summary, not one middle sentence. | small | 16:20 |

Fixes 1, 2, 3, 7, 13 and 18 are tiny and remove 15 wrong turns. With 4, 5 and 6 (small) the total is about 37 of today's 53 wrong turns, in about three hours.

---

## Part 6. Where to widen what already works

1. **The turn log is the best thing added this week.** Use it for:
   - "what did I never use" (capabilities minus turns);
   - the free-moment question (ask only about handlers that failed);
   - a nightly report of every addressed line that went to the model, as tomorrow's work list.
2. **Self-knowledge is strong on code and weak on meaning.** It knows "hippocampus.py, 424 lines, used by temlink", but not what that does for you. Add one sentence per module, written for the person, and route every "your X" there first.
3. **The people map knows more than it says.** The explanation at 16:43 showed "user's sister", "user's father" in memory while the answer said "nothing about Linda's". Every family question should come from the people map and the where-engine, with the model never allowed.
4. **One teaching door.** "Remember", "learn this", "this is how you", "when I say", "watch me" should all ask one question: "something to do, or something to know?". Keep doing-things as skills and knowing-things as lessons, and offer to run a skill straight away.
5. **Pipes need plain words.** "Get A, then compare it with B" and "similarities between A and B" are the two most natural ways to ask for one. Recognising those two shapes would make pipes something you use, not something you have to learn.
6. **Fewer new systems, more checks.** This week added the where-engine, working memory, engagement, episodes, reward. Today, working memory and engagement caused 10 wrong turns, and the others were never reached. A replay of the last three days' real lines on every commit (the harness exists, `4096819`) would have caught the "how are you doing" regression and the "why did you say that" loop before they reached you.

---

## Part 7. What I checked directly and what I did not

- Reproduced: the `watch` capability match for "How are you doing?"; the contents of `skills.json` (17 web-search skills plus "true" from `analogy`); the working-memory rewrites (log lines "Resolved ... (working memory)"); the log ending at 14:04:30 with no error.
- Read from the logs and source, not reproduced: everything else.
- Unknown: why ASH stopped at 14:04. The log just ends mid-transcription, which points to the process being killed or crashing natively (out of memory, a native library), not a Python exception.
