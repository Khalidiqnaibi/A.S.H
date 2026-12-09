# The 2 Dec session (13:13 - 13:39), moment by moment -- what happened, why, how to fix it, 15 + 15 ideas, how much more

Source: state/journal/2026-12-02.jsonl (what was heard, 67 rows) and state/remarks/2026-12-02.jsonl (what ASH said). Causes marked **(seen)** I read in the code or the record; marked **(likely)** I have not reproduced yet -- the fix for each starts with a test that reproduces it. The session ended with "Ash, shut down, this is awful."

## 1. The session, in order

| Time | You said | ASH said | What was wrong |
|---|---|---|---|
| 13:14 | What was the last update? | The last commits | fine |
| 13:14 | How do you use your mind? | "On it." ... you said nevermind | No answer at all; "On it" is an ack for a task that did not exist. The mind work (M0-M3) just landed and ASH cannot explain it. |
| 13:15 | What do you have about Samsung Notes? | A quote of your own note | Answered "what do you hold", not what you meant (the feature). |
| 13:15 | What tools do you have about Samsung Notes? | "Beep boop, thinking" -> nevermind -> "Sorry -- that's been a mess" | Wrong door; slow; nothing. Same question as yesterday 14:18. |
| 13:16 | How to use your Samsung Note tools? | "I can help you set reminders or track your notes in Samsung Notes." | The model guessed; the manual has no page for how. |
| 13:16 | "Nice, good shit." (praise) | **"I understand you're frustrated, let's try a different approach."** | Praise read as anger because of the swearword. |
| 13:17 | "No, I meant you did well." | **"...frustrated, let's focus on something you're comfortable with."** | You corrected it; it said it again. |
| 13:17 | Bruh. / "Blay my video." | "...frustrated, let's try a different approach." | "Blay" = play; no command attempted, only the canned line. |
| 13:18 | Ash, Blue. -> nevermind. Ash, Play. | "Play what?" then "Ash, play the video" -> "Playing." | Three tries for "play" with Stremio in front and the video paused. |
| 13:19 | Thank you. | "Anytime." | fine |
| 13:26 | But do you know? | counts of people, things, concepts | The topic-less question; no "which?" asked. |
| 13:27 | Boss. -> Pause. | "Sorry?" -> "Paused." | "Boss" = pause (the known mishearing); the 2nd try worked. |
| 13:27 | what did you learn | "Instagram (google)..." first | Junk lesson on top; no ordering by what you just learned. |
| 13:28 | Tell me more about fpgas | "use fpga's: A field-programmable gate array..." | Right content, label is the request ("use fpga's"), not the subject. |
| 13:29 | How to use them? (x2) | "Let me see." / "Still working on it" (15 s each) / **"You asked how to use fpgas, I provided information on what they are."** | "them" was resolved (by the model) but the answer was *what* not *how*; 30 s lost; the same answer twice. |
| 13:30 | From Google, learn how to use them. | **"These don't look like what they say: from Google how to chunk tasks to smaller tasks (google). Forget them?"** | The pronoun was not resolved, the line fell into the clean-up proposer and opened a *Forget them?* question about an unrelated old lesson. **(seen: the question is the clean-up wonder; the pronoun is not resolved before the learn handler)** |
| 13:30 | What? / nevermind | "Hmm, let me chew on that." | The pending question was never cancelled by "nevermind" (see 13:34). |
| 13:30 | "I have a CBU on the working motherboard for an ARM chip for a phone. How can I use this motherboard as a circuit and extend on it?" | looked up "working motherboard or ARM chip", kept "ARM chip", then (second pass) **"I don't have much information about ARM chips or CBUs yet."** 17 s | It learned ARM chip and then told you it does not know ARM chips: the learned note is "used once" and the first pass spent it (**seen: `learned_note` is cleared after one use; the line is processed twice**). Also no one noticed CBU = CPU. |
| 13:31 | I meant CPU. | **"CPU at 54%, memory at 64%..."** | A correction of the last line answered as a machine status because it contains "CPU". |
| 13:31 | Why did you say that? | **"I haven't suggested anything lately."** | The why-handler explains *suggestions* only. |
| 13:32 | From Google, learn what an ARM chip is and what a CPU is. | learned both | worked |
| 13:33 | (a tip: "Did you know? control: click, scroll...") | | A tip fired **while a keep-or-not question was waiting**, and presence said "user went away" 40 s before you spoke. |
| 13:33 | "It is, yes." / "Keep them." / "Ask, keep them." / "Ash, keep them." | nothing, nothing, nothing, **"I haven't suggested anything lately."** | None of those is accepted as a yes to "Is that right?" (**seen: yesno.is_yes("Keep them") and is_yes("It is, yes") are both False**); the first three were also marked *unaddressed* and dropped. |
| 13:34 | "Keep what you learned." | **"Forgot the lesson 'what an ARM chip is', the lesson 'what a CPU is'."** | The worst moment: you said keep, it forgot. The *Forget them?* question from 13:30 was still open 4 minutes later and a line about "what you learned" was taken as its answer. **(likely: no expiry on pending questions; "keep" and "forget" not told apart)** Undo fixed it. |
| 13:34-35 | what is a CPU / what is an ARM chip | correct from the lessons | works |
| 13:35 | What did I tell you about my ARM chips and CPU? | **"You haven't told me anything about your ARM chips and CPU."** | You had told it (13:30) -- a statement is not kept as something said. |
| 13:35 | Try to remember. | **"I'm sorry you feel that way, let's focus on something more positive."** | Emotion line to a request. |
| 13:35-36 | What? / What? / "What are, why are you saying something that you didn't write on the screen?" | "I understand you're feeling frustrated" x2, then **"I can't read anything on the screen right now."** | "on the screen" triggered the screen reader; your complaint was a question about ASH's own words. |
| 13:36 | "You can read what on my screen, don't make things up bro." | "You're in Stremio-shell-ng. It's mostly text. I couldn't make out any text on it." | Contradicts the 13:36:26 line one breath earlier ("I can't read anything"). |
| 13:37 | "Don't, I didn't tell you to read my screen, I told you you can." | same line again | Same answer to a different message. |
| 13:37 | Dumbass. | **"You asked to click New, but I couldn't understand what you meant with the screenshot."** | You never asked that; "click New" is from **yesterday** (14:59). Old control lines leak into today's prompt. **(seen: yesterday's lines are in the history the model gets)** |
| 13:37 | "I didn't ask at all, what are you saying you are hallucinating, why?" | "I understand, let's try this again." | no explanation |
| 13:37 | "You keep saying stuff that is not on the screen and you write something that is completely different than you say. Why is that?" | "I can't read anything on the screen right now." | The real complaint (spoken text differs from written) was never answered. **(likely cause: `speech.spoken_form` shortens the spoken line in brief mode -- repair mode turns brief on -- while the screen shows the full line; the remarks log keeps only one of the two)** |
| 13:38-39 | "What do you know about your core dash?" / "...about your code, Ash?" | **"I understand, let's start fresh."** (x4, plus once for "shut down, this is awful") | The same sentence for four unrelated lines. The model repeats the last canned reply it can see. |
| 13:39 | Ash, shut down, this is awful. | "I understand, let's start fresh." | A **command** swallowed by the emotion reply. Second try: "Shut ASH down completely? Say yes." -> "Yes!" -> bye. |

## 2. Root causes, grouped (why these twenty moments are really seven problems)

1. **The frustration note poisons the model.** Repair mode hands the model "the person is frustrated, keep it short, no guessing, no questions" (brain.py `repair_note`), and the model answers *to the note* -- "I understand you're frustrated" -- for praise, for questions, and for a shutdown command, then copies its own last reply forever. Emotion must be handled by rules (shorter, quieter, a plain fix), never by an emotion sentence, and never to a line that was a question or a command. Swearing is not anger: "nice, good shit", "no, I meant you did well" carry positive words.
2. **Pending questions never expire and are matched too loosely.** The *Forget them?* from 13:30 destroyed the lessons you asked it to keep at 13:34. Yes/no lexicons miss "keep them", "it is, yes", "that's right"; "nevermind" does not clear a pending question.
3. **No thread.** "them", "it", "that", "I meant CPU", "why did you say that", "try to remember", "give me an example" each need the last Reading/topic. Today each handler guesses or falls to the model. (This is the Mind design M1-M2 of 1 Dec.)
4. **Statements are not kept and not answered as statements.** The long CBU line was looked up word by word, learned in part, then forgotten ("you haven't told me anything").
5. **ASH does not know itself.** "How do you use your mind", "what do you know about your code", the Samsung Notes tools -- asked on 30 Nov, 1 Dec and today; answered by the model, or "let's start fresh". The manual has no how-to pages and nothing answers questions about the code or the mind.
6. **What is written and what is said differ, and the log cannot show it.** You can see it; ASH cannot, so it answers a different question.
7. **Everything is slow when it is wrong.** 15-30 s "Still working" for answers that were wrong, twice, identically.

## 3. How to fix each (in the order that removes the most frustration per hour)

| # | Fix | Where | Test |
|---|---|---|---|
| F1 | Remove the emotion sentences. No reply is ever "I understand you're frustrated / let's start fresh / let's try a different approach": repair mode only shortens, drops fillers, and attempts the line. A command or question always gets its answer. Replace `repair_note` with rules. | brain.py, repair.py, ctlbridge `_frustrated` | the 13:16-13:19 and 13:38-13:39 lines in order; none answered with an emotion sentence; "shut down" acts |
| F2 | Praise with a swearword is praise; "no, I meant you did well" corrects the previous misread. A positive-word guard before frustration. | tone detector (phrasebook / repair) | "Nice, good shit", "no I meant you did well", "bruh" alone |
| F3 | Pending questions: 60 s expiry, "nevermind/no/stop/cancel" clears them, re-ask restates the question, and every pending question names its own polarity (keep vs forget). A line that mentions "keep" can never answer a forget question as yes. | one pending-question registry (yesno.py + wondering) | the 13:30-13:34 sequence: Keep-what-you-learned leaves the lessons |
| F4 | Yes/no lexicon: "keep them", "it is, yes", "that's right", "correct", "keep it", "yes keep", "no drop it" for the confirmations that ask "is that right / keep?". "Keep them" answers the keep question. | yesno.py + learnweb | the five 13:33 lines |
| F5 | Resolve pronouns before any handler: them/it/that/this one -> the focus concept (M2). "How to use them" = how-to of FPGAs; "learn how to use them" = learn how to use FPGAs. | Mind focus, before `_learn_request` | 13:29-13:30 lines |
| F6 | A correction of the last line: "I meant X" / "no, X" / "not X, Y" re-runs the previous line with the substitution (CBU -> CPU) and says it did; never a new query. | new `correction` label | 13:31 |
| F7 | "Why did you say that" explains the last reply from its Reading (what line, what act, what was chosen), for every kind of reply, not only suggestions. | explain.py + `_last_why` | 13:31, 13:37 |
| F8 | One line, one reading: the same line is never processed twice (13:30:56 / :58), the learned note survives both passes, and "Kept: ARM chip" is followed by an answer that uses it. | knowing gate + brain `learned_note` | the CBU line |
| F9 | A session window: the model's history is this session's last 10 minutes only; yesterday's control lines never leak ("you asked to click New"). | brain history builder | Dumbass-line replay |
| F10 | Said = shown. The remarks log stores both texts; if the spoken form differs, the screen shows it ("(said: ...)") or brief mode is off in repair; "what did you just say" returns what was spoken. | speech.py, remarks | a brief-mode reply; both texts equal unless the user turned brief on |
| F11 | Statements are kept as claims ("I have a CPU on the working motherboard for an ARM chip for a phone") with the user as the source; "what did I tell you about X" finds them. | M4 claims, notes | 13:35 |
| F12 | "On the screen" inside a complaint is not "read the screen". The screen handler needs a command or a question about the screen. | `_screen` meaning guard | 13:36 |
| F13 | Tips never fire while a question is pending or the user spoke in the last minute; "away" needs silence on the mic too. | presence/tips | 13:33 |
| F14 | ASH explains itself: pages for the mind ("how do you use your mind"), the code ("what do you know about your code" -> the repository summary), Samsung Notes, each as a manual page (the man-style manual of the 1 Dec list). | manual overhaul | the three questions |
| F15 | "Play" with a video paused in front = play, no "Play what?". Bare mishearings by sound: Blay, Boss, Blue, CBU, core dash. | media + phonetic | 13:17-13:27 |

## 4. 15 ideas for the user experience (how it feels)

1. **Never say what you feel; show what you are doing.** One short line of state under every answer: "Heard: 'how to use them' -> FPGAs (from your last question)". When it is wrong you can fix the part that is wrong.
2. **A visible conversation card.** The console shows the current thread: the topic ("FPGAs"), the last reading, what is pending ("Keep ARM chip? -- yes / no, expires in 40 s"), and clickable Yes/No. Today none of this is visible, so you cannot tell what a "yes" will do.
3. **Spoken == written, always**, with a speaker toggle for "short out loud" that is shown on the line.
4. **Fast first response, honest slow one.** Speak the first sentence of a model answer at once; at 6 s say "this is a long one -- say stop", not 12; never repeat the same answer twice.
5. **One-tap corrections.** After any answer: "wrong", "not that", "I meant ..." on screen and by voice; each is kept and shown in a "what I got wrong today" list that feeds the seeds.
6. **A recoverable state, not a mess.** "Undo" for lessons exists; extend it to *every* destructive thing, and show "Undo" on the line itself for 30 s.
7. **Calm when you are annoyed.** Shorter answers, no jokes, no tips, fewer fillers, and a one-line "what do you want me to do?" only after three misses -- never a mood sentence.
8. **Say less, do more.** Commands answer with the action ("Paused") or nothing; "Okay"/"On it"/"Beep boop, thinking" are removed where nothing is being done.
9. **Confirmations you can see.** What ASH keeps is shown as a card (title, first lines, source, Keep / Forget / Rename) at the moment it keeps it.
10. **Ask which, not guess.** Topic-less or ambiguous lines produce a two-choice question with the counts, once.
11. **A real "stop".** Stop cancels speech, the job, and the pending question together, and says what it cancelled.
12. **A thread that remembers the last ten minutes**, shown and clearable ("forget this conversation"); yesterday's lines are never in it.
13. **Quiet by default in a video or game**: no tips, no remarks; one tiny corner indicator for listening/thinking/speaking, and the mic state obvious.
14. **A 30-second "today" panel on wake**: what it learned, what it got wrong yesterday and fixed, what is waiting for you (pending questions, proposals).
15. **A voice that matches the moment**: confirmations short and flat, explanations slower, errors plain ("I couldn't close the tab -- no browser in front") with the next option.

## 5. 15 ideas for other interactions and features

1. **A correction command** ("I meant CPU", "no, play the other one", "not Opera, Chrome"): substitutes into the last line and re-runs.
2. **Pronoun and ellipsis resolution everywhere** (them/it/that/the second one/again/also for X).
3. **Learn how-to properly**: "learn how to use FPGAs" fetches *procedures* (steps, a first project), stores them as a lesson of kind how-to, and "how do I use them" answers from it.
4. **Statements kept as claims and facts** ("I have a CPU on a working motherboard from a phone"), found by "what did I tell you about X", feeding project ideas.
5. **Hardware companion**: from what you hold (motherboard, ARM chip, servo, Arduino) and the constraints profile, "what can I build with this", pinouts and datasheets looked up on demand (online, budgeted), with a parts-you-can-get filter.
6. **The Briefing for every model call** (the mind): focus, claims, what is known, what is not known, what was just learned (spent once, kept for the second pass).
7. **Explain myself**: "why did you say that / what did you do / why is it slow" for every reply, from its Reading and route.
8. **Ask-for-clarification questions that matter** (one, never two in a row) when a line has two readings (CBU/CPU, "play").
9. **Quick media control by sound** (Blay, Boss, Blue) using the phonetic table, learned from the lines you correct.
10. **Self-knowledge pages**: the mind, the code, each feature (man-style), generated from the code and the coverage table, answering "how do you use X" and "what do you know about your code".
11. **Replay and diff of a session**: "show me what went wrong in the last ten minutes" lists each line, the route, the reply, and which fix (F1-F15) it matches -- and the replay test runs on your real session after every change.
12. **Auto-prioritised fix list**: the digest turns repeated misses (the same question on 30 Nov, 1 Dec, 2 Dec) into ranked proposals; three days in a row of the same question becomes "I could not answer this three days running -- add a page?".
13. **A real shutdown/command guard**: commands (shut down, stop, pause, play) are matched before any emotion or model path, always.
14. **A confirmation guard for destructive replies**: forget / delete / clean-up needs a fresh, explicit yes in the last 30 s that names the thing; "keep" can never trigger it.
15. **Learn from the screen and the video in front** (the ladder of 1 Dec: captions, page text, title + OCR) with a source line, because you are mostly in Stremio and YouTube when you ask.

## 6. How much more it needs

Be honest about size: the three documents of 1 Dec plus today's give about 110 items. Not all matter equally.

- **To remove the frustration in this session** (F1-F15 above): about **10-12 hours**, 15 commits. F1, F2, F3, F4, F12, F13 are small (about 3 hours together) and would have prevented 11 of the 20 bad moments by themselves.
- **To make it feel like a different product** (add the Mind phases M1-M5 and the conversation card, ideas UX 1-3, 9, 10): another **14-18 hours**.
- **Everything of 30 Nov - 2 Dec** (the recommender, delegation, planning, the manual, Spotify/monitors/video-on-screen): another **35-45 hours**.
- So: about **a day and a half of work** gets to "it stops making things worse"; about **four days** gets to "it holds a conversation"; **a few weeks** gets the whole list. What I need from you: ten minutes with the microphone after the first batch (the replay uses your real lines, but only you can say if "Keep them" now feels right), a decision on whether brief spoken mode should exist (F10), and permission to remove the emotion sentences completely (F1) rather than rewording them.

## 7. Order

1. F1, F2, F13 (stop the damage), F3, F4 (confirmations safe), F12.
2. F9, F8, F10, F7 (the model is given the right things and you can see why).
3. F5, F6, F15, F14 (pronouns, corrections, play, self-knowledge).
4. F11 and the claims; then the Mind phases and the UX ideas.
Each fix is one commit with the exact lines of this session as the test (tests/tst_session1202.py: the 13:14-13:39 replay, with a fake model that echoes its prompt, so "I understand you're frustrated" can never pass).

## 8. Why yesterday's work (Mind M0-M3, the front desk, the stray-yes fix, the control mishearings) did not change this session

Checked, not assumed. The session's ASH started at 13:12:58 on 2 Dec; the last of yesterday's commits (M3) is from 23:22 on 1 Dec. The new code was running.

1. **The Reading is computed and then nothing decides by it.** `ambient._handle` runs `comprehend.read(...)` *before* `_rules`, but the rules (every `_xxx_request` handler: forget, why, screen, status, media, learn...) never look at it. Of everything the Reading produces, exactly two things are used: the topic stack (pushed after the read) and a briefing note for the language model -- and `mindbrief.build` writes one only for a belief or an opinion question ("not for a plain question or a command"). The knowing gate is the single place that refuses a statement by the Reading's act. So the design sentence "every line becomes a Reading first and everything else is chosen from it" was built as a side channel *beside* the router, not as the front of it. The center is not the center.
2. **The Reading itself is wrong on the lines that mattered** (`comprehend.read` on today's lines, stack = fpgas): "Nice, good shit" -> statement about "good shit"; "Ash, shut down, this is awful" -> statement (not command, not feeling); "I meant CPU" -> a correction with focus "meant cpu" (the substitution is not extracted); "Why did you say that" -> question about fpgas (it is about ASH's last reply); "How do you use your mind" -> focus "use"; "Keep what you learned" -> command about "learned" (keep vs forget is not told apart). Right: "How to use them?" -> focus fpgas; "I meant CPU" -> correction; the CBU line -> focus "arm chip".
3. **The only model-facing change (M3) did not cover these lines.** Today's bad answers were to plain questions, commands and feelings. The briefing is for beliefs. The model for those lines was still given the repair note ("the person is frustrated") and its own last canned reply.
4. **Phases that carry the promise were not built yet**: M4 (claims kept -- "what did I tell you about my ARM chips" still said nothing), M5 (dialogue manager: ask, one question, pending questions), M6 (route by concept), M7 (learning loop). The earlier fixes F3/F4 (pending-question expiry, yes/no words) were never in M0-M3.
5. **The unit tests used the wording the fix was written for, not the wording that was said.** Yesterday's fixes pass on "Boss song", "Obend CMD", "'Why?' after a bare yes"; today's lines were "Boss." alone, "Blay my video", "Why did you say that" after a status line, "Keep what you learned". `tst_journalguard` only checks that a new label does not *capture* an old real line; nothing checks that a new feature *works* on the real lines. Nobody ran yesterday's own session through the build before saying it was fixed.
6. **Nothing was run live against the session's lines after the commits.** The live ASH run of 30 Nov found a real bug (arithmetic googled); the same step was not done after yesterday's 20 commits.

### What changes in how this is built
- **A session replay test**, `tests/tst_session1202.py` (and one per frustrating session from now on): the real lines in order, a fake model that echoes its prompt, assertions on the *reply kind* per line (an action, an answer, a question -- never an emotion sentence, never a stale pending question). A fix is not done until its session replays clean.
- **The Reading goes in front.** One decision function takes the Reading and the pending question and returns: act on a command (always first), answer a question, hold a statement as a claim, resolve a correction, or ask; the handlers become the organs it calls, not a list tried in turn. Until that exists, adding more readings changes nothing -- which is what happened.
- **Reading accuracy gets its own table test** (the 14 lines above are the first rows) before any decision relies on it.
