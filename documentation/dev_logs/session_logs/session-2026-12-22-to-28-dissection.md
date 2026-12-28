# 22, 26 and 28 Dec 2026: what went wrong, and the fix A.S.H already has

Four runs: 22 Dec 08:40-11:48, 26 Dec 09:44-10:19, 26 Dec 13:52-16:56, 28 Dec 09:38-15:00. Line numbers (Lnnnn) are in `logs/ashd.log`. Code references are to `a3adcd7`.

Part 1 was checked a second time against the code. Part 2 (speed, media, screen, calendar, machine) was read once and its second check was not finished. No fix here has been applied or tested in the running app.

## Part 1. Checked

### Questions about the owner's own family were sent to Wikipedia

high | corrected | size: small

- 12-22 L31318 "Who's the family who's Hadi?" -> "I couldn't find a Wikipedia page for “family who's Hadi”."
- 12-22 L31331 "Ash, Who's the Family of Hadi?" -> Adolf Hitler's relatives; L31341 "I meant from your memories." -> the owner's own question quoted back
- 12-22 L31651 "Who's had this family?" -> own questions quoted back
- 12-26 L34406 "Who is the family of Linda?" and L34417 "Who's the family of Linda?" -> Lyndon B. Johnson's family; L34432 "Who is the family of Linda Iqnaibi?" -> no page; L34441 "From your memory." -> nothing
- 12-28 L35297/L35313 "Who is the brother of Linda?" -> no Wikipedia page; the third ask (12:09:41) went to the model, which answered correctly after about 40 s
- 12-28 L35345 "Who's had his brother?" -> Ronald and Donald Harris; L35379 "Who is Hadi's dad?" -> The Haunted House (Shinbi Apartment)

**Cause.** src/daemon/runtime/rt_learning.py:134 (_TEM_POSS_Q) reads only "X's brother", never "the brother of X". src/daemon/memory/remember.py:285 (_WHO_IS) does not read "the family of X". So the line falls to _facts_request (rt_planning.py:1574) or the wikipedia option in _who_options (rt_memory.py), and src/daemon/agenda/facts.py ~152 takes the first search hit without checking it is the person asked about. After a "Nope" the 30-minute route veto (route_tuner.py:183-202, 707) pushes the same question from _who on to _facts and then to the model.

**Fix.** 1) remember.py:285: let _WHO_IS accept an optional "(the) family/relatives of" before the name, so the existing who_is answers. 2) rt_learning.py:134: add "who is the <relation> of X" to _TEM_POSS_Q, feeding the existing temlink relative_of; if kb.person_known(X) and there is no answer, say "I don't know X's dad yet". 3) Skip Wikipedia in _facts_request and _who_options when the topic holds a family word plus a kb.person_known name.

**Could break.** A public person who shares a first name with someone known, asked with a family word ("the brother of Linda Ronstadt"), would no longer reach Wikipedia.

**Without code.** Say "Who is Linda's brother?" or "Who is Hadi?": both are answered from memory. Saying "remember Hadi is my brother" also lets ASH work out Hadi's dad (tested on a copy: "Hadi's father is Afif, your father").

### A misheard line about a download froze ASH silently for about 160 seconds

high | corrected | size: small

- 12-22 L31158 (08:57) "Ash, the download in the terminal finish." -> nothing until L31162 (08:59:55); then L31177 (09:01:05) "Download completed. Let's move on to the next task."
- "Ash, Switch to the smaller model.", heard at 08:57:41, waited until 09:01:07

**Cause.** src/daemon/compose/gate.py (looks_like_task) accepts a line on meaning score alone, and src/daemon/runtime/rt_compose.py:98 then calls planner.plan_request (a model call plus one retry, planner.py:93-130) inside the handler with no spoken cue. That the planner used the 161 s is INFERRED: routes.jsonl shows the time was spent inside the route chain, but the planner writes no log line.

**Fix.** gate.py: also require one of its own patterns _WHEN/_DO/_INTO/_CHAIN before accepting. rt_compose.py:98: wrap plan_request in the existing _thinking_cue(True) (rt_speech.py:675) and cancel it afterwards. The proposed "skip when watch.parse_request covers it" does nothing: _watch_request runs earlier and had already declined this line.

**Could break.** A real multi-step request worded with none of those request words would no longer be planned.

**Without code.** Say "tell me when the download finishes" (it watches the Downloads folder only) or "tell me when ollama finishes" (it watches the program).

### Correct answers were thrown away because ASH thought it was denying an ability

high | confirmed | size: small

- 12-26 L32251 a list of abilities read out, stopped at L32258
- 12-26 L32261 "Recommend me new abilities to add to Ash." -> after 198 s, L32283 "I don't have a good answer to that one..." (L32280 reply replaced, L32281 replacement judged an echo)
- 12-26 L33092/L33093 calendar question -> "Yes -- say “watch me”..."
- 12-26 L33122/L33123 "Read my calendar." -> "Yes -- “remind me in ten minutes...”"

**Cause.** src/daemon/selfaware/capabilities.py:129-140 (denies) needs only a negative word, "you" or "ash", and a feature word anywhere in the whole reply. src/daemon/ambient.py:1061-1066 swaps in the feature's canned line. Then ambient.py:1101-1111 puts every canned line into the text "handed" to the model, so the echo check rejects the swap as well.

**Fix.** capabilities.py:129: test sentence by sentence, and require ASH as the one who cannot ("I can't / don't / I'm unable", or "you can't teach me") in the same sentence as the feature word. ambient.py ~1107: skip is_echo when the reply was just replaced by a capability line.

**Could break.** Some real denials will slip through; a pattern that is too loose replaces good answers again.

**Without code.** For ideas say "What should we add?" or "suggest features"; both skip the model's free answer.

### Numbered answers were cut to the heading or the first item

high | confirmed | size: small

- 12-26 L32515-L32518 the three laws of robotics: only law 1 was spoken, after 63.6 s
- 12-26 L33238/L33239 "What features do you recommend adding to Ash that are not there?" -> "I'd recommend Ash could be enhanced with a few more capabilities.", followed by the owner's "Are you fucking kidding me?"

**Cause.** answerctx.Context.trim (applied at src/daemon/ambient.py ~1121) and src/daemon/companion's repair.shorten (repair.py:168-172, applied at ambient.py:1141-1147) both split on a full stop followed by a space, so the "1." of a list counts as the end of a sentence.

**Fix.** In both functions, first check for list lines with the existing _ITEM pattern (src/daemon/voice/speech.py:104). If there are any, trim leaves the list whole and shorten keeps the heading plus the first three items.

**Could break.** Longer replies while the owner is annoyed, which is what shorten was written to avoid.

**Without code.** Say "thanks" or "that's better" to end repair mode, then ask again.

### ASH read its internal prompt notes aloud

high | confirmed | size: small

- 12-26 L33829 "...In this video we have seen how] [This line brings to mind: Nope., Hmm, visit..] (Corrected: ...)"
- 12-26 L34071 "[This is based on the context of your previous queries.]"

**Cause.** brain.py:734-736 adds "[This line brings to mind: ...]" to the prompt, the model copies it, and honest.sanitize (honest.py:464+) does not list that opener or its relatives.

**Fix.** honest.py: extend the existing _PROMPT_BLOCK with the openers "This line brings to mind", "This is based on", "mentions:", and drop a stray closing bracket.

**Could break.** Low while it is limited to these openers; stripping every bracket would remove legitimate text.

**Without code.** Nothing prevents it; "stop" ends the reading.

### "What is my favorite color?" was answered from Google and documents

high | confirmed | size: small

- 12-26 L34080, L34084, L34085, L34125, L34128, L34132, L34193: repeated asks and wrong answers
- 12-26 L34207 answered after 105.3 s
- 12-26 L34254 "Your favorite color is purple." (the owner's stored answer is blue)
- 12-26 L34398 the leftovers were read out again under "about me"

**Cause.** Taste._ASK (taste.py:793) has no "my favorite X" wording. _kept_request is pinned ahead of _taste_request, and _knowing_gate then looked "favorite color" up on the web as an unknown topic. _lesson_say (rt_learning.py) also answers with the best passage of ANY document, not only the lesson asked about.

**Fix.** Add "what is my favorite X" to Taste._ASK, and return False from _kept_request and _knowing_gate when the existing _taste_asked(text) (rt_memory.py:1111) is true. In _lesson_say accept a passage only when its document is the lesson.

**Could break.** If taste holds nothing on the subject it must also look at the stored "about ..." facts, or it will say it doesn't know.

**Without code.** Say "forget favorite color" to drop the web lesson, then tell ASH the colour again. I did not run this one.

### The model claims work and experiences it never had

high | confirmed | size: small

- 12-26 L33335, L33374 claims of things done or experienced; L33355 "I haven't done anything" (not a false claim in itself)
- 12-28 L34729 "I can definitely create a new skill for you, Immortal. Let's call it “Drawing”." (nothing was created)
- 12-28 L35121 "I'll look up some recipes from Google for you. Here are fifteen I found: ..." (no lookup happened)
- 12-28 L35409 agreed to a standing rule that was not kept

**Cause.** honest._DID (honest.py:524) and selfknow.ungrounded (selfknow.py:132) list only a few claim verbs, so "I found", "I've watched it many times myself", "download completed" and "I can create a new skill" pass.

**Fix.** Add those wordings to honest._DID and to selfknow.ungrounded, and answer with the existing NOT_DONE line.

**Could break.** Honest offers ("I'll look that up") could be blocked; match them only together with a claimed result.

**Without code.** Ask "why?" after a claim, and use the real commands ("learn ...", "watch ...") rather than free conversation.

### "Learn" lookups about Asimov were rejected as off-topic

high | already fixed | size: one-liner

- 12-26 L32650/L32655
- 12-26 L32656/L32660
- 12-26 L32677/L32682
- 12-26 L32781/L32784

**Cause.** The misheard spelling "Issac Azimov" and leftover source words did not match the page's words exactly, so a correct page was thrown away.

**Fix.** None needed; restart the daemon on HEAD if it is still running older code.

**Could break.** None from this item. The loose spelling match (ratio 0.8) could accept a near-namesake.

**Without code.** Say "learn about Isaac Asimov" again.

### ASH throws away the owner's own words because it thinks they are its own voice

high | corrected | size: small

- L31211/L31216/L31224 'Take notes from this video.' dropped 3 times right after ASH's own tip (L31208) told him to say it
- L31327 'Who's the family of Hadi?'
- L32521 'What are the three laws of robotics?'
- L33128 'Switch to the small model.'
- L34262 'What's your list of things to write a rule for?'
- L34462 'Yes.' after ASH asked him to say yes to confirm; the second Yes (L34466) worked
- L34904/L34907 'What have I asked you to add?' (tip at L34900)
- L35243 'Louder.' (ambiguous, could be a real echo)
- L35309 'Who is the brother of Linda?'

**Cause.** src/senses/echo.py:30 and :88-89 (LATE_S=25: a near-exact repeat up to 25 s after ASH finishes counts as echo) plus :28-29 and :87 (TAIL_S=2.5 at 60% word overlap). The long windows exist to cover slow transcription: src/senses/mic.py _finish hands the guard time.time() taken AFTER transcription, not the moment he spoke. Over 423 utterances that lag had a median of 0.94 s and a maximum of 9.55 s.

**Fix.** In src/senses/mic.py _loop, record the time when the utterance closes (before _early_result) and pass it through _finish to guard.is_echo. Then in echo.py drop LATE_S and cut TAIL_S to about 0.5. Skip the echo check for an utterance during which on_barge_in fired (covers L34262, L34904). Let a bare yes/no through when ASH's line contains 'say yes' (covers L34462).

**Could break.** tests/tst_echo.py:71-72 asserts that a repeat 18 s late 'because of slow transcription' is still an echo; it must be changed to pass the true time. Doing only the analysts' version would let slow real echoes through, because the start time is late by the transcription lag.

**Without code.** Put 'Ash' in the line, type it, or wait: about 25 s before repeating a phrase ASH just said, about 3 s for a 'yes'.

### The route tuner treats rewording, repeats, an invited 'no' and 'why did you say that' as corrections, then blocks the right feature

high | confirmed | size: small

- L31252 'skip ahead 5 seconds' (from 'Again.') went to the model, 123.1 s (L31269)
- L32453-L32456 'No.' to an offer that said to say no was logged as a correction
- L33057/L33061 calendar question then the 'tomorrow' version, vetoed and searched instead
- L34417 family of Linda
- L35060/L35091 recipes, 129.3 s
- L35313/L35324 brother of Linda, 40.0 s
- L34815 'Skip five seconds.' blocked by the permanent veto
- L35889 ASH asks when to use its learn feature, 1 s after a meal answer

**Cause.** src/daemon/runtime/route_tuner.py:183-203 note_followup calls session_veto (:707-712, 30 minutes) for any signal, including 'rephrased' (cosine >= 0.8, :723-742) and 'repeated'. _NEG2 (:57) includes 'why did you say'. propose() (:371) turns three such rows into a permanent veto, and misfire_list (:753) counts them all.

**Fix.** In route_tuner.note_followup (:183-203) call session_veto only when the signal is corrected, undone or angry. Return early for a bare yes/no when nlu/dialogue.pending(rt, rt.clock()) is not empty. Drop 'say' from _NEG2 (:57). Make analyse() put only those three signals into its corrected counts. Then remove veto._control_request from state/routes_overlay.json, with ASH stopped and a copy kept.

**Could break.** Real complaints made only by rewording will no longer be learned from. No test in tests/ covers the tuner. Time-critical: the weekly allowance frees up about 10:03 on 29 Dec, after which the next tuner run may permanently block _learn_request and _who_request on lines like 'Learn 15 recipes from the internet.' and 'Who is the family of Linda?'. Vetoes do not wait for approval, so --decline does not help; only _veto_safe could refuse them.

**Without code.** Reword strongly ('read up on Isaac Asimov' parses) or restart ASH to clear a 30-minute block. When ASH asks 'When should I use it?', say 'skip', not 'use it when ...', which would block those examples for good.

### 'Mute Mike for 10 minutes' turned the microphone off with no timer

high | corrected | size: one-liner

- L32066 'Ash, Mutemike for 10 minutes.' went to the model
- L32098 'Microphone off. Use its button in the console...' with no time kept
- L32109 the mic came back about 40 minutes later

**Cause.** src/daemon/voice/voicectl.py: 'mike' is already understood as the mic in the plain form, but the timed branch of parse() (about :182-198) lacks it and returns None. The meaning chooser then picks mic_off, and src/daemon/nlu/meaning.py:341 replaces the line with the fixed 'turn off the mic', dropping the time.

**Fix.** src/daemon/voice/voicectl.py parse(): before matching, replace \bmute\s*mi(?:ke|c)\b with 'mute mic'.

**Could break.** A person called Mike: 'mute Mike' already means the mic today, so nothing new breaks.

**Without code.** Say 'mute the microphone for 10 minutes'.

### Asking what features to add goes to the model for minutes

high | corrected | size: one-liner

- L33198
- L33208
- L33220 (199.6 s)
- L33880 'Recommend stuff to add to Ash.'
- L33906

**Cause.** src/daemon/runtime/rt_suggest.py:21 _SUG_ADD does not match any of his five wordings, so _suggest_request declines.

**Fix.** rt_suggest.py:21: also accept 'what features/things do you recommend|suggest adding ...' and 'recommend stuff/things to add (to you/Ash)'.

**Could break.** Require 'add' in the wording so 'recommend stuff to watch' is not caught.

**Without code.** Say 'Recommend features to add to Ash' or 'What features should you add?'.

### ASH answered talk meant for someone else in the room, one to two minutes late

high | corrected | size: small

- L33714 'Hello, Linda.' correctly ignored
- L33758 'Love?' answered at L33807 after 86.6 s
- L33808 'Alright, you like it?' (84.4 s)
- L33830 'Please deal.' answered after the mic had been muted
- L33818 he had to type 'mute mic for 30 min'

**Cause.** The analyst blamed the 'continuing the exchange' lift; it was not involved. The three lines scored on their own words in src/senses/address.py: 'a question' 0.35, 'second person/a question' 0.75, 'direct request' 0.55. What is missing is any memory that he had just greeted someone else. Lines already queued are also still answered after the mic goes off.

**Fix.** src/senses/address.py: when score() returns 'said to <name>', note the time on the Conversation. For the next 2 minutes cap lines without 'Ash' that are not known commands at the existing CAP_OTHERS (0.30). In rt_speech.py:850 (mic_off) drop microphone events still in self._queue.

**Could break.** For two minutes after greeting someone he must say 'Ash' for questions; known commands still pass. It works only for names ASH knows.

**Without code.** Say 'mute mic for 30 minutes' when someone is with you.

### Garbled questions were answered with random document passages

medium | corrected | size: small

- 12-22 L31078/L31081 "What is the under of?" -> "Fusion / re-ranking latency per query..."
- 12-22 L31349/L31352 "What does that even help?" (rewritten to "What does family even help?") -> "DYE Indigo..." from page 141 of a survival book; the owner said "Stop."

**Cause.** mindread's reading (used at rt_memory.py:539-565) accepts topics such as 'under of' and 'family even help'. Two different lookups then match: learnweb.find_learned matches on the single word 'under', and the passage store gives full coverage for common words. turnstate.resolve (turnstate.py:63-80) had put a stale topic ("family") in place of "that".

**Fix.** rt_memory.py ~539: test the parsed TOPIC, not the line, against the existing _DANGLING (rt_lines.py:33) and ask what was meant. For the second case do not answer from documents when the line was rewritten by turnstate.resolve.

**Could break.** "What is the point of?" now gets a question back instead of an answer; real follow-ups to documents may need the document named.

**Without code.** Say "stop" and repeat the question with the subject in it.

### "Why did you say that?" was rewritten into nonsense

medium | confirmed | size: small

- 12-28 L35419/L35421 -> read as "Why did you say relationship graph before?" -> "I looked in my concepts and there's nothing about “Hadi's dad”."
- 12-28 L35428 "Why?" -> "I'm not sure I can explain that one..."
- 12-26 L32541 "Why did you say that?" -> L32542 "Why did you say new?" -> L32546 a changelog, stopped at L32549

**Cause.** turnstate.resolve (turnstate.py:63-80) replaces "that" with the current topic before the explain handler sees the line. Separately, _explain (explain.py ~255-329) has no case for the "arbiter" kind that _who_request stores.

**Fix.** turnstate.resolve: return None when explain.asked_why(text) is true. explain.py: add an "arbiter" case that returns the stored why["why"].

**Could break.** Very low: only lines that already read as "why" questions are affected.

**Without code.** Say just "Why?" right after the answer. It works for most answers, not for "who is" answers.

### ASH calls a sister a brother and does not know Hadi is the owner's brother

medium | corrected | size: small

- 12-28 L35358 "Who is Hadi's brother?" -> "Hadi's brother is Linda (I worked it out -- Hadi is Linda's brother)."
- 12-28 L35371 "Who is my brother?" -> "I don't have your brother's name written down..."

**Cause.** Knowledge._person (src/daemon/memory/wondering.py ~658) created a second record "linda" beside "linda iqnaibi", which breaks the chain owner - Linda - Hadi. relative_of (src/daemon/learn/temlink.py:320-342) also treats brother and sister as the same tie and offers the owner as a result.

**Fix.** wondering.py ~658: when a one-word name is unknown and the existing kb.candidates(name) returns exactly one full name, use that record. temlink.relative_of: resolve names the same way, drop results whose stored relation has the other gender, and never list "you". Also say "your brother", not "me's brother".

**Could break.** A second real person named Linda would be merged into the first.

**Without code.** Say "remember Hadi is my brother" (the word "remember" is needed). Tested on a copy: ASH then answers who your brother is and who Hadi's dad is. The wrong "brother is Linda" stays.

### Requests were stored as facts, and a command as the answer to a question

medium | corrected | size: small

- 12-26 claims c76-c80 hold requests and questions
- 12-28 L34577 "Use the smaller model." also settled "How are you holding up today?"
- 12-28 L35393 "You should always see your relationship graph before you answer from Wikipedia." and L35871 "Ash, recommend me a meal to eat." stored as claims

**Cause.** comprehend._COMMAND (comprehend.py:34) lacks recommend/suggest/use/switch/change, so these lines are read as "statement", and ambient.py ~1975-1987 stores statements of five or more words. For the mood question, asks.py ~343-382 accepts any short statement as the answer.

**Fix.** Add those verbs to comprehend._COMMAND. In asks.py reuse FreeMoment.is_not_an_answer (companion/freemoment.py:278) and add use/switch/change to its _NOT_AN_ANSWER (:273). Do not store lines that ASH had rewritten.

**Could break.** "I use it a lot" must stay a valid answer, so match the verb only at the start of the line.

**Without code.** Nothing needed day to day; the wrong claims already stored have to be forgotten one by one.

### Asking for ideas to improve ASH went to the slow model instead of the ideas feature

medium | confirmed | size: small

- 12-22 L31563/L31566 "Ash suggests 10 additions to your features."
- 12-28 L34582 raw commit titles read out for "What was the latest update?"
- 12-28 L34593 "What can we add into your capabilities to make you better, Ash?" -> model, 186.2 s
- 12-28 L34643 "Ash, what other stuff we can add to you to make you better." -> 97.6 s
- 12-28 L34789 "What do you recommend to add to Ash?" -> the latest update

**Cause.** _SUG_ADD (src/daemon/runtime/rt_suggest.py:21-25) knows only a few exact wordings.

**Fix.** Widen _SUG_ADD: optional "suggests", an optional number, "to your features/capabilities", "what can we add to/into", "what other stuff we can add", "what do you recommend to add/adding".

**Could break.** Low. It sends more people to the ideas feature, which is itself slow and silent today (see the separate item).

**Without code.** Say "What should we add?" or "suggest features".

### The ideas feature ran about 4 minutes in silence and proposed something ASH already has

medium | confirmed | size: medium

- 12-26 L33936 (15:49:17) asked -> L33948 (15:53:15) "1. Thematic Customization", although themes had already shipped

**Cause.** _suggest_run (rt_suggest.py) runs engine.run with the model inside the handler with no cue. The list of what ASH already has (_have, kinds.py:32) holds only compose blocks and skills, and state/wishes.json still lists the theme wish.

**Fix.** Wrap the call in the existing _thinking_cue. Add the manual's entries to _have, placed first because of the 40-item limit. Remove a wish once it ships.

**Could break.** A longer list makes the prompt larger, so the wait may grow a little.

**Without code.** Say "what have I asked you to add", then "forget wish 1" (use the theme wish's number).

### Source and question words became part of the subject to learn

medium | corrected | size: small

- 12-26 L32453 "Kept: what are the laws of robotics"; L32499 "Kept: three laws"
- 12-26 L32655, L32656, L32781 subject "from Wikipedia who is Issac Azimov"
- 12-26 L32738/L32743 subject "googlewho"

**Cause.** _LEAD in learnweb.py:39-43 strips "from Google" but not Wikipedia or YouTube, and question words are never removed. The second path in knowing.candidates has the same gap. That path was reached because the invited "No" vetoed _learn_request for 30 minutes.

**Fix.** Add wikipedia and youtube to _LEAD, THEN pass the result through the existing knowing.clean. Strip learnweb._SOURCE_WORDS in knowing.candidates. In route_tuner.note_followup treat 'Say “no” to drop it' like a question.

**Could break.** clean('how to make shakshuka') gives 'to make shakshuka', so run it only after "how to" has been removed.

**Without code.** Say "learn about Isaac Asimov" with no source word.

### Learned lessons are read out cut off in the middle of a sentence

medium | corrected | size: small

- 12-26 L32524/L32528 "...The rules were introduced in his 1942 short (from google, which I read)"
- 12-26 L32552/L32556 the same lesson again
- 12-26 L32453 the laws themselves were never stored

**Cause.** The cut that was heard is in src/daemon/memory/knowabout.py:65, which takes the first 200 characters of the lesson. The stored lesson is whole (286 characters). The findings blamed learnweb.py ~736, whose 300-character cut is a similar risk but not this one.

**Fix.** knowabout.py:65: use the existing learnweb.gist(s, 200) instead of s[:200]. Do the same at mindread.py:171 (260) and learnweb.py ~736 (300).

**Could break.** Slightly shorter answers. The laws themselves are still missing, because only the short web summary is kept.

**Without code.** Ask ASH to read the page itself while it is open, instead of asking for the lesson.

### After "I couldn't find it" the question still went to the slow model

medium | corrected | size: small

- 12-26 L32661, L32685, L32744, L32761, L32785

**Cause.** The first ask is fixed at HEAD: rt_lines.py ~660-667 stops when nothing was found (c17aa08). What remains is RETRY_S = 3600 in knowing.py: the same question within the hour skips the lookup gate and goes to the model.

**Fix.** When a topic is still inside RETRY_S, repeat the "I couldn't find that" line instead of passing the question on.

**Could break.** A question the model could have answered from general knowledge would get "couldn't find it" for an hour.

**Without code.** Reword the question or spell the name differently.

### "Save that" saved nothing

medium | already fixed | size: one-liner

- 12-22 L31047, L31058
- 12-26 L32812, L32821 "I wanted you to save that what you just learned and learn it as something."

**Cause.** No handler tied "save that" to the last answer.

**Fix.** None for the short form. Optional: widen the pattern at rt_learning.py ~964 to accept "I want(ed) you to save that ...".

**Could break.** A looser pattern could catch "save that file".

**Without code.** Say just "save that" right after the answer.

### ASH answered questions about itself with inventions

medium | confirmed | size: small

- 12-22 L31575/L31609 "Ash, what do you like?" 133.8 s
- 12-22 L31613/L31630 "What does your Goldot Pie do?"
- 12-22 L31709/L31724 what the relationship network does
- 12-22 L31730/L31749 "Can you speak Japanese?" 72.6 s
- 12-22 L31883/L31900 "How can we add a mcb server tools to you?"

**Cause.** No rule or capability line covers these questions, so the model answers freely. langlearn.KNOWN (langlearn.py ~43) knows only "what languages do you know/speak".

**Fix.** Add "can you speak X / do you speak X" to langlearn.KNOWN. Add two capability lines in capabilities.py: the relationship graph, and MCP servers (pointing to mcp_servers.json).

**Could break.** Low. "What do you like?" and misheard names still reach the model.

**Without code.** Say "Can you speak Japanese with me?". For MCP, create mcp_servers.json in the A.S.H folder in the format shown at the top of tools/MCP_client.py, then restart.

### Keys, apps and TV shows were stored as people

medium | corrected | size: small

- 12-22 L31303, L31410, L31523, L31934, L31938: questions about "Up", Stremio, Switch and Robot as if they were people

**Cause.** memory_router.py:225-260 trusts the name finder's PERSON label and filters only through hygiene.keep_entity and hygiene.retype (hygiene.py:59-72), which know a short list of tools. The newer not_a_person check (wondering.py:508) is not used there.

**Fix.** In hygiene.keep_entity/retype, also call not_a_person and compare the name with the installed apps in state/apps.json (whole name only). The existing memory clean-up uses the same functions and would then remove the old entries.

**Could break.** A person whose name equals an app's full name would be dropped; Linda, Hadi, Robin and Grace are not affected.

**Without code.** The clean-up command will not remove these until the filter changes; forget them by name.

### The owner's own questions were quoted back as evidence

medium | corrected | size: one-liner

- 12-26 L32805, L32826 earlier "who is Issac Azimov" questions quoted as what the owner had said

**Cause.** The filter at rt_memory.py:957 drops only lines that START with who/what/do you/tell me/learn, so "from your memory who is Issac Azimov." passes.

**Fix.** rt_memory.py:957: also skip lines that contain "who is" or "what is" anywhere, or for which the existing Arbiter.named(line) returns a source.

**Could break.** A real statement containing "who is" ("my friend, who is a doctor") would not be quoted.

**Without code.** Ask "Who is X?" directly instead of "from your memory ...".

### "Learn 15 recipes from the internet" was treated as one topic and then faked

medium | confirmed | size: small

- 12-28 L35052/L35056 "Learn 15 recipes from the internet."

**Cause.** learnweb.concepts treats a number plus a plural as one topic. ASH learns one topic at a time and has no "find N things" step.

**Fix.** In learnweb.concepts drop a leading number and answer that it learns one topic or one link at a time, asking which recipe.

**Could break.** Topics that really start with a number ("3D printing", "5G") must be kept: strip only a separate number followed by a plural.

**Without code.** Name one recipe ("learn how to make shakshuka") or give ASH a link to learn from.

### "Always check your relationship graph before Wikipedia" was agreed to but not kept

medium | corrected | size: small

- 12-28 L35393 "You should always see your relationship graph before you answer from Wikipedia."; L35409 the model agreed

**Cause.** arbiter.py correction() reads only short corrections within 180 s, so this line is ignored. The rule already exists: Arbiter.decide scales Wikipedia down to 0.4 when a personal source fits. It failed because the family lookup returned nothing (see the family item).

**Fix.** Fix the family lookup first; that gives the behaviour asked for. Optional: have correction() accept "always ... before Wikipedia" and reply that this is already the order.

**Could break.** None from the family fix beyond what is listed there.

**Without code.** Right after a wrong answer say "I mean from your memory".

### ASH's own disk warning was explained as something the owner had asked for

medium | confirmed | size: one-liner

- 12-28 L35751 "Your disk is filling up fast: at this rate it will be full in under two hours."
- 12-28 L35756-L35757 "Why?" -> "You asked me to tell you when that happened."

**Cause.** rt_planning.py:122 falls back to "that happened" for any watch message, but fired_what (watch.py:400) is filled only for watches the owner set. The disk trend message (watch.py:481) is ASH's own.

**Fix.** rt_planning.py:122: when the text is not in w.fired_what, store the existing "observation" kind, which explain.py already words.

**Could break.** Very low.

**Without code.** Ignore that explanation; the warning came from ASH's own disk check.

### The count of unexpected shutdowns is doubled

medium | confirmed | size: one-liner

- 12-22 L31150 shutdown count spoken
- 12-28 L34630 shutdown count spoken

**Cause.** src/daemon/selfaware/crashwatch.py:127 asks Windows for every System event with Id 41, without naming the source, so events from other sources with the same number are counted too.

**Fix.** crashwatch.py:127: add ProviderName='Microsoft-Windows-Kernel-Power' to the filter.

**Could break.** Very low; the count will drop, so an old "already told" number may no longer match.

**Without code.** Treat the number as about half. If the power failed, say "the power went out"; ASH reads that as the cause (tested).

### ASH's own 'switched window' event is counted as the owner correcting it

medium | confirmed | size: one-liner

- L34334 'Switch to Samsung Flow.' worked, then routes.jsonl row 505 (12-26 16:46:46) logged 'switched to Samsung Flow (was on Stremio for 3166s)' as 'rephrased'

**Cause.** src/daemon/runtime/routes.py:404-408 dispatch calls route_tuner.note_followup for every event without checking that it came from the user.

**Fix.** src/daemon/runtime/routes.py:404: call note_followup only when rt._user_source(ev) is true.

**Could break.** Very low: only non-user events stop being counted.

**Without code.** Nothing useful by voice; a restart clears the 30-minute block.

### The tuner spends its three weekly changes switching off features that were simply not used

medium | confirmed | size: small

- L34617 retire _clipboard_request
- L34618 retire _reminder_request
- L35881 further changes refused: 'this week's limit of 3 changes is reached'

**Cause.** src/daemon/runtime/route_tuner.py:46 (CAP_PER_WEEK=3) and :503 count 'retire' proposals (:388-393), which are made for any route never picked in the log. _canaries never reverts a retirement.

**Fix.** route_tuner.py:388-393: drop the retire proposal for routes with no evidence at all (n = 0), or leave 'retire' out of the count at :503. Then remove the two names from 'disabled' in state/routes_overlay.json.

**Could break.** Do the correction-counting fix first: freeing the allowance on its own would let the wrong vetoes be applied sooner.

**Without code.** Use the fixed wordings, such as 'remind me to ... at ...'. The two names can be removed from 'disabled' by hand while ASH is stopped.

### Pressing Windows plus an arrow by voice: some wordings still fail

medium | corrected | size: small

- L31426
- L31432
- L31439/L31453
- L31457
- L31465
- L31822
- L31843
- L31854

**Cause.** Mostly fixed in HEAD by 1c70f9a. Two things remain: src/daemon/devices/control.py:93 _PRESS does not allow 'the ... key' or a comma after the verb, and the permanent _control_request veto in state/routes_overlay.json blocks lines close to 'Click Windows and Up.'.

**Fix.** control.py:93: allow an optional 'the' and 'key' around the modifier and the key, and a comma after the verb. Clear veto._control_request (see the route tuner problem).

**Could break.** Low. Keep the pattern anchored to a known modifier plus a known key.

**Without code.** Remove the _control_request entry under 'veto' in state/routes_overlay.json while ASH is stopped. 'Go back 5 seconds' and 'Skip 10 seconds' are not blocked.

### The 'not what I meant' button sent its text to the model

medium | already fixed | size: one-liner

- L31084 (86 s)
- L31133-L31149 (95 s)
- L31858

**Cause.** The button's line had no handler at the time, so the model answered it.

**Fix.** None needed.

**Could break.** None.

**Without code.** Use the button; it now asks what you meant.

### A question put off for lack of memory was replayed 0.1 s later

medium | confirmed | size: one-liner

- L31134 -> L31135 -> L31149

**Cause.** src/daemon/runtime/rt_device.py:320-343 _defer_for_memory keeps a question on a single memory reading at or above 92%. src/daemon/runtime/rt_answers.py:294-327 _deferred_step replays it on the first reading 5 points lower, with no minimum wait.

**Fix.** rt_answers.py _deferred_step: return while now minus the queued item's 'at' time is under 60 s.

**Could break.** Low: a deferred answer arrives up to a minute later.

**Without code.** 'Use the small model' lowers memory use.

### Key commands said without 'Ash' are ignored or misheard

medium | confirmed | size: small

- L31367 'Click Escape.'
- L31238 'Next.'
- L31375 'Click.'
- L31843
- L35702 'Right arrow.' (address 0.00)
- L35710 'All right, arrow.' to the model
- L35905 'Right at all.' to the model
- L34888 'Right out of...'

**Cause.** src/daemon/nlu/grammar.py _checks does not ask control.parse, so 'Right arrow.' and 'Click Escape.' score 0.0 when no exchange is open (src/senses/address.py, grammar hook), although control.parse understands them. The other lines are plain mishearings.

**Fix.** src/daemon/nlu/grammar.py _checks: add control._PRESS, control._BARE_KEY and control._FULLSCREEN only, not all of control.parse. For the mishearings use the existing teach phrase rather than code.

**Could break.** control.parse as a whole also takes 'copy that' and 'save it' (tested), so adding all of it would let overheard speech press keys. 'Next.' alone is left out of the grammar on purpose.

**Without code.** Say 'Ash, right arrow'. Teach the mishearings once: 'I said right arrow, not right at all' and 'I said right arrow, not all right arrow'.

### ASH offers to take a note in the middle of a show, then fails to handle the answer

medium | confirmed | size: small

- L31272/L31278/L31295
- L33315/L33319 (57.1 s)
- L34304 offer on Stremio, L34308 'Still watching the office.' went to the model (58.3 s)
- L35619 offer, L35623 'Yes, I like Miraculous Ladybug.' got 'Go ahead -- say "remember that" and what'

**Cause.** src/daemon/vision/dwell.py ReadingNote.propose (about :349) exempts only ASH and chat sites, not video. Its hear() understands only yes or no. src/daemon/companion/availability.py:43 _VIDEO_APPS does not list Stremio.

**Fix.** dwell.py propose: return None when control._VIDEO_TITLE matches the process plus subject. Add 'stremio' and 'stremio-shell-ng' to availability.py:43. Separately, stop voice/groundcheck.py:67 splitting after 'Mr.' and similar.

**Could break.** No note offer on lecture videos either; 'take notes from this video' still works on request.

**Without code.** Answer 'no': it stays quiet for 90 minutes. Or say 'mute for an hour' before a film.

### Too many notifications are spoken, and phone messages come twice

medium | confirmed | size: small

- L34615
- L34927
- L34936
- L35258
- L35538
- L35798
- L35941
- L35948

**Cause.** src/daemon/runtime/rt_planning.py:178 _toast_step submits every new notification as a remark. toasts.line() removes duplicates only within one batch and by app plus sender, so WhatsApp and its Samsung Flow mirror both get through.

**Fix.** rt_planning.py _toast_step: speak only items whose app is in the existing toasts._MESSAGING or _MAIL lists (plus calendar). Leave the rest in the recent list for when he asks.

**Could break.** Phone-only alerts that arrive through Samsung Flow would no longer be spoken, only listed.

**Without code.** 'Mute for an hour', or switch notifications.enabled off.

### 'Nevermind.' needed saying twice, and scraps of speech went to the model

medium | corrected | size: one-liner

- L35206 'Nevermind.' (a second one was needed at L35219)
- L34940 'But...' to the model
- L35475 a line from the TV (address 0.75)
- L35637 'Why did so?'

**Cause.** src/daemon/runtime/rt_speech.py:369 decides that ASH has an open question by looking for '?' in the last 160 characters of what it said. ASH's last line ended with the quoted hint to say 'what can you do?', so that quoted question mark made 'Nevermind.' look like an answer. This is not the cause the analyst gave.

**Fix.** rt_speech.py:369: remove text inside quotation marks before looking for '?'.

**Could break.** Low. The TV line is not fixed by this.

**Without code.** Say 'stop'. Say 'mute for an hour' during films.

### ASH drops into its apology mode when nothing went badly wrong

medium | corrected | size: small

- L31083
- L31857
- L31900
- L33178/L33185
- L34182/L34188 a quick 'Nevermind.' brought 'Sorry -- that's been a mess'
- L34449/L34453 two replies to one line
- L32684

**Cause.** src/daemon/repair.py gives 'never mind' weight 1.0 unless the answer took 8 s or more, and counts two similar questions as a repeat (_same, 0.8). Three points in 5 minutes start the mode. The analysts blamed cancels for L31083 and L31857; those came from the 'not what I meant' line counted at 2.0 each.

**Fix.** src/daemon/repair.py hear(): use SLOW_WEIGHT (0.2) for any line that is only a cancel (_CANCEL), whatever the speed. In rt_speech.py _insult_request (:178) stay silent when repair mode was entered on the same line.

**Could break.** tests/tst_repair.py:53-57 asserts that three quick 'nevermind's do start the mode, so that test must change with the decision.

**Without code.** Say 'stop' instead of 'never mind'; it carries no weight in the count.

### 'Not the current ability.' was pasted into the previous question

medium | corrected | size: one-liner

- L32274
- L32286-L32287
- L32290
- L32293

**Cause.** src/daemon/nlu/front.py:44 _CORR reads 'not the X' as 'not (word), X' and takes X as the replacement, so what he ruled out was put in.

**Fix.** front.py:44: after 'not', forbid the/a/an/my/your/this/that/these/those.

**Could break.** Low. tests/tst_session1202.py:36-43 cover only the 'I meant' forms.

**Without code.** Say it positively: 'I meant new abilities'.

### 'Why did you say that?' is rewritten into a different question

medium | confirmed | size: one-liner

- L32541-L32549
- L35419 became 'Why did you say relationship graph before?' and was answered about Hadi's dad
- L31348 'What does that even help?' became a question about 'family'

**Cause.** src/daemon/nlu/turnstate.py resolve() replaces 'that' with the last topic, although here 'that' means ASH's own last answer.

**Fix.** Add why\s+did\s+you\s+(?:say|do)\s+(?:that|this|it) to turnstate._NOT_REFERENT.

**Could break.** Low. L31348 is a different wording and is not covered.

**Without code.** Ask just 'Why?'.

### 'List them.' got no answer

medium | confirmed | size: small

- L32559
- L32564
- L32568 (typed, 78.9 s)

**Cause.** src/daemon/runtime/rt_lines.py:829-842 _unclaimed_instruction stays silent for a spoken instruction whose object is only a pronoun.

**Fix.** rt_lines.py:829: do not stay silent for them/those/these within about 60 s of ASH's last answer.

**Could break.** Do not extend it to 'it' and 'that': TV and room lines would start getting answers. The line then goes to the model, so it is answered but slowly.

**Without code.** Name the thing: 'List the features'.

### 'Learn them from Google' opened the forget list

medium | corrected | size: small

- L32435
- L32444

**Cause.** The kept-notes handler (_kept_request) accepts the meaning 'tidy' at 0.6 and this line scores 0.728. The learning parser also reads the subject as the bare word 'them'.

**Fix.** In _kept_request skip 'tidy' when learnweb._LEAD matches the line. In the learn handler replace them/it with self._wmem().get('topic').

**Could break.** Low. With no topic in memory, ask what to learn.

**Without code.** Name it: 'Learn about the three laws of robotics from Google'.

### 'Use a smaller model.' was ignored just after ASH suggested it

medium | corrected | size: small

- L32941 'Use a smaller model.' (address 0.00)
- L32946
- L33137
- L33163

**Cause.** src/daemon/runtime/rt_device.py:233 _USE_SMALL does not allow 'a'. That alone is not enough: the grammar has no check for this command, so even 'Use the small model.' scores 0.0 when no exchange is open. _expected_phrase (rt_lines.py:254) looks only at ASH's very last line, which had already been replaced.

**Fix.** rt_device.py:233: allow (?:the|a). Add _USE_SMALL to nlu/grammar.py _checks. Have _expected_phrase remember phrases ASH told him to say for about 90 s instead of only its last line.

**Could break.** Low. The remembered phrase should be dropped once it has been used.

**Without code.** 'Switch to the small model' is recognised without the name; or type it.

### A misheard 'Ho.' became what 'it' refers to

medium | corrected | size: small

- L32968 'Ho.'
- L32995 'How can I connect it?' answered about 'Ho'

**Cause.** src/daemon/ambient.py:1938-1944 pushes the focus of every line onto the topic stack without checking how sure the recogniser was. src/daemon/nlu/front.py:420-427 then substitutes it. The analyst named _resolve_step, which was not involved.

**Fix.** ambient.py:1938: skip the push when self._heard_doubtful(ev). In rt_lines.py _unwrite_turn (:1304) also drop stack items newer than 'since' and the working-memory topic.

**Could break.** Low: an unsure but correct line will not become the topic.

**Without code.** Name the thing instead of saying 'it'.

### ASH spoke a 'Did you know?' tip after promising two minutes of quiet

medium | confirmed | size: one-liner

- L33247 'I'll stay quiet for two minutes.' (14:13:48)
- L33270 the tip (14:15:35)
- the quiet period ended only at 14:15:47

**Cause.** src/daemon/runtime/rt_planning.py:487-516 _tip_step never checks self.gate.muted and calls response_sink directly.

**Fix.** rt_planning.py:489: add 'or self.gate.muted' to the early return.

**Could break.** None seen; the tip comes at a later free moment.

**Without code.** Say 'no tips'.

### 'Ask me' was refused although questions were waiting

medium | confirmed | size: one-liner

- L33293
- L33297
- L33304
- L33375

**Cause.** src/daemon/memory/wondering.py:436 mood_fit gives 0 when the mood is -0.3 or lower. next_question (:2144-2180) then drops every question even when invited, while can_ask says yes, so ASH answers that it 'can't tell why' (rt_planning.py:1527).

**Fix.** wondering.py next_question: when invited, use f = 1.0 if fit() returns 0.

**Could break.** Low: only applies when he asked for a question.

**Without code.** There is no spoken override; try again later in the session.

### ASH asks questions and tells jokes while the microphone is off, so the answer is lost

medium | confirmed | size: small

- L33832
- L33864 a joke while the mic was off
- L33865 'Want me to remember that as a routine?'
- L33870 and L33873 'No.' (address 0.00) ignored after the mic came back
- L34278 nearly the same routine offered again

**Cause.** src/daemon/runtime/rt_memory.py:1135-1152 _wonder_env does not look at the microphone. Routine offers are keyed on the exact list of apps (src/daemon/agenda/routines.py:307), so a shorter list counts as a new question.

**Fix.** rt_memory.py _wonder_env: set free_moment False while a timed mic_off is waiting in self._timed_back. For the repeats, skip a routine whose apps are a subset of one already asked.

**Could break.** Checking the timer rather than the mic itself keeps offers working for someone who runs with the mic off and types. Questions marked urgent would still be asked.

**Without code.** Dismiss the offer in the console, or say 'Ash, no'. Use 'mute for 30 minutes' as well when you want silence.

### 'Wrong.' and 'You were wrong.' are not taken as a complaint about the answer

medium | confirmed | size: one-liner

- L34100 'You were wrong.' to the model
- L34140 'Wrong.' to the model (17.8 s)
- L34199 the same wrong favourite-colour answer came back

**Cause.** src/daemon/voice/honest.py:139: the dispute patterns cover 'that is wrong' and 'you are wrong' but not a bare 'Wrong.' or 'You were wrong.'.

**Fix.** honest.py:139 _DISPUTE_MORE: add bare 'wrong' and 'incorrect', and 'you were wrong'.

**Could break.** Low, because of that time limit. It does not delete the wrong lesson.

**Without code.** Say 'That is wrong.', then 'Forget what you learned about favorite color'.

### No recommendation for a show, a film or a meal, only a slow generic answer

medium | confirmed | size: small

- L34050 'Recommend me I show it to watch.' answered at L34071 after 125.6 s
- L35029 'What recipes do you know?' (89.9 s)
- L35871 'Ash, recommend me a meal to eat.' (72.1 s)
- L35817 misheard, no answer

**Cause.** src/daemon/runtime/rt_planning.py:882-915 _recommend_request acts only on the 'recommend_video' meaning and uses only what he is studying. Food is excluded on purpose at about :877.

**Fix.** _recommend_request: for show, film, series, meal or recipe wordings, offer the existing YouTube search at once ('I'd search YouTube for easy dinner recipes. Say yes and I'll open it.') through _recommend_pending.

**Could break.** Low: nothing opens without a yes. It is a search, not a real recommendation.

**Without code.** Say 'Search YouTube for easy dinner recipes'.

### 'Make a new skill' made nothing, and 'make a skill for ...' only saved a messy wish

medium | confirmed | size: small

- L34702 'Make a new scalar.' (misheard)
- L34714 'Ash, make a new skill.' (44.8 s) claimed it would create one called 'Drawing'
- L34746 saved as 'the uploading music, Ash'
- L34761
- L34779

**Cause.** src/daemon/memory/wishes.py _WISH[1] needs 'to/for/that' after 'skill', so the bare request goes to the model. capture() keeps a trailing ', Ash'. No reply mentions that ASH can be taught (src/daemon/learn/skills.py:219 ASK_STEPS).

**Fix.** In rt_learning.py _skill_request (:287) answer a bare 'make/create a new skill' with 'Tell me: let me teach you how to <name>, then the steps.' In wishes.capture strip a trailing 'Ash' with nlu/chooser.clean, and add the teaching phrase to the wish reply.

**Could break.** clean() also lower-cases, so use it only to find the trailing name. Skills cannot upload or download anything: skills.py refuses steps that touch those words.

**Without code.** Say 'Let me teach you how to ...' and give the steps. 'Forget wishes 7, 8 and 9' clears the messy entries (it parses).

### 'Thank you, Ash' was taken as yes to a question from 86 minutes earlier

medium | corrected | size: one-liner

- L34995 'Thank you, Ash.' after 'Next one.' got 'Still curious: you often start a session by opening Discord...'

**Cause.** src/daemon/companion/social.py:72 _ACCEPT counts 'thanks' as acceptance. src/daemon/companion/asks.py:48 keeps a 'permission' question open for 8 hours, and hear() (:343) accepts it on that verdict.

**Fix.** asks.py:343: for a permission question replace verdict == 'accepted' with yesno.is_yes(t), keeping _GO.

**Could break.** Low. social.classify_reply stays unchanged, since tests/tst_social.py expects 'thanks' to be positive feedback.

**Without code.** Answer such questions right away with 'not now' or 'no thanks'; that closes them.

### 'Welcome back' and a complaint were spoken while he was talking to ASH

medium | confirmed | size: small

- L34883 'Welcome back. You were away about 20 minutes. 7 notifications...' straight after it answered 'Right arrow.'; he talked over it (L34884)
- L35889 the 'when should I use it' question, right after the meal answer

**Cause.** src/daemon/vision/dwell.py:129-150 and src/daemon/runtime/route_tuner.py:800 offer_ask look only at keyboard and mouse idle time, so someone giving voice commands during a film looks absent.

**Fix.** In both callers pass min(idle_s, now - self._last_user_at) instead of idle_s.

**Could break.** Overheard room talk may also count as activity, which only delays such remarks.

**Without code.** Say 'skip' to the question (it worked at 14:40:21), or 'mute for an hour' during a film.

### The disk warning gave no help, and 'Why?' got an untrue reason

medium | confirmed | size: small

- L35751 'Your disk is filling up fast: at this rate it will be full in under two hours.'
- L35756 'Why?' got L35757 'You asked me to tell you when that happened.'

**Cause.** src/daemon/runtime/rt_planning.py:122 records every watcher message as a watch he set, with the fallback text 'that happened'. src/daemon/selfaware/explain.py:311 then says 'You asked me to tell you when ...'.

**Fix.** rt_planning.py:122-124: for the disk line set _last_why to a kind whose explanation is w.disk_advice(now), and append that advice to the warning.

**Could break.** The spoken warning gets longer; put the advice only in the 'Why?' answer if that is a nuisance.

**Without code.** Ask 'How do I free up space?' or 'What is using my disk?' at any time, or 'What do you recommend?' within three hours of the warning. All three match.

### "What do you know about the laws of robotics?" was a dead end

low | confirmed | size: small

- 12-26 L32428 -> "You haven't told me anything about the laws of robotics."

**Cause.** notes.py ~355-366 (recall) treats "what do you know about X" like "what did I tell you about X" and stops there.

**Fix.** In notes.recall, for the "know about" wording only, check what was learned (knowabout.gather) and otherwise offer to look it up.

**Could break.** "What did I tell you about X" must keep the present reply.

**Without code.** Say "learn about the three laws of robotics", then ask again.

### "How do your concepts connect together?" got the how-to-teach-me text

low | confirmed | size: small

- 12-26 L32407 "How do your concept with memory work?" -> a description of the memory (acceptable)
- 12-26 L32418 "How do your concepts connect together?" -> "Say “from Google, learn how to <something>”..."; the owner said "Stop." at L32425

**Cause.** capabilities.match takes any line about concepts as the "teach" ability, and _capability_request (routes.py:161) runs before _selfmodel_request (routes.py:196), which holds the text about how concepts are linked (selfmodel.py:75).

**Fix.** Have _capability_request step aside for "how do your concepts connect/link/relate", and add that wording to selfmodel._HOWQ (selfmodel.py ~107).

**Could break.** "How do I teach you concepts" must keep the teach text.

**Without code.** Ask "what is a concept in your memory?" or "show me your concept graph".

### Wikipedia answers stop at a middle initial

low | confirmed | size: one-liner

- 12-26 L32811, L32815 "along with Robert A. (Wikipedia)"
- 12-26 L34410, L34421 "related to Lyndon B. (Wikipedia)"

**Cause.** facts._tidy (src/daemon/agenda/facts.py:122-132) ends a sentence at any full stop followed by a capital letter.

**Fix.** facts.py _tidy: add (?<!\b[A-Z]\.) to the split pattern.

**Could break.** A sentence that really ends in a single capital ("Vitamin C. It is good.") is joined to the next one.

**Without code.** Nothing needed; ask for more if the answer sounds cut.

### "What can you do with my calendar?" got the general overview

low | confirmed | size: one-liner

- 12-26 L33100 -> the general overview text

**Cause.** honest.with_subject (honest.py:258-284) keeps the first of equal matches, and the 'overview' entry comes first.

**Fix.** honest.py ~270: skip the 'overview' entry when any other entry matches.

**Could break.** Very low.

**Without code.** Ask for the calendar directly. Note the log also shows "Calendar feed failed: ValueError", so it may not load at all.

### Pointless "what is X to you?" questions, with the answer stored clumsily

low | confirmed | size: small

- 12-26 L33124, L33375, L33379 -> "Got it -- google is This is the website, Google."
- 12-28 L34620 "I keep getting things about favorite color wrong. In a few words, what is favorite color to you?" -> L34624 "Got it -- favorite color is your favorite color is blue."

**Cause.** missdrive.py:174 asks about any topic of repeated misses, including source names such as "google". wondering.py:1783-1792 strips a leading "is/means" but not "this is" or "my <subject> is".

**Fix.** missdrive.py: skip topics in the existing learnweb._SOURCE_WORDS and topics starting with "favorite". wondering.py ~1783: also strip "this is", "it's" and "my <subject> is".

**Could break.** Low; a few useful questions about favourites are no longer asked.

**Without code.** Say "forget google" to drop that definition (not run by me), and answer such questions with just the value, for example "blue".

### A request for the list of missed lines was read as "what are my rules"

low | confirmed | size: small

- 12-26 L34258 asked -> L34266 the owner's rules

**Cause.** rt_planning.py:1001-1024 accepts the meaning label "my_rules", and there is no closer label for ASH's list of lines it could not route.

**Fix.** Add a small branch before the rules one that reads out the newest rt.unrouted.rows.

**Could break.** The new wording must not take over "what are your rules".

**Without code.** Say "what have you not understood", which ASH maps to its list of proposals.

### "What do you know about me?" read out how-to notes

low | confirmed | size: small

- 12-26 L34398

**Cause.** _about_me (rt_memory.py:1078-1087) adds notes.everything(), which is every kept note.

**Fix.** In _about_me pass on only notes whose text contains I/my/me, instead of notes.everything().

**Could break.** A personal fact worded without I/my is left out of this answer; it stays in the notes.

**Without code.** Ask "Who am I?" for the facts, and forget the shortcut notes if they are not wanted.

### "No, that's not what I meant" was saved as a question for later

low | corrected | size: one-liner

- 12-22 L31133 "no, that's not what I meant" -> L31149 "Nope, that's not what you meant." (memory was 98% full)

**Cause.** The busy-machine path in rt_device.py ~311-336 defers any line of four or more words and does not check whether it is a correction.

**Fix.** rt_device.py ~311: do not defer when comprehend.read(text).act == "correction".

**Could break.** Very low; the correction is handled at once even when memory is short.

**Without code.** Say "use the smaller model" when memory is nearly full, so fewer questions are put off.

### Long answers had to be stopped four times

low | refuted | size: one-liner

- 12-26 L32258, L32425, L32444, L32549

**Cause.** Not a separate fault. Each "Stop" followed an answer on the wrong subject: the abilities list, the how-to-teach-me text, a lesson clean-up list, and a changelog after "Why did you say that?".

**Fix.** None of its own; fix the denied-ability, concepts and "why did you say that" items.

**Could break.** None.

**Without code.** Say "keep it short" once, or "short version" after a long answer.

### 'Switch to this Stremio' went to the model

low | confirmed | size: one-liner

- L31387 'Switch to this Stremio.' to the model
- L31506 'Switch the boot, Stremio.' (misheard) to the model

**Cause.** src/daemon/devices/desktop.py:74 _SWITCH strips only 'the' and 'my', so the app name becomes 'this Stremio'. _app (:398) then refuses names that start with 'this'.

**Fix.** desktop.py:74: allow (?:the|my|this|that)\s+ before the name.

**Could break.** 'Switch to this app' would look for an app named 'app'. The second line is a mishearing and stays unfixed.

**Without code.** Say 'Switch to Stremio'.

### Notifications are read out as a bare app name or a cryptic relay

low | confirmed | size: one-liner

- L31180 'WhatsApp.'
- L32106 'Samsung Flow: khalid_iqnaibi: Linda Iqnaibi.'
- L32361 'WhatsApp.'

**Cause.** src/daemon/toasts.py: _one returns the app name alone when the notification has no readable text, and line() only adds a full stop.

**Fix.** toasts.py line(): when an item has no body, say 'You have a WhatsApp notification.' or return '' and have _toast_step skip empty lines.

**Could break.** Do not add Samsung Flow to the messaging list: it also relays photos and weather, which would then be announced as messages.

**Without code.** The notifications.enabled setting turns spoken notifications off.

### Small talk such as 'Adios!' and 'No, thank you, Ash.' goes to the model or gets 'Sorry?'

low | confirmed | size: one-liner

- L31643 'Adios!' got 'Sorry?'
- L31660/L31680 'So.' (33 s)
- L31918/L31933 'No, thank you, Ash.' (37 s)
- L32092 'Ahem! Ahem!'

**Cause.** src/daemon/voice/courtesy.py: _norm does not remove a trailing 'Ash', and _BYE has no 'adios' or 'ciao'.

**Fix.** courtesy.py: strip a trailing 'ash' in _norm, as nlu/chooser.clean already does, and add adios and ciao to _BYE.

**Could break.** Low. 'So.' and 'Ahem' are better left alone than answered.

**Without code.** Say 'No thank you' or 'Bye' without the name.

### 'New.' retired a joke that had not just been told

low | confirmed | size: one-liner

- L32531
- L32533
- L32536

**Cause.** src/daemon/companion/fun.py:199-201: the 'I have heard that one' meaning is checked without requiring that a joke was just told.

**Fix.** fun.py:199: add 'last_was_joke and' to the condition.

**Could break.** Low: the plain wording rule still works later than that.

**Without code.** None needed.

### Plain mishearings

low | unproven | size: one-liner

- L32219
- L32335
- L32462
- L32531
- L32593/L32612 'Hark Azimov'

**Cause.** Inferred: the speech recogniser itself. The more careful second pass (src/senses/mic.py _second_pass) needs the small.en model, which is not on this disk (L32310).

**Fix.** No code change without a new model file. Use the existing correction memory (src/daemon/voice/misheard.py).

**Could break.** A taught pair changes every later line that contains the heard words, so teach only odd ones.

**Without code.** Teach repeat offenders once, such as 'I said Isaac Asimov, not Hark Azimov'.

### A line said during a slow answer still ran after 'Nevermind'

low | confirmed | size: small

- L34154 'Favorite one.' (16:29:31)
- 'Nevermind.' at 16:29:41
- L34166 'Favorite one.' sent to the model at 16:29:43, needing a second 'Nevermind.'

**Cause.** src/daemon/runtime/rt_lines.py _lane_step takes only immediate commands out of the queue while the model is thinking. cancel_thinking (rt_speech.py:981) ends the current answer but leaves older lines in self._queue. _overtaken (:1264) skips old lines only when they were addressed at 0.60 or more.

**Fix.** rt_speech.py cancel_thinking: under self._qlock, remove queued user lines, which are all older than the cancel.

**Could break.** A command spoken just before 'never mind' is dropped too, which is usually what is meant.

**Without code.** Say 'stop' once more when the queued line starts.

### 'Try it.' ran the test of learned lessons instead of the last suggestion

low | confirmed | size: one-liner

- L35413 'Try it.' got 'I can't run them for real without opening a browser...' plus a list of video lessons

**Cause.** src/daemon/learn/learnweb.py _TEST accepts 'try it' with no context, and src/daemon/runtime/rt_learning.py _learn_request answers whenever any lesson exists (asks_test(text) and st.items).

**Fix.** rt_learning.py, the asks_test line: for 'it/them/these/those' also require that learning was the last thing discussed (self._last_lesson or self._learn_last within 180 s).

**Could break.** Low: 'test your lessons' and 'test what you learned' still work at any time.

**Without code.** Say what to try: 'Look up Isaac Asimov on Wikipedia'.

### 'Downloading our YouTube videos.' was answered as a 'who is' question

low | confirmed | size: small

- L34770 answered with two saved notes about 'our YouTube video'

**Cause.** src/daemon/runtime/rt_memory.py _who_request (:991): when no question wording is found, it asks a learned chooser whether the line is a who-question and then takes any capitalised word as the subject.

**Fix.** rt_memory.py _who_request: use the chooser branch only if the line has a question mark or starts with a question or 'tell me' word.

**Could break.** A loosely worded question with no question word would go to the model instead.

**Without code.** Say the whole request in one line, such as 'Make a skill for downloading a YouTube video'.

### 'What's up, Ash?' got only a question back, 12 seconds later

low | confirmed | size: one-liner

- L34571 'What's up, Ash?' answered by L34573 'How are you holding up today?'

**Cause.** src/daemon/voice/rituals.py:32 _HELLO has no 'what's up', so _free_moment_request (rt_planning.py:1479) takes it as an invitation.

**Fix.** rituals.py:32: add 'what's up' and 'sup' to _HELLO.

**Could break.** None seen.

**Without code.** Say 'Hello Ash'.

### A misheard request for the model list got the machine's numbers, and 'Why?' was then blocked

low | corrected | size: one-liner

- L31011/L31027 'Let me the models on this machine.'
- L31032
- L31033 'Why?'

**Cause.** The numbers came from a tool on the model path, not from a rule, so the analyst's idea of charging the turn before would have changed nothing. The lasting harm was that 'Why?' and the next line counted as a correction of _explain_request (routes.jsonl row 203), blocking it for 30 minutes.

**Fix.** src/daemon/runtime/route_tuner.py note_followup: never charge _explain_request. An unhappy line after an explanation is about the answer being explained.

**Could break.** None seen.

**Without code.** Ask 'What models do you have?'. A restart clears a blocked 'Why?'.

## Part 2. Read once, not double-checked

### "Use the smaller model" picked a slow one, and answers took 1 to 3 minutes

high | cause read in code | already fixed: no

- 12-26 09:47 L32247: heard 'Use the smaller model.' -> "Switched to qwen3:4b. It loads on the next question that needs it."
- 12-26 09:48 L32261: heard 'Recommend me new abilities to add to Ash.' -> 198.0 s (L32279)
- 12-26 10:05 L32500: 'Learn from Google what are the three laws of robotics.' -> 63.6 s (L32514)
- 12-26 10:09 L32568: 'list them ash' -> 78.9 s (L32582)
- 12-26 10:11 L32595: misheard praise -> 78.5 s (L32608)

**Cause.** Two causes. (1) src/daemon/runtime/rt_device.py:246-254 _small_model returns the LARGEST model at or under 4.5B and does not skip reasoning models, so it picks qwen3:4b over qwen2.5:3b. (2) tools/LLM.py:73-78: when Ollama is not running, ASH starts 'ollama serve' without the owner's model folder. This run did that (L32212). The Ollama app's log uses D:\models, which holds qwen2.5:3b; the default folder ASH gets holds only mistral 7B and qwen3:4b. The reasoning fallback (tools/LLM.py:432-468) then has only mistral to switch to. The log does not name the model that answered, so that last step is inferred.

**Fix.** In _small_model, skip names where the existing is_reasoning_model (tools/LLM.py:190) is true. In ensure_ollama's _spawn, pass env with OLLAMA_MODELS read from %LOCALAPPDATA%\Ollama\server*.log, using the pattern offline/build_usb.ps1:277 and offline/install_offline.ps1:229 already use.

**Without code.** Start the Ollama app before ASH, then choose qwen2.5:3b as the Model in ASH's console settings. Or set the Windows user variable OLLAMA_MODELS to D:\models once. Avoid "use the smaller model" for now.

### When ASH starts Ollama itself, Ollama looks in the wrong model folder, so the fast 3B model is missing and a 7B model answers about five times slower

high | cause reproduced | already fixed: no: tools/LLM.py is unchanged between 4b53e37 and HEAD a3adcd7

- 12-22 08:41 L30993-30994: (start) -> "Ollama was not running -- started it (ollama serve, low priority, no window)." then "qwen3:4b only thinks out loud here, so I'm answering with mistral:latest now."
- 12-22 08:42 L31005-31007: heard "Use the smaller model." -> "I don't see a smaller model installed -- pull one with Ollama first." (qwen2.5:3b is on disk in D:\models)
- 12-26 09:46 L32212: (start) -> "Ollama was not running -- started it"
- 12-28 09:39 L34568: (start) -> "Ollama was not running -- started it"
- All four runs: 37 finished model turns, about 54 minutes of waiting. Median per run 76 s, 79 s, 84 s, 81 s; worst 134 s, 198 s, 200 s, 186 s. 34 of 71 model turns were cancelled by the owner. Runs up to 12-16 had medians of 11-25 s.

**Cause.** tools/LLM.py:73-78 (ensure_ollama -> _spawn) runs `ollama serve` with whatever environment ASH has, and nothing sets OLLAMA_MODELS. It therefore uses C:\Users\pc\.ollama\models, which holds only mistral:latest (4.4 GB) and qwen3:4b. The Ollama app's own logs up to 12-16 show OLLAMA_MODELS:D:\models, where qwen2.5:3b (1.9 GB) lives. mistral does not fit the 4 GB GTX 1630, so most of it runs on 3 CPU threads. With the D: list of models, the start-up code picks qwen2.5:3b by itself (checked with a faked transport); with the C: list it picks mistral. The size of the speed-up is taken from earlier runs, not measured now.

**Fix.** No code needed: add OLLAMA_MODELS=D:\models to the existing .env. tools/LLM.py loads .env and the server it spawns inherits it. The existing _switch_from_reasoning (tools/LLM.py:432) then chooses qwen2.5:3b at start. Setting llm.model in daemon.json and OLLAMA_MODEL in .env to qwen2.5:3b also skips the swap. A code version would be to pass the same variable in _spawn. Not tested on the live machine.

**Without code.** Quit the Ollama that is running, add the line OLLAMA_MODELS=D:\models to .env, and restart ASH. Or start the Ollama app before ASH, since it already knew that folder. Then type "switch to qwen2.5:3b".

### "Use the smaller model" picks a model ASH itself refuses to use, so the next answer takes twice as long and ASH silently goes back to the big one

high | cause reproduced | already fixed: no: _small_model is the same in HEAD

- 12-22 09:01 L31178: heard "Ash, Switch to the smaller model." -> "Switched to qwen3:4b. It loads on the next question that needs it."; next model answer L31268 took 123.1 s
- 12-26 09:47 L32246-32247: heard "Use the smaller model." -> "Switched to qwen3:4b..."; next answer L32279 took 198.0 s
- 12-26 13:54 L32953-32954: heard "Use the smaller model." -> "Switched to qwen3:4b..."; next answer L33029 took 173.2 s
- 12-26 14:09 L33193: heard "Use the small model." -> "Switched to qwen3:4b..."; next answer L33237 took 199.6 s
- 12-28 09:40 L34576-34577: heard "Use the smaller model." -> "Switched to qwen3:4b..."; next answer L34609 took 186.2 s

**Cause.** src/daemon/runtime/rt_device.py:246-253 (_small_model) returns the largest installed model of 4.5B or less and never checks whether it is a reasoning model, so it returns qwen3:4b even when qwen2.5:3b is installed. The first question then calls qwen3:4b, throws its thinking away and calls mistral (tools/LLM.py:432 _switch_from_reasoning). The swap is announced only once ever, because told_before (tools/LLM.py:168) remembers it in state/llm_notices.json. _big_model_hint (rt_device.py:255) also recommends the same wrong model (12-26 14:07 L33118). Persistence: the choice is saved as llm.model = qwen3:4b in daemon.json and reapplied at each start, but warm() (tools/LLM.py:556) swaps it away again, so the owner has to repeat it every run and it never helps.

**Fix.** In _small_model and _big_model_hint, skip names for which the existing is_reasoning_model (tools/LLM.py:190) is true. When a model the owner has just chosen is swapped, say so through the existing pop_notice (tools/LLM.py:467) even if told_before is already set.

**Without code.** Stop saying "use the smaller model". After SYS-1 is done, type "switch to qwen2.5:3b" (this wording matches; "Switch to qwen 2.5" with a space does not).

### While ASH plans a task or lists suggestions it goes silent and stops listening for minutes, and "stop" cannot reach it

high | cause read in code | already fixed: no: rt_compose.py changed in a3adcd7 but _compose_llm is still called outside _thinking

- 12-26 15:49 L33936: heard "Recommend features to add to Ash." -> answered at 15:53:15 (L33948-33951), 238 s later. The log is empty from 15:49:17 to 15:53:00 (L33936 to L33937): no "still working" line and no speech transcribed
- 12-22 08:57 L31158: heard "Ash, the download in the terminal finish." -> not handed to the model until 08:59:55 (L31162), 161 s later
- 12-22 08:57 L31161: heard "Ash, Switch to the smaller model." -> done 09:01:07 (L31178), 205 s later, stuck behind the line above

**Cause.** The "still working" line, the cancel command and the second listening thread all depend on self._thinking, which is raised in only one place, src/daemon/ambient.py:2142. The suggestion handler (src/daemon/runtime/rt_suggest.py:121 through _compose_llm, rt_compose.py:56) and the task planner (rt_compose.py:95 onward) call the same slow model from a rule, before that point. _lane_step returns at once when _thinking is 0 (rt_lines.py:1209). For the suggestion turn the code path and the log agree. For the download line, the planner gate does return True when tested with the local sentence encoder, but no log line names the planner, so that cause is inferred.

**Fix.** Wrap the callable that _compose_llm returns so it does what ambient.py:2139-2159 already does: raise _thinking, set _think_started and _respond_thread, and lower them in a finally block. The existing "Still working on it", "never mind" and fast lane then work for planning and suggestions too.

**Without code.** Avoid "recommend features..." and "when X finishes..." requests until SYS-1 is fixed, or expect a wait of several minutes.

### ASH says "Nothing on your calendar" when it could not read the calendar at all

high | cause reproduced | already fixed: no: calendar_ics.py is unchanged since the runs

- 12-26 14:04 L33041: "Calendar feed failed: ValueError", then L33049 heard "What's on my calendar?" -> L33053 "Nothing on your calendar today."
- "Calendar feed failed: ValueError" 17 times, never told to the owner: 6 in the afternoon run of 12-26 (L33041, L33314, L33734, L33858, L33969, L34277) and 11 on 12-28 (L34566 to L35932)

**Cause.** The saved link is a Google Calendar "?cid=" address, which is a web page for people, not a calendar file. src/daemon/agenda/calendar_ics.py:273 raises ValueError("not a calendar") because the text has no BEGIN:VCALENDAR, and :279 logs only the error's type. hear() (:324-338) then says "Nothing on your calendar" without checking that any source loaded. Reproduced with a faked web page: same reply, while status() reported sources 0, errors 1. The real link was not fetched. src/ui/settings.py also accepts such a page link, and it accepts webcal:// links, which the fetcher cannot open ("unknown url type: webcal").

**Fix.** In hear() and briefing_part(), use the numbers status() already returns: if a calendar is set but sources is 0, say it could not be read and that the link must be the .ics one. Log the error text, not just its type. In settings.parse, refuse links containing "?cid=" and turn webcal:// into https://.

**Without code.** In Google Calendar on the web open Settings, choose the calendar, go to "Integrate calendar" and copy "Secret address in iCal format" (it ends in /basic.ics). Paste it into calendar.urls in ASH's console and treat it like a password. Or export an .ics file and put its path in calendar.files.

### Said the calendar was empty when it had never managed to read it

high | cause reproduced | already fixed: no (git diff 113e25d..HEAD shows no change under src/daemon/agenda)

- 12-26 14:04 L33050: heard "What's on my calendar?" -> reply "Nothing on your calendar today."
- 12-26 L33041, L33314, L33734, L33858, L33969, L34277: log line "Calendar feed failed: ValueError" on every fetch, never told to the owner

**Cause.** daemon.json calendar.urls holds the calendar.google.com/calendar/u/0?cid=... web share link, which returns an HTML page, not a calendar feed. src/daemon/agenda/calendar_ics.py:269-280 `_get` raises ValueError("not a calendar") and only counts and logs it. `hear` (:324-341) then finds no events and says "Nothing on your calendar" without checking whether any source ever loaded. Reproduced with a feed that returns HTML: sources 0, errors 1, same reply.

**Fix.** In `Calendar.hear`, when `self._texts` is empty and `stats["errors"]` > 0 (both already returned by `Calendar.status()`), say the link could not be read and point to calendar.files / calendar.urls, reusing the NOT_SET_UP wording. Never say "Nothing" with 0 sources.

**Without code.** In the console settings, replace calendar.urls with Google Calendar's "Secret address in iCal format" (it ends in .ics), or export the calendar and put the .ics file in calendar.files. Then ask "What's on my calendar?".

### Ordinary calendar questions missed the calendar handler and went to the slow model

high | cause reproduced | already fixed: no

- 12-26 13:55 L33013: heard "How to connect a calendar?" -> model, 173.2 s
- 12-26 14:05 L33075: heard "What events do I have today on my calendar?" -> model, 90.1 s
- 12-26 14:07 L33107: heard "Read my calendar." -> model, 48.9 s

**Cause.** src/daemon/agenda/calendar_ics.py:317-319 `_ASK` accepts only a few wordings, and `hear` returns None for the rest. The route was picked by meaning and then declined. Reproduced: `hear` returns None for all three lines and even for the route's own example lines "what events are coming up", "am I free on friday" and "when is my next appointment".

**Fix.** When `_calendar_request` was picked by meaning, answer with the existing `events_on` / `describe` for today or tomorrow instead of returning None. For "how do I connect / set up a calendar", return the existing `Calendar.NOT_SET_UP` text.

**Without code.** Use the exact wording "What's on my calendar today?" or "What's on my calendar tomorrow?".

### "Use the small model" picks a model ASH refuses to use, so it swaps straight back to the big one and advises the same step again

high | cause reproduced | already fixed: no

- 12-26 13:54 L32954: heard "Use the smaller model." -> "Switched to qwen3:4b..."; the next model turn took 173.2 s (L33029)
- 12-26 14:07 L33118: -> "mistral:latest is a big model for this machine -- say “use the small model” to switch to qwen3:4b."
- 12-26 14:09 L33193: heard "Use the small model." -> switched to qwen3:4b again; the next model turn took 199.6 s (L33237)

**Cause.** src/daemon/runtime/rt_device.py:246-253 `_small_model` returns the largest model of 4.5B or less, which is qwen3:4b. tools/LLM.py:190 classes that as a reasoning model, and tools/LLM.py:410-411, :432-463 and :562-566 replace it with a non-reasoning one, in this run mistral. Reproduced: with mistral, qwen3:4b, qwen2.5:3b and deepseek-r1:1.5b listed, `_small_model` gives qwen3:4b. Inferred: the running Ollama serves the default folder, where qwen2.5:3b is missing, although it exists in D:\models. Also inferred: the 173 s and 200 s turns include the failed qwen3 attempt.

**Fix.** Filter `_small_model` with the existing `tools.LLM.is_reasoning_model`, so it offers qwen2.5:3b and offers nothing if no suitable model is served. Set llm.model and OLLAMA_MODEL to qwen2.5:3b, which is already downloaded in D:\models. The existing llm.light_model setting can take small talk.

**Without code.** Start Ollama with OLLAMA_MODELS=D:\models, then type "use qwen2.5:3b" or choose it under Model in the console settings. Do not use "use the small model" until this is fixed.

### An old "mute for 30 minutes" timer turned the microphone back on after the owner had changed it by hand

high | cause read in code | already fixed: no

- 12-26 15:35 L33854: heard "Mute mic for 30 minutes." -> "Microphone off. I'll turn it back on in 30 minutes."
- 12-26 15:47 L33867: owner turned the mic on; it was off again about 15:53
- 12-26 16:05 L33967/L33968: "Timed mic_off is over: back on" -> microphone capture started again

**Cause.** The timer is stored in `_timed_back` at src/daemon/runtime/rt_speech.py:928 and cleared only when it runs out (rt_answers.py:62-65). Neither the "mic on" command (rt_speech.py about :854) nor `set_sensor` (rt_device.py:95-120) removes it. That the second switch-off at 15:53 was made by hand in the console is inferred from the window log.

**Fix.** In `set_sensor` and the mic_on branch, drop the matching entry: `self._timed_back = [x for x in self._timed_back if x[1] != name]`, the same expression already used at rt_speech.py:928.

**Without code.** If you switch the mic by hand after a timed mute, check it again when the original time is up. Say "mute mic" with no time to keep it off.

### Nearly every line that reached the language model took 40 to 200 seconds, and the owner cancelled about ten of them

high | cause read in code | already fixed: no

- 12-26 L33029: 173.2 s ("How to connect a calendar?")
- 12-26 L33091: 90.1 s; L33121: 48.9 s (calendar questions)
- 12-26 L33237: 199.6 s (feature question)
- 12-26 L33333: 57.1 s; L33353: 46.0 s; L33373: 45.7 s (small talk about a show)
- 12-26 L33806: 86.6 s; L33826: 84.4 s (room talk)
- 12-26 L34070: 125.6 s; L34219: 105.3 s; L34253: 37.9 s; L34322: 58.3 s
- 12-26 L32989, L33156, L33182, L33898, L33925, L34042, L34118, L34163, L34185, L34358: cancelled after 5 to 18 s

**Cause.** Almost all the time is "narrate", the text generation itself: mistral on a machine at 86-93% memory with a browser and editor open. The setting asks for qwen3:4b, which tools/LLM.py:432-463 replaces with mistral (see finding 07). Most of these lines should not have reached the model at all (findings 04, 11, 21, 22, 25).

**Fix.** Run qwen2.5:3b, which is already on disk, and fix the routing gaps above. Set the existing llm.light_model for small talk. The "Still working on it" line should offer the model switch only if it will work.

**Without code.** Start Ollama on D:\models, choose qwen2.5:3b, and close heavy browser tabs before a long question.

### ASH started Ollama on the wrong model folder, so a 7B model answered every open question at 33 to 134 seconds each

high | cause read in code | already fixed: no. 1c70f9a only caps the model timeout at 95%+ memory. ASH also spawned the server itself in R2 (L32212) and R4 (L34568).

- 12-22 08:41 L30993/L30995: (startup) -> "Ollama was not running -- started it" then "qwen3:4b only thinks out loud here, so I'm answering with mistral:latest now."
- 12-22 08:47 L31104: model turn 86.3 s (cancelled)
- 12-22 08:51 L31147: model turn 95.0 s
- 12-22 09:01 L31176: model turn 70.4 s
- 12-22 09:15 L31268: heard "Again." -> model turn 123.1 s
- 12-22 09:18 L31292: model turn 67.7 s
- 12-22 09:49 L31452: model turn 49.1 s
- 12-22 10:02 L31606: heard "Ash, what do you like?" -> 133.8 s
- 12-22 10:04 L31629: model turn 107.7 s
- 12-22 10:05 L31678: heard "So." -> 33.1 s
- 12-22 10:08 L31723: model turn 99.7 s
- 12-22 10:11 L31748: model turn 72.6 s
- 12-22 10:20 L31898: model turn 80.2 s
- 12-22 10:33 L31931: heard "No, thank you, Ash." -> 37.1 s
- 6 model answers were cancelled with "Nevermind.": L31101, L31407, L31520, L31699, L31871, L32081

**Cause.** tools/LLM.py:42-88 ensure_ollama(): _spawn (:73-78) runs `ollama serve` with no OLLAMA_MODELS, so the server reads ~/.ollama/models, which holds only mistral and qwen3:4b. The models the owner uses are in D:/models, including qwen2.5:3b (blobs checked on disk). qwen3:4b is a reasoning model, so _switch_from_reasoning (tools/LLM.py:432-464) falls back to mistral 7B. It would prefer qwen2.5 but cannot see it. High memory (77-98%) made it slower still; how much each contributed was not measured.

**Fix.** tools/LLM.py:205 already loads .env into the environment before the server is spawned, and the child inherits it: put OLLAMA_MODELS=D:\models in .env. Then set the existing llm.model in daemon.json and OLLAMA_MODEL in .env (line 14) to qwen2.5:3b. Optional code change: have ensure_ollama() log which models the started server reports, so a wrong folder shows at once.

**Without code.** Add OLLAMA_MODELS=D:\models and OLLAMA_MODEL="qwen2.5:3b" to .env, set llm.model to qwen2.5:3b in daemon.json and restart. Or start the Ollama tray app before ASH, since its logs show it uses D:\models.

### "Use the smaller model" says it switched, but the same slow 7B model keeps answering

high | cause read in code | already fixed: no

- 12-22 08:42 L31006: heard "Use the smaller model." -> "I don't see a smaller model installed -- pull one with Ollama first."
- 12-22 09:01 L31178: heard "Ash, Switch to the smaller model." -> "Switched to qwen3:4b. It loads on the next question that needs it." Every later model turn still took 33-134 s.
- Seen again in later runs at L32247, L32954, L33193, L34577

**Cause.** src/daemon/runtime/rt_device.py:246-253 _small_model() returns the LARGEST installed model of 4.5B or less by name, which is qwen3:4b, and never checks whether it is a reasoning model. tools/LLM.py:432-464 _switch_from_reasoning then swaps it back to mistral, and told_before (:168, :457) makes that swap silent after the first time. The 08:42 refusal was because only mistral was in that store until the qwen3:4b download finished at 08:55.

**Fix.** In _small_model(), drop names for which tools/LLM.is_reasoning_model is true. In the switch reply, name the model that will really answer (the result of _switch_from_reasoning), not the one asked for.

**Without code.** After fixing the model folder (R1_dec22-01), name the model: "use qwen2.5:3b", or pick it in the console settings. "The smaller model" would still choose qwen3:4b.

### Quick commands waited up to two minutes behind a model answer, then acted on whatever was in front

high | cause read in code | already fixed: no

- 12-22 09:15 L31270: heard "Click Right Arrow." -> "Pressed right." 113 s late
- 12-22 10:04 L31634: heard "Close this tab." (L31612) -> "Tab closed. The window now says 'Tools - Model Context Protocol - Opera'." 120 s late
- 12-22 10:11 L31750: heard "Fullscreen." (10:10:37 L31743) -> "Full screen." 63 s late
- 12-22 10:20 L31901: heard "Open up Samsung Flow." (10:19:55 L31895) -> "Opening Samsung Flow." 43 s late
- 12-22 10:03 L31613: heard "What does your Goldot Pie do?" (10:00:56 L31594) -> picked up 124 s later
- 12-22 09:01 L31178: heard "Ash, Switch to the smaller model." (08:57:41 L31161) -> 206 s late
- 12-22 09:46 L31415/L31417: "Switch to Stremio." and "Switch to Stremio Ash." both ran one after the other once the model was cancelled

**Cause.** src/daemon/runtime/rt_device.py:1222-1235 _is_immediate lets only voicectl commands, stop, short/brief and cancel into the fast lane. rt_lines.py:1205-1250 _lane_step runs only _speech_step and _voice_command. Key presses, media, open/switch and tab commands wait for the main loop, and nothing checks how old they are when they finally run.

**Fix.** In _is_immediate also accept lines that the existing parsers take by rule (devices/control.parse, desktop._OPEN/_SWITCH/_CLOSE, media._MUSIC), and call the existing _control_request/_desktop_request/_media_request from _lane_step. For a line older than about 20 s, ask first instead of pressing keys; "Close this tab" is the risky one.

**Without code.** Say "Nevermind" or "Stop" first; those cancel the model in under a second, and the queued command then runs.

### "Skip five seconds" did nothing: the self-tuner has blocked the seek command since 22 Dec

high | cause reproduced | already fixed: no

- 12-28 10:25 L34815: heard "Skip five seconds." -> model, "Ooh. Okay, hold on.", then the owner said "Nevermind." (L34830) and used "Right arrow." instead

**Cause.** The meaning router turned it into "skip ahead 5 seconds" (pl_seek 0.75), but state/routes_overlay.json holds a lasting veto for _control_request on "Click the second video.", "skip ahead 5 seconds" and "Click Windows and Up." (change c1797926580-0, 22 Dec 10:03). It came from the owner repeating the skip 7 s after the first one (signal "repeated"). route_tuner.py:605 vetoed blocks anything >= 0.85 similar. Measured with the local encoder: "skip ahead 10 seconds" 0.89, "Click the first video." 0.87 and "Click the third video." 0.87 are blocked too. Second problem in src/daemon/devices/player.py:67: action() needs a video name in the window title and presses 'l', a 10-second YouTube key, even in Stremio. control.parse("skip ahead 5 seconds", "") returned None; with title "Stremio" it gave key 'l', "Ahead 10 seconds.". That 'l' does nothing in Stremio is inferred.

**Fix.** Remove the _control_request list from "veto" in state/routes_overlay.json while ASH is off. In route_tuner._reaction (line 723) do not count repeats of a control or media action as corrections. In player.action, when the front process or title is Stremio, use the ('left',) / ('right',) keys that control already presses for "right arrow".

**Without code.** Say "Right arrow" or "Right arrow three times" (both parse today). "Next video" also works.

### "Use the smaller model" switches to a bigger model that thinks out loud

high | cause reproduced | already fixed: no

- 12-28 09:40 L34577: heard "Use the smaller model." -> "Switched to qwen3:4b. It loads on the next question that needs it."; the next model answer took 186.2 s (L34609)
- Also on 12-22 09:01, 12-26 09:47, 13:54 and 14:09: same request, same "Switched to qwen3:4b"

**Cause.** src/daemon/runtime/rt_device.py:246-253 _small_model sorts the installed models under 4.5B and returns small[-1], the LARGEST. With the four installed models (deepseek-r1:1.5b, qwen2.5:3b, qwen3:4b, mistral) it returned qwen3:4b, which tools/LLM.py:190 is_reasoning_model marks as a reasoning model. At a start, LLM.warm (tools/LLM.py:555-566) swaps qwen3:4b for qwen2.5:3b, so the request most likely replaced a loaded 3B model with a 4B one. LLM._call_ollama then has to fall back through _switch_from_reasoning (tools/LLM.py:432) and load again. That double load as the reason for the 186 s is inferred: Ollama's output is discarded, so no log proves it. The choice is saved as llm.model in daemon.json.

**Fix.** In _small_model, drop names where tools.LLM.is_reasoning_model(n) is true and take the smallest remaining one (qwen2.5:3b). In _model_switch_request, answer "I'm already on the small one" when it equals llm._ollama_model.

**Without code.** Do not say "use the smaller model". Set the language model to qwen2.5:3b on the settings page, or type "use qwen2.5:3b" (it matches; the spoken form "Qwen 2.5" does not).

### Every answer from the language model was slow

high | cause inferred | already fixed: no

- 12-28 09:44 L34609: 186.2 s
- 12-28 09:58 L34667: 97.6 s
- 12-28 10:09 L34728: 44.8 s
- 12-28 11:20 L35044: 89.9 s
- 12-28 11:22 L35083: 46.2 s, then cancelled
- 12-28 11:24 L35119: 129.3 s
- 12-28 12:10 L35339: 40.0 s
- 12-28 12:13 L35408: 57.4 s
- 12-28 14:39 L35886: 72.1 s
- 16 lines reached the model; 8 were cancelled with "Nevermind."

**Cause.** Nearly all the time is in the 'narrate' step (e.g. L34609 narrate 183.5 s of 186.2 s), a local model reading prompts of about 1,500-2,000 tokens (L34604: 1969) while memory was tight (90% at L34944). Two things made it worse: finding 03, and lines that a rule should have taken (findings 01, 02, 05, 07, 08, 14). The share of each is inferred.

**Fix.** Fix findings 01, 03, 05, 07, 08 and 14 first: they account for 11 of the 16 model calls. Then use the prompt size already logged by ash.brain.system2 to trim the briefing for short lines.

**Without code.** Choose qwen2.5:3b in settings, close Opera or VS Code (ASH named them as the biggest users at L34945), and say "stop" or "Nevermind" to drop a slow answer.

### The disk warning came late and gave no figures

high | cause read in code | already fixed: no

- 12-28 13:39 L35751: remark "Your disk is filling up fast: at this rate it will be full in under two hours."

**Cause.** src/daemon/agenda/watch.py:452-481 _disk_trend needs at least 5 hourly samples over 4 hours before it can warn, and never looks at how much is free. state/watches.json shows free space falling from about 35 GB at 09:39 to about 4 GB at 13:39; it recovered to 42 GB later. The figures ASH holds (free GB, GB per hour, biggest downloads) are in disk_advice() at watch.py:484 but are not in the warning. What filled the disk is not known from the log.

**Fix.** Add a plain floor to _disk_trend (warn at once under 15 GB free) and append the first two sentences of the existing disk_advice().

**Without code.** Ask "How do I free up space?"; it gives free space, the rate and the biggest downloads. ASH also takes "What do you recommend?" for 3 hours after a warning.

### The song suggestion was circular, "Yes" said "Done" without playing anything, and a later "why" was answered about it

medium | cause read in code | already fixed: no

- 12-26 09:52 L32296: 'Recommend me a song.' -> "I'd suggest Tyla, because you liked Tyla. Say yes and I'll do the first."
- 12-26 09:52 L32303: 'Yes.' -> "Done."
- 12-26 10:17 L32802: 'why', just after the failed Asimov lookups -> "Tyla: because you liked Tyla (I have only seen 1 thing you like, so take it lightly)..."

**Cause.** src/daemon/agenda/recsys.py:164-179 suggests the liked artist itself with "you liked {name}" as the reason. src/daemon/jarvis.py _do_candidate only opens a Spotify search and answers "Done.". src/daemon/jarvis.py:393-397 _rec_why checks only that some suggestion exists, not how old it is, so it took a "why" 25 minutes later.

**Fix.** Give _rec_why the 180 s limit the other follow-ups use (for example _learn_pending), so a later "why" reaches learnweb's or explain's answer. Have _do_candidate say what it did: "Opened Tyla in Spotify".

**Without code.** Say "less like this" to stop that kind of suggestion, and ask "why didn't you keep it?" in full rather than just "why".

### "Pause." was ignored twice while music was playing

medium | cause read in code | already fixed: no

- 12-26 09:58 L32349: heard 'Pause.' -> no reply, music kept playing
- 12-26 09:58 L32364: heard 'Pause.' -> no reply
- 12-26 09:58 L32367: 'Pause the music, Ash.' -> "Paused."

**Cause.** src/daemon/voice/speech.py:40 counts "pause" as a stop-talking word while ASH is speaking or up to 4 s after (stop_grace_s, rt_speech.py:946). rt_speech.py:955-960 then stops the voice and returns silently, so the music rule never sees it. Both times ASH had just spoken (L32346 "Give me a second.", L32361 "WhatsApp."). wants_stop('Pause.') is True while talking and False otherwise (run).

**Fix.** In _speech_step, when the word is "pause" and the now_playing sensor reports something playing, stop the voice and let the line continue to _media_request instead of returning.

**Without code.** Say "pause the music".

### "Click a new message" took 29 seconds and failed

medium | cause reproduced | already fixed: Not for this phrase: HEAD still parses 'a new message'. 113e25d, 6458543 and 3c08830 added a structured page model and page areas that may be faster; not timed.

- 12-26 09:59 L32388: heard 'Click a new message.' -> 29 s -> "I can't see “a new message” on the screen." (L32391)
- 12-26 09:59 L32396: 'Number of the screen.' -> 13 s -> "I see: 1 PRIVATE, 2 VPN, 3 Claude, 4 Aaqions to..."

**Cause.** The parser keeps the "a", and src/daemon/devices/control.py:564-577 find_all needs every word on the label, so "a new message" cannot match a "New message" button (run: no match with "a", match without). When find_all finds nothing, find_text (control.py:478) grabs and reads the whole screen again, which adds to the delay. Whether that button was visible at the time is not known.

**Fix.** Strip a leading a/an/the from the click target in control.parse, and skip find_text when find_all already read the screen and found nothing. The existing nearest_labels can then offer the closest label.

**Without code.** Say it without the article: "click new message".

### ASH said it was listening 87 seconds before the microphone was on

medium | cause inferred | already fixed: no

- 12-26 09:45 L32208: -> "I'm up. I'm watching ... the screen and the microphone."
- 12-26 09:47 L32214: "Microphone capture started"

**Cause.** src/daemon/runtime/rt_answers.py:515-528 startup_line lists the sensors that are switched on, not the ones already capturing. src/senses/mic.py:316-329 logs capture much later. What used the 87 s was not traced; model preloading finished at 09:46:10 (L32213).

**Fix.** In startup_line, leave the microphone out until its capture has started and say "I can hear you now" from _start_capture.

**Without code.** After a start, wait about a minute and a half or type in the console.

### Ordinary commands wait behind a slow answer, because only stop, mute and voice commands may jump the queue

medium | cause read in code | already fixed: no

- 12-22 09:14 L31265: heard "Click Right Arrow." -> pressed 114 s later (L31270)
- 12-22 10:02 L31612: heard "Close this tab." -> "Tab closed." 120 s later (L31634). It acted on whatever tab was in front by then
- 12-22 10:10 L31743: heard "Fullscreen." -> "Full screen." 63 s later (L31750)
- 12-22 L31895: heard "Open up Samsung Flow." -> done 42 s later (L31901)
- 12-26 09:48 L32274: heard "Not the current ability." -> taken up 199 s later, 09:52:05 (L32286)

**Cause.** src/daemon/runtime/rt_device.py:1222-1235 (_is_immediate) lets only voice-control lines, stop, short/brief and cancel through the fast lane, and _lane_step (rt_lines.py:1206-1251) runs only _speech_step and _voice_command. Keys, clicks, tabs and app switching wait for the model. The lane itself works: 12-26 15:07 L33822 "Ran 'mute mic for 30 min' while the model was still answering".

**Fix.** Let _is_immediate also accept lines the existing _control_request and _desktop_request patterns match exactly, and have _lane_step offer them to those two handlers, keeping the guest check already there. Alternatively drop a command that is older than some seconds, as _overtaken does for questions, so a late "close this tab" does not close the wrong one.

**Without code.** Say "never mind" first, then the command: the cancel is handled at once.

### "Never mind" stops ASH waiting but not the model, so the next question queues behind the abandoned one

medium | cause inferred | already fixed: no

- 12-26 16:23 L34042 (turn cancelled after 5.9 s) -> the next answer L34070 took 125.6 s
- 12-26 16:29 L34185 (cancelled after 7.4 s) -> next answer L34219 took 105.3 s
- 12-28 11:22 L35083 (cancelled after 46.2 s) -> next answer L35119 took 129.3 s
- Questions asked within a minute of a cancel: median 105 s (5 cases) against 66 s for the rest (27 cases)

**Cause.** tools/LLM.py:113 (cancel_inflight) and :122 (_post) only stop waiting for the reply. The request is sent with "stream": False (tools/LLM.py:477) on a separate thread, so the connection stays open and Ollama is not told to stop. That Ollama keeps generating and makes the next question wait is inferred from the timings, which are few.

**Fix.** Send the request with "stream": True and close the response when cancel_inflight() is called. The reply parser in _call_ollama_model already reads a line-by-line stream.

**Without code.** none (a faster model from SYS-1 makes the leftover work short)

### The model is loaded twice at start-up, so the first real question pays for a second load

medium | cause read in code | already fixed: no

- Ollama's own logs for 12-09, 12-13, 12-14, 12-15 and 12-16: preload with context 4096 and 6 threads, then the first question reloads with context 3072 and 3 threads. The four runs have no Ollama log, because the server ASH starts writes to nowhere

**Cause.** tools/LLM.py:568-574 (warm) sends only num_predict and temperature, while a real question sends num_ctx and num_thread (tools/LLM.py:493-495). Ollama reloads the model when those differ. context_for (tools/LLM.py:91) also moves between 3072 and 4096 with prompt length, which reloads again. The payload difference was reproduced with a faked transport. The effect in these four runs is inferred.

**Fix.** Give warm() the same num_ctx (context_for) and num_thread values that _call_ollama_model uses. In .env the existing ASH_OLLAMA_NUM_CTX=4096 stops the 3072/4096 flips. ASH_OLLAMA_NUM_THREAD exists too, but warm() ignores it, so the first reload still needs the code change.

**Without code.** Add ASH_OLLAMA_NUM_CTX=4096 to .env.

### Asking about tomorrow right after today was treated as a complaint, so the calendar was blocked and the question went to a web search

medium | cause reproduced | already fixed: no

- 12-26 14:04 L33056: heard "What's on my calendar tomorrow?" -> L33061 "I broke it into calendar tomorrow. What the web gave for calendar tomorrow was not about it, so I didn't keep it."
- 12-26 14:05 L33074: heard "What events do I have today on my calendar?" -> 92 s later L33093 "Yes -- say “watch me”, open the programs and pages you use for the job..."
- 12-26 14:07 L33106: heard "Read my calendar." -> L33123 "Yes -- “remind me in ten minutes to ...”, “set a timer for five minutes”, “wake me at seven”."

**Cause.** src/daemon/runtime/route_tuner.py:723-742 (_reaction) calls a line "rephrased" when it is at least 0.8 similar to the previous one. The two calendar questions score 0.89 with the local encoder. note_followup (:183-203) then blocks the calendar route for both lines for 30 minutes, and state/routes.jsonl has that row at 14:04:43. Separately, calendar_ics.py:317 (_ASK) does not match "What events do I have today on my calendar?" or "Read my calendar.": hear() returned nothing for both.

**Fix.** In _reaction, do not count "rephrased" when only the day word changed or when the route is in the existing SPLITTABLE set (routes.py:283, which already lists _calendar_request). Widen _ASK to cover "read my calendar" and "what events do I have".

**Without code.** After the link is fixed, use the wording that works: "What's on my calendar today?" or "Do I have any meetings tomorrow?". If a follow-up is refused, it clears after 30 minutes or a restart.

### The logs of what went wrong are written, but almost nothing learns from them

medium | cause read in code | already fixed: no

- 12-22 08:44 L31049: heard "no, that's not what I meant" -> "Sorry -- what did you want?". The next line was cancelled and at 08:45:02 (L31074) "A cancelled turn was unwritten: {'episodes': 1, 'learned': 1, 'working': 4}". state/corrections.json was last written that same second and is empty
- 12-22 08:45 L31084, 08:49 L31133 and 10:18: heard "no, that's not what I meant" -> sent to the language model instead
- 12-26 16:28 and 16:29: heard "You were wrong." and "Wrong." -> both sent to the language model
- 12-28: the digest says "0 failures kept" for a day with 13 lines sent to the model, 9 of them slower than 15 s

**Cause.** Four separate gaps. (1) "Never mind" undoes everything since the turn began (src/daemon/runtime/rt_lines.py:1316, undo_since), and that deleted the only correction recorded; the matching timestamps support this but it was not replayed. (2) _correction_step ignores a correction when the last answer had no intent or was "conversation" (rt_lines.py, _correction_step), and read_correction does not recognise "You were wrong.", "that was wrong" or "Nope." (tested). (3) state/failures.jsonl is written only when repair mode turns on. (4) state/unrouted.jsonl.suggest.json is written by src/daemon/nlu/unrouted.py:154 and no code reads it. unrouted.jsonl does capture lines (20, 13, 23 and 16 in the four runs), mixed with fragments like "Ho." and "But...".

**Fix.** Keep corrections out of undo_since when the cancelled turn is only the follow-up. Add the missed phrasings to _CORRECTION in src/brain/corrections.py. Write a failures row for every line the existing misslog and _decision_log mark as corrected. Have the existing proposals flow (src/daemon/learn/proposals.py) read the suggest file and skip lines under three words.

**Without code.** Say "what have you not understood" or "teach yourself from what you missed". ASH then asks "is that <feature>?" and a yes teaches it that wording.

### ASH opened WhatsApp but said it did not see it running

medium | cause read in code | already fixed: no

- 12-26 16:47:36 L34383: heard "Open WhatsApp." -> "I asked Windows to open WhatsApp, but I don't see it running yet."; the journal records the WhatsApp window in front in the same second

**Cause.** src/daemon/devices/desktop.py:58 lists the process as "whatsapp.exe", but the journal shows the real one is "WhatsApp.Root.exe". `running` (:196-202) compares exact names, so `_seen` (:574-583) waits 2 s and always fails, and the reply at :515-517 follows. Closing WhatsApp by name likely has the same problem (inferred).

**Fix.** Change the entry at desktop.py:58 to "whatsapp.exe|whatsapp.root.exe"; the "|" form is already used for other apps (the code splits on it at :513).

**Without code.** Ignore the message; the app does open.

### "Skip 5 seconds" skips 10, using a YouTube key while Stremio was in front

medium | cause reproduced | already fixed: no. At HEAD, title Stremio gives key l and "Ahead 10 seconds."

- 12-22 09:13 L31247: heard "Skip 5 seconds." -> "Ahead 10 seconds."; the owner then used "Click Right Arrow." (L31270)

**Cause.** src/daemon/devices/player.py:64-89 action(): steps = max(1, round(n / 10)) with the j/l keys, so 5 becomes one 10-second step. j and l are YouTube keys; whether Stremio reacts to l is inferred.

**Fix.** In player.action use the left/right arrow keys (5 s each, as its own docstring says) when the amount is not a multiple of 10 or the title is not YouTube.

**Without code.** Say "click right arrow" for one small step; it worked at 09:15.

### "Click the second video" took 30 seconds and clicked something that was not a video

medium | cause read in code | already fixed: No for the counting. 3c08830 added page areas and labels (uilabels.py), but click_ord does not use them.

- 12-22 08:49 L31131: heard "Click the second video." -> "Clicked number 2: Khalid's Blueprint Request. The screen changed after it."; the owner pressed "not what I meant" (L31133)

**Cause.** src/daemon/devices/control.py:886-902 click_ord counts every line of screen text with 3+ words and 14+ characters as a "title". It ignores the word "video" and page areas, so it counts chat titles, menus and headings too.

**Fix.** Have click_ord use the structured rows from self.model (ScreenSource, wired in src/senses/__init__.py:118) and the page areas in uilabels.py, preferring items in the main area. When unsure, read out the numbered list, as "number the screen" already does.

**Without code.** Say "number the screen", then "click 3". Also clear the ban in R1_dec22-04, which includes this line.

### Every click on a word on the screen took 8 to 32 seconds and could not be cancelled

medium | cause read in code | already fixed: Partly. 113e25d (26 Dec) reads the page's own structure first when that opt-in is on (control.py:517-523). The Windows-key lines no longer reach the screen search since 1c70f9a.

- 12-22 09:01 L31190: heard "Click All More." -> 11 s
- 12-22 09:02 L31195: heard "Click anti-races." -> about 10 s
- 12-22 09:46 L31385: heard "Click Ash." -> 18 s
- 12-22 09:47 L31426: heard "Click Windows and Hub." -> 28 s
- 12-22 09:48 L31432: heard "Click Windows and Up." -> 29 s
- 12-22 10:16 L31822: heard "Click Windows them up." -> 32 s; "Nevermind." (10:16:00 L31821) only answered after it finished
- 12-22 10:18 L31854: heard "Click Wind and Down." -> 26 s

**Cause.** src/daemon/devices/control.py:533-560 _read_lines runs rapidocr on the whole screen on the CPU, and actlook.py:62 and :163 look again after a click. _is_immediate (rt_device.py:1222-1235) accepts a cancel only while the model is thinking, so "Nevermind" waits behind the screen read.

**Fix.** Turn on the structured screen snapshots added in 113e25d so OCR is only the fallback. Run OCR on the front window instead of the whole desktop. Let wants_cancel through the fast lane during a control action too.

**Without code.** Use key names ("click escape", "click F11") where possible; they answered at once.

### A cut-off "Click at..." clicked something on the screen

medium | cause reproduced | already fixed: no. HEAD still returns find_click with target "at".

- 12-22 09:02 L31206: heard "Click at..." -> "Clicked at. The screen changed after it."

**Cause.** src/daemon/devices/control.py:264 makes any remaining word a find_click target, so "at" is searched for and clicked. The unfinished-sentence rule (_DANGLING, src/daemon/runtime/rt_lines.py:33) would match this line, but the control handler takes it first.

**Fix.** In control.parse return nothing when the find_click target is a lone preposition or article, or the line ends in "...", so the existing _dangling_request asks for the rest.

**Without code.** none

### ASH says WhatsApp is not running every time it opens it

medium | cause read in code | already fixed: no

- 12-22 09:01 L31185: heard "Open WhatsApp." -> "I asked Windows to open WhatsApp, but I don't see it running yet." The next clicks landed in WhatsApp.
- 12-26 16:47 L34383: heard "Open WhatsApp." -> same reply
- 12-28 11:33 L35144: heard "Open WhatsApp." -> same reply

**Cause.** src/daemon/devices/desktop.py:58 expects the process whatsapp.exe, but ASH's own state records the program as WhatsApp.Root.exe. running() (:196-202) compares exact names, so _seen (:574-583) never finds it.

**Fix.** Change the entry to "whatsapp.root.exe|whatsapp.exe"; the "|" list is already supported (as for outlook.exe|olk.exe). By the same check, "switch to WhatsApp" and "close WhatsApp" should be failing too, and this would fix them.

**Without code.** none; the app does open, so the warning can be ignored.

### "Stop" and "Stop video" did nothing while Stremio was playing behind another window

medium | cause read in code | already fixed: no

- 12-22 09:58 L31496: heard "Stop." -> "There's nothing running that I can stop -- I'm not talking, playing anything or working on a job."
- 12-22 09:58 L31501: heard "Stop video." -> "Nothing seems to be playing."
- 12-22 09:59 L31537: after switching to Stremio, heard "Stop video." -> "Paused."

**Cause.** src/daemon/runtime/rt_device.py:758-768 _media_request believes the now-playing sensor unless the FRONT window's title looks like a video (control._VIDEO_TITLE). Stremio apparently does not report a media session (inferred), so a player in the background is invisible.

**Fix.** Before saying nothing is playing, check desktop's _running for the known players (stremio-shell-ng.exe is the process name). If one is open, say "Stremio is open but not in front -- switch to it and pause?" and use the existing switch and pause on a yes.

**Without code.** Say "Switch to Stremio" first, then "Stop video".

### Pause and resume did not understand Stremio

medium | cause read in code | already fixed: no

- 12-28 11:46 L35233: heard "Resume." -> "I pressed play, but nothing seems to be playing -- is a music app open? Say “open Spotify”, or “play <a song> on YouTube”."
- 12-28 12:26 L35454: heard "Pause." -> "Nothing seems to be playing."
- 12-28 12:30 L35513: heard "Resume." -> same Spotify hint
- 12-28 12:54 L35603: heard "Play the video." -> same Spotify hint

**Cause.** src/senses/nowplaying.py:31 says Stremio and similar players are not seen. src/daemon/runtime/rt_vision.py:329-347 _verify_playing has a video-window exception that lists youtube, netflix, twitch, vimeo, prime and disney but not stremio. rt_device.py:760 refuses "pause" unless the front window title names a video app; at 12:26 ASH's own page was in front. The journal shows Stremio in use most of the day. Whether the video really paused or resumed cannot be seen in the log.

**Fix.** Use control._VIDEO_TITLE (control.py:91, already lists stremio) in _verify_playing instead of its own list, and fall back to the front process name (stremio-shell-ng) that the window sensor already records.

**Without code.** Click the Stremio window first. "Next video" and "Right arrow" worked there all day.

### The calendar has not loaded at all, and ASH never said so

medium | cause read in code | already fixed: no

- 12-28 09:39-14:39 L34566, L34730 and 9 more: "Calendar feed failed: ValueError", every 30 minutes, 11 times

**Cause.** src/daemon/agenda/calendar_ics.py:272 raises ValueError("not a calendar") when the text has no BEGIN:VCALENDAR. The single address in daemon.json calendar.urls is a Google "add this calendar" web page (calendar.google.com/calendar/u/0?cid=...), not an .ics feed, so it returns a web page. The failure is only written at INFO level (:279).

**Fix.** Say it once through the existing notices (state/notices.json): "your calendar link is a web page, I need the .ics one". In settings.parse for calendar.urls, refuse links containing "?cid=".

**Without code.** In Google Calendar open Settings > your calendar > Integrate calendar, copy "Secret address in iCal format" (ends in .ics) and paste it into ASH's settings under "Calendar feed links".

### The briefing keeps reporting 54 unexpected shutdowns in 30 days

medium | cause read in code | already fixed: no

- 12-28 09:47 L34630: remark "Good morning. 4 unexpected shutdowns since I last told you; the latest: the computer shut down unexpectedly at 14:51 yesterday, with no error recorded -- a freeze or a power loss. That's 54 times in the last 30 days, which is a pattern ..."

**Cause.** src/daemon/selfaware/crashwatch.py:338-362 counts Windows event 41 entries, so the number comes from Windows. state/crashes.json has "explained" empty: ASH was never told a cause and keeps advising a memory test. Whether these are power cuts, held power buttons or freezes is not in the log.

**Fix.** Have briefing_part ask once: "did you force it off, or did the power go?". The answer already goes to crashwatch.explain.

**Without code.** If you cause them yourself, say "I forced it off" or "The power went out" (both parse) and ASH stops counting those. If not, run mdsched.exe as it suggests.

### Seven model answers were cancelled without a word

low | cause inferred | already fixed: Partly: c17aa08 stops the model call after a failed lookup.

- 12-26 10:13-10:17 L32627, L32671, L32695, L32715, L32754, L32771, L32795: "No reply to give (asked)" after "Error calling Ollama API: cancelled"; one of them was the heard fragment 'And...' (L32704)

**Cause.** He most likely pressed stop in the console: that path is silent on purpose (cancel_thinking, src/daemon/runtime/rt_speech.py:981) and no spoken "stop" appears in the log. Most of these lines should never have reached the model (findings 01 and 06).

**Fix.** Fix findings 01 and 06. The cancellation itself worked, and each turn was removed from memory.

**Without code.** none needed

### Warnings and errors in the log: 50 warnings, no errors or crashes, and 34 of the warnings are the owner's own cancels mislabelled

low | cause read in code | already fixed: no

- 34 x "LLM.invoke returned a provider error, not a reply" (for example 12-22 08:45 L31069): each is a "never mind"
- 7 x "No reply to give (asked)", also after cancels (L31105, L32675, L32700, L32719, L32759, L32776, L32800)
- 4 x "ASH is now listening", one per start
- 3 x "Ollama was not running -- started it" (L30993, L32212, L34568)
- 1 x model notice (L30994) and 1 x "Removing stale pid file" (L30904)
- 17 x "Calendar feed failed: ValueError" are logged only as INFO, so they do not show up as warnings

**Cause.** src/brain/system2.py:637 and :661 log any error-looking reply as a provider error, including the cancel text that tools/LLM.py returns. The real fault, the calendar, is logged one level too low at src/daemon/agenda/calendar_ics.py:279.

**Fix.** In system2, log a cancelled call at INFO as "cancelled by the user", and raise the calendar line to WARNING, once per source.

**Without code.** none

### The dry_run switches did not make anything fail in these runs, but they would report success without doing the work

low | cause read in code | already fixed: no

- No "[DRY RUN]" or "would have run" line anywhere from L30903 on

**Cause.** daemon.json has dry_run true for the clipboard, launch, input and shell actuators. Opening apps, keys and clicks go through src/daemon/devices instead, so they were not affected. If one of the four is called, src/senses/base.py:336-339 returns ok: True with "(dry run) ... would have run with ...", which a caller can take for success.

**Fix.** Have callers check the dry_run field that base.py already returns and say that the action is in test mode. Keep shell and input in dry run.

**Without code.** Nothing needed. If you want ASH to write to the clipboard, set dry_run to false for clipboard only in daemon.json.

### Tab and play commands were sent to a window that could not take them, with a confusing reply

low | cause read in code | already fixed: no (3c08830 changed control and tab code, but these lines are unchanged in HEAD)

- 12-26 16:47 L34364: heard "Close the tab." with Samsung Flow in front -> "Tab closed, but the window title did not change, so I can't tell it worked."
- 12-26 16:46 L34339: heard "Closet." (= "Close it") -> model, cancelled
- 12-26 15:35 L33849: heard "Play the video." with Stremio in front -> "I pressed play, but nothing seems to be playing -- is a music app open?..."

**Cause.** The close-tab reply is written before the check and joined with the doubt line at src/daemon/devices/actlook.py:150; no step checks that the front app has tabs. For play, src/daemon/runtime/rt_vision.py:344 recognises video pages by title words (youtube, netflix, twitch...) and Stremio is not among them.

**Fix.** Before the close-tab key, check that the front process is a browser or a known tabbed app; otherwise say "This window has no tabs -- close the window?". Add stremio to the list at rt_vision.py:344.

**Without code.** Say "Close the window." for apps without tabs; it worked at 16:47.

### ASH said "Working on it" right after "Okay" to a cancel

low | cause inferred | already fixed: no

- 12-22 09:58 L31519/L31524: heard "Nevermind." -> "Okay." then 0.13 s later "Working on it."

**Cause.** src/daemon/runtime/rt_speech.py:676-718 _thinking_cue starts a timer that checks only its own cancelled flag. The cancel runs in the fast lane, and it appears the timer is only cancelled once the model call returns (inferred from the timing).

**Fix.** Keep the _Cues object on the runtime and call its cancel in the same place where wants_cancel stops the model.

**Without code.** none

### "Shut down" took 41 seconds to be asked back, then was asked again one second later

low | cause read in code | already fixed: no

- 12-22 11:48 L32112-L32115: heard "Shut down." at 11:48:05 -> 11:48:46 "Shut ASH down completely? Say yes to confirm." -> 11:48:48 "Still want me to shut down? Say yes, or ignore me and I'll stay."

**Cause.** src/daemon/runtime/rt_speech.py:870-874 sets _shutdown_asked to the time handling began, and the 20-second reminder in src/daemon/ambient.py:1536-1544 counts from that, not from when the question was spoken. The 41 s itself has no logged cause; the microphone had been off for 40 minutes, so parts of ASH being paged out of memory is a guess.

**Fix.** Set _shutdown_asked = self.clock() after the question has been said.

**Without code.** none

### "Open email" said "Launching Mail" without checking that anything opened

low | cause inferred | already fixed: no

- 12-22 09:52 L31476/L31477: heard "Open email." -> "Launching Mail."
- 12-22 09:53 L31480/L31481: heard "Again." 16 s later -> "Launching Mail."

**Cause.** src/daemon/devices/desktop.py:509-518 checks that an app is running only when it knows the process name. Mail comes from the Store app list (state/apps.json), which holds only a launch address, so it is reported as opened regardless. That nothing visible opened is inferred from the repeat.

**Fix.** When no process name is known, compare the front window before and after with the existing ex.foreground(), and use the existing "I asked Windows to open ... but I don't see it" line if it did not change.

**Without code.** If Outlook is the mail app in use, say "Open Outlook".

### ASH asked for a number when only one thing on screen was close to what was said

low | cause inferred | already fixed: no

- 12-22 09:01 L31190: heard "Click All More." -> "I can't see 'All More'. Closest: 1 All. Say a number..."
- 12-22 09:02 L31195: heard "Click anti-races." -> "I can't see 'anti-races'. Closest: 1 !(Anti Racis... 8:44 AM, 2 Add contact..."; "Click 1." (L31201) then worked

**Cause.** The find_click branch in src/daemon/devices/control.py (from :903) offers near matches as a numbered list and never as a yes/no question. Each extra round costs another 8-11 s screen read. The matching threshold itself was not opened.

**Fix.** When one candidate is clearly closest, ask "Did you mean <text>?" and click on a yes, using nlu/yesno and the stored coordinates of that candidate, so no second screen read is needed.

**Without code.** Say "click 1"; it uses the list just read out.

### ASH said WhatsApp was not running although it had opened

low | cause read in code | already fixed: no

- 12-28 11:33 L35144: heard "Open WhatsApp." -> "I asked Windows to open WhatsApp, but I don't see it running yet."; the journal shows WhatsApp.Root.exe in front one second later

**Cause.** src/daemon/devices/desktop.py:58 looks for the process "whatsapp.exe", but the installed app runs as WhatsApp.Root.exe, so _seen (desktop.py:574) can never find it.

**Fix.** Change the entry to "whatsapp.exe|whatsapp.root.exe"; the field is already split on "|". It also makes "close WhatsApp" look for the right process.

**Without code.** Ignore the message, the app does open.

### Small rough edges: a module name read aloud, a missing speech model, cancels logged as errors

low | cause read in code | already fixed: no

- 12-28 10:00 L34686: "Did you know? videonotes: take notes from the video in front. ..."
- 12-28 09:58 L34679: "Mic: no second-pass model (small.en) on disk; keeping the first reading"
- 12-28 10:25 L34831 and 7 more: WARNING "LLM.invoke returned a provider error ... cancelled", which is only the owner's "Nevermind"

**Cause.** src/daemon/runtime/rt_planning.py:516 speaks the manual page's internal name. The second hearing pass (setting mic.second_pass) needs a small.en model that is not on disk, so doubtful lines keep the first guess. The brain logs a cancelled call as a provider error.

**Fix.** Leave the module name out of the spoken tip and start from its description. Log "cancelled" at INFO. Either place small.en with the project's offline kit or turn mic.second_pass off.

**Without code.** Say "no tips" to stop the "Did you know?" lines.
