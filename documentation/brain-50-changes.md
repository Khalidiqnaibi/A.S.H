# 50 changes to how ASH thinks, closer to a human brain

Ranked by value inside each group; the ten that matter most come first. "Exists" means a module is already there but is not wired to do this.

## The ten highest-value changes
| # | Change | Brain analogue | Why it matters |
|---|---|---|---|
| 1 | **One situation per turn (global workspace).** Every turn builds one object: what was heard and how sure, the reading, the dial and mood, open questions, the current task, the screen and window, and recall hits. Every handler reads it instead of ~100 scattered `self._x` attributes. | thalamus / global workspace | Today each handler sees a different slice of the world; most bugs tonight were handlers not knowing something another one knew. |
| 2 | **Handlers bid, one arbiter chooses.** Replace the hand-ordered 166-handler `if` chain with proposals (confidence, cost, how sure the hearing was), scored together. | basal ganglia action selection | The order of the chain decides behaviour today; a new handler can silently steal or lose lines. |
| 3 | **The next turn is the reward.** "No", a repeat, a rephrase, or the user doing it themselves is a negative signal to the handler that answered; a thanks or moving on is positive. It changes that handler's bids. `misslog.settle` exists. | dopamine prediction error | ASH makes the same mistake again because nothing learns from it. |
| 4 | **Working memory with a few slots** (topic, last answer, open question, current task, last thing on screen). It decays, and "that", "it", "again", "the other one" are resolved against it before routing. | prefrontal working memory | "again", "that" and "ask me" failed tonight because nothing held what they point to. |
| 5 | **One recall over all memory stores**, returning cited items with confidence and source. People, notes, knowledge, entities, lessons, where-engine maps, episodes. | hippocampal retrieval | Callbacks, answers and suggestions all need it; today there are six stores and copy functions between them. |
| 6 | **An encoding gate.** What was heard is written to memory by salience times hearing-confidence; doubtful lines wait in a short buffer until repeated or confirmed. | hippocampal / amygdala gating | Mishearings ("huh yo", "assistant") went straight into memory. |
| 7 | **Hearing confidence everywhere.** Whisper's word probabilities reach the situation; a doubtful command or fact is confirmed ("Did you mean…?") instead of acted on. | perceptual uncertainty | The single largest source of wrong behaviour is acting on a misheard line as if it were certain. |
| 8 | **Neuromodulators that really modulate.** Curiosity raises how often ASH asks and adds tails; arousal (busy, fast speech) shortens answers; frustration (repeated failures) makes ASH slower to act and quicker to ask. `neuromod.py` exists. | dopamine, noradrenaline, serotonin | The engagement dial is one number; this is the full version that changes many behaviours together. |
| 9 | **Sleep that consolidates real days.** At night, replay the day's episodes: promote what repeated to facts and rules, prune one-offs, decay what was never used, and update the where-engine. `sleep.py` exists. | sleep replay | Memory grows with noise and never gets better; consolidation is how it would. |
| 10 | **Metacognition: confidence per answer.** Every reply carries how sure ASH is and why; below a bar it says so or asks, never guesses. | prefrontal metacognition | Wrong confident answers cost more trust than "I'm not sure". |

## Memory (hippocampus and cortex)
11. **Episodes as events** (who, what, where, when, outcome), linked to the where-engine's day and place maps, which are empty today.
12. **Pattern completion:** a partial cue ("the Pi thing", "that video") retrieves the whole episode by meaning plus the where-engine's structure.
13. **Spreading activation / priming:** the current topic pre-activates related people, projects and memories, so a callback or suggestion is ready before it is needed.
14. **One semantic graph** for people, projects, apps, topics and concepts, instead of separate stores with sync functions.
15. **Reconsolidation:** a recalled fact that is corrected is updated in place, with the correction kept, rather than appended beside the wrong one.
16. **Forgetting curve:** memories fade unless used; being recalled strengthens them (spaced repetition for ASH itself).
17. **Source memory for every fact:** who said it, when, how sure the hearing was. Provenance exists for relations only.
18. **Schemas of routines:** the where-engine learns evening, work and study sessions and predicts the next app or need.
19. **Prospective memory:** intentions triggered by context ("when I open Discord, remind me…"), not only by time.

## Perception
20. **Top-down biasing of hearing:** the recogniser's hint changes per turn with the people, apps and topic in play.
21. **A per-user mishearing lexicon** learned from corrections and from the "Did you mean…?" answers (assistant → sister).
22. **Expected-answer hearing:** when a question is open, hear against its answer type (yes/no, a number, a name, an app).
23. **Binding speech, screen and window** into one scene, so "click that" and "this one" refer to something.
24. **Echo cancellation by audio** (AEC) instead of by comparing words.
25. **Turn-taking by prosody:** end of turn from pitch and pauses, not a fixed silence; fewer cut-offs and fewer "Nevermind."

## Emotion and drives
26. **Homeostatic drives** that choose what a free moment is for: social (quiet for a long time), competence (failures pile up, so ask or learn), curiosity (open knowledge gaps).
27. **A mood trend for the user** over hours and days, not per line; used for tone and for when to stay quiet.
28. **ASH's own mood**, consistent and explainable ("I'm a bit slow, the PC is busy") -- the BMO side, without inventing facts.
29. **Care and appraisal:** a frustrated or tired user gets shorter answers and no tails; a playful one gets more.

## Executive control (prefrontal)
30. **A goal stack:** multi-step tasks persist; ASH knows what it is in the middle of and resumes after an interruption.
31. **Verify every action:** after opening, clicking or typing, check the result before saying it was done.
32. **Inhibition for every unasked line:** relevance, timing and repetition checks before anything volunteered is said.
33. **A theory of the user's mind:** what they already know or were told, what they are doing now, what they expect next; no repeats.
34. **Dry-run before risky actions** (`dryrun.py` exists) as the default for anything that closes, deletes or sends.
35. **The model as language cortex only:** deterministic layers decide; the model phrases and fills gaps, fed the situation summary.
36. **Attention reorienting:** the user speaking always pre-empts ASH's speech and its slow thinking, and what was interrupted goes back on the goal stack.

## Learning
37. **"When I say X I mean Y"** goes into the router as learned meaning, not a regex.
38. **The 89 regex-only handlers moved to meaning** (chooser seeds learned from real lines).
39. **Implicit rewards:** the user doing it themselves after ASH failed is a failure; using what ASH suggested is a success.
40. **A nightly self-review:** the replay harness runs over the day's log, lists regressions and new failures, and writes a report.
41. **Curiosity-driven learning:** questions ASH could not answer become look-ups in free time, then an offer ("I read up on X since you asked").

## Social and personality
42. **Open threads followed up** ("how did the exam go?") from episodes, not only from detected events.
43. **Shared history with time** in callbacks ("last week you were wiring the camera").
44. **Personality settings per user** (TARS): humour, curiosity, verbosity, each adjustable by voice.
45. **Match the user's length and pace:** short lines get short answers, long ones get fuller ones.
46. **Its own opinions, kept consistent:** what ASH said it likes or thinks is remembered and stays the same.

## Infrastructure that makes the rest possible
47. **Split `ambient.py`** (13.6k lines) into systems -- perception, memory, executive, speech -- around one event bus.
48. **One persistence layer:** periodic, on-stop and crash-safe saves for every store (the where-engine lost data tonight).
49. **A "brain scan" dashboard:** per-handler accuracy, surprise, the dial, memory growth, and what was written and pruned each night.
50. **Replay files for every bad day:** each dissection becomes `tests/replay/<day>.json`, so a fixed behaviour cannot silently come back.

## Suggested order
1. #1 situation → #4 working memory → #7 hearing confidence → #6 encoding gate (they share one change: the turn's situation object).
2. #2 bids and #3 reward (the router), with #40 nightly review to measure it.
3. #5 recall → #11 episodes → #9 sleep consolidation.
4. #8 neuromodulators and #26 drives on top of the dial that exists now.
