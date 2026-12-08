# ASH's hippocampus as a Tolman-Eichenbaum Machine — 50-step plan (8 Dec)

Source: `documentation/hipocamus.md` and Artem Kirsanov, *Can We Build an Artificial Hippocampus?* (transcribed 8 Dec). Rules that hold for every step:
- Deterministic.
- The model never routes.
- Fake executors in tests.
- One commit per step.

**Today.** `src/concepts/hippocampus.py` is the "what" half of TEM:
- pattern separation;
- completion from a partial cue;
- decay;
- interleaved replay.

**What is missing:**
- the "where" half: a position tracked from actions alone, with movement rules shared across every situation;
- memories that join what and where;
- next-observation prediction as the learning signal.

**The goal.** Every part of ASH that sees a sequence of things uses the same engine: conversation, PC activity, the day, people, skills, documents and videos. Then one mechanism gives:
- prediction;
- "where was I when…";
- "what usually comes next";
- inferring links it was never told.

## Phase A — The core engine (steps 1–10), `src/concepts/tem/`

1. **Event contract.** `Event(env, action, obs_vec, obs_text, t)`. An action is *what changed*; an observation is *what was seen*. Nothing else enters the engine (the doc's "tag transitions vs observations").
2. **Environments.** `Env(id, family)` names one map. The families are `conversation`, `pc`, `day`, `people`, `skill`, `document`, `place`. Each family has its own movement rules; each environment has its own map.
3. **Action vocabulary per family.** A closed list for each family; unknown actions are refused, never guessed:
   - pc: `switch_app`, `open_file`, `back`, `idle`, `return`;
   - people: `parent`, `child`, `sibling`, `partner`, `friend`, `colleague`.
4. **Position code `g`.** *(As built: positions are places in the environment's map and the shared structure is a set of learned **rules** — an action is equal to a path of other actions, walked forwards or backwards — found when a loop closes, scored on every later observation, and trusted once they hold in two places. It is deterministic, and every prediction carries the path that produced it. `where_vec` gives each place the fixed code used for the conjunctive memory in step 6.)* Originally: A fixed-width vector per environment. It is updated **only** from actions, by path integration: `g' = T[family][action] · g`. Each `T` is a learned matrix, one per action, shared by every environment of that family.
5. **Loop closure.** Inverse actions (`back` after `open`, `child` after `parent`) must return the same `g`. Enforce it with a consistency loss and test it directly: a square walk ends where it started.
6. **Conjunctive memory `p = f(g ⊗ x)`.** This is the existing `Hippocampus`, with `store()` given a `where` code. The sparse code is built from the outer product of `g` and the content, so the same content at different positions gives different traces (remapping).
7. **Two-way recall.** Recall works in both directions:
   - `recall_what(g)` returns the observations bound at a position;
   - `recall_where(x)` returns the positions where something was seen.

   Both reuse the existing dense-then-sparse completion.
8. **Prediction.** `predict(env, action) → x̂`: move `g`, recall what is bound there, and fall back to the family prior.
9. **Learning from prediction error.** After each real observation:
   - store `(g, x)`;
   - if the prediction missed, correct `T` with a small least-squares step (no backprop library) and raise surprise.
10. **Persistence.** Save `T` per family (the slow weights) and the per-environment maps and traces (the fast weights) under `ASH_BRAIN_STATE`. Load them back on restart and reject any state that doesn't match.

## Phase B — Proving it works (steps 11–16), `tests/tst_tem.py`

11. **2D grid world.** Walk a 4-connected grid, then cross a fresh grid. It should predict a revisited cell after one loop.
12. **Family-tree world.** The video's own case: from John + sister = Mary and Mary + daughter = Kate, it predicts Kate's uncle is John without ever seeing that pair.
13. **Lookup-table baseline.** Measure accuracy against the share of nodes and of edges visited. Pass only if TEM tracks **nodes**; the baseline tracks edges (video 12:05–13:16).
14. **Switching.** Alternate two grids and a tree. The fast maps stay separate and the shared rules stay intact.
15. **Remapping check.** The same content in two environments gives different traces, while each position keeps its place on the map.
16. **Budget.** Each event costs under 2 ms and memory stays bounded; enforce the existing hippocampus capacity for each environment.

## Phase C — Connecting it to what ASH already does (steps 17–34)

17. **One door.** `rt._tem()` builds the engine lazily, like `_skills_obj()`. Everything below goes through it.
18. **Embeddings.** Every observation uses ASH's existing 384-d encoder. Any input works as long as it becomes text or an embedding.
19. **Conversation family.** `topicstack.py` already pushes subjects. Each push is an observation and its action comes from `comprehend` (`new_topic`, `follow_up`, `back_to`, `aside`). "Where were we?" becomes `recall_what(g_before_aside)`.
20. **"It" / "that" resolution.** `topicstack` asks the engine for the most likely referent at the current position, and only when its own rule finds none.
21. **PC family.** `activity.py` stretches feed the engine: app switches and files opened are actions, the window title is the observation, and each project from `projects.py` is its own environment.
22. **Routines.** `routines.py` stops counting raw sequences and asks the engine instead. A routine is a path whose predictions keep coming true, so it is noticed after a few repeats rather than many.
23. **Anticipation.** `anticipate.py` gets a rule, "what usually comes next here". It offers to open the next app or file only when prediction confidence is high, using the existing budget and quiet rules.
24. **Day family.** Time of day plus calendar events (`calendar_ics.py`, `timetable.py`) give the day's position. `situation.py` reads expected against actual: "You'd usually have started the report by now."
25. **People family.** Each relation in `relations.py` / `entities.json` is an edge. The engine infers relations nobody stated ("Kate is your niece"). They are said with "I think", kept apart from what you told it, and confirmed once before being saved.
26. **Relation questions.** "Who is Kate to me?" and "how is Omar related to Sara?" answer from the people map's path, with each step shown.
27. **Skill family.** Every run of a skill (`skills.py`, `algorithms.py`) is a walk where each step is an action and what the screen shows after it is the observation. The next run predicts what the screen should show, and a mismatch becomes the new `verify` signal.
28. **Shared rules between skills.** A skill learned in one app transfers its structure (open, search box, type, first result) to an app it has never seen. Two examples:
    - "Search youtube for X" learned means "search spotify for X" is offered.
    - It is read back as a guess before running, never run silently.
29. **Document family.** A section or page is a position and its text is the observation (`bookreader.py`, `learnfolder.py`, `passages.py`). Then "where did it say X?" and "what comes after the part about Y?" work.
30. **Video family.** In `videofetch.read_video`, transcript cues are observations in time order, which enables "what did he say right before the grid cells?".
31. **Place family.** Rooms, Wi-Fi networks and devices (`presence.py`, `smarthome.py`) are places. Arrivals become actions, which lets ASH predict "you usually turn the lights on when you get home".
32. **Surprise.** The engine's prediction error is passed to `neuromod.update(surprise=…)`, alongside what `predictive.py` already reports. High surprise raises the encoding gain, so unusual moments are remembered more strongly.
33. **Sleep.** `sleep.py` NREM replays **paths**, not single traces, so the `T` matrices are corrected offline. REM recombines positions across environments of the same family to test shared rules.
34. **One store for answers.** `worldmodel.World` gets `where(x)`, `what_at(env, g)` and `next(env)`. `recall.py` ("everything on Omar") includes where and when each item was seen.

## Phase D — Using it to the full (steps 35–44)

35. **Mental simulation.** `planning.py` rolls the engine forward over candidate actions, the video's "run simulations in your head" (01:47), to choose a skill's next step or warn "that usually ends in X".
36. **Shortcuts.** Given position A and target B on a learned map, find the shortest action path. This means "how do I get to the display settings?" can be answered from experience, not only from wikiHow.
37. **Gaps as curiosity.** Positions it can reach but has no observation for become `wondering.py` questions, asked only in free moments. For example, "You've mentioned Sara's son but never his name."
38. **Schema speed-up.** Use the existing `schema_strength`: a new environment that fits known rules consolidates in one exposure (Tse 2007), so the tenth app learns faster than the first.
39. **Explaining itself.** Every prediction can say why: "because after VS Code you opened Chrome 9 of the last 11 times". It goes through `explain.py`.
40. **Forgetting by place.** "Forget what happened at work today" clears one environment's fast map and keeps the rules (`forget.py`, `forgetspan.py`).
41. **Privacy.** Environments flagged private (`privacy.py`) are never stored and never predicted from.
42. **Learning from teaching.** "Mary is my sister" is a supervised edge with high reward, so it is never faded out.
43. **Correction.** "No, Kate is my cousin" is a negative example. Correct `T` for that family right away, remove the wrong inferred link, and say which other inferences changed.
44. **Status.** `ashctl` and the `/status` page show for each family: environments, positions, prediction accuracy over the last 100 events, and inferred links waiting for a yes.

## Phase E — Safety, measurement, rollout (steps 45–50)

45. **Feature flag.** `ASH_TEM=0/1`, default off until step 49. Every connection from Phase C falls back to today's behaviour when it is off.
46. **Shadow mode.** For one week the engine predicts but never speaks. Log prediction against actual per family to `logs/tem_shadow.jsonl`.
47. **Live replay test.** Replay the real logs from the live copy (read-only) through the engine. Report accuracy per family and the node-versus-edge curve on real data.
48. **Thresholds.** A family may speak (anticipate, infer, warn) only once its shadow accuracy is above its bar, for example 80% for "next app" and 95% for an inferred relation.
49. **Turn on family by family.** The order is people, then skill, conversation, PC, day, document, video and place, each in its own commit with its own tests.
50. **Review after two weeks.** Write up what it predicted, what it got wrong and what it never used in `documentation/review-…-tem.md`, then prune any family that adds noise.

## Order and size
- **A + B** is the engine and its proof: about 10 commits and the first real milestone.
- **Then 17, 25, 26 and 27.** People and skills give the clearest wins and are the easiest to test.
- **The rest of C, then D** follow.
- **E** wraps around everything.

## Status (8 Dec)
- **Built and tested:**
  - Phases A and B (steps 1–16): `src/concepts/tem.py`, `src/concepts/hippocampus.py`, `tests/tst_tem.py`.
  - Phase C: steps 17–19 and 21–34.
  - Phase D: steps 35–44.
  - Phase E: steps 45–49. The flag is `ASH_TEM`, on by default. Each family speaks only once its own measured accuracy clears its bar.

  Code is in `src/daemon/temlink.py`, with tests in `tests/tst_temlink.py`. The replay tool is `tools/tem_replay.py`.
- **Not wired:** step 20 ("it"/"that" from the engine). The topic stack already handles it.
- **Step 50:** the first pass is `documentation/review-2026-12-08-tem.md`. The two-week review is due around 22 Dec.
