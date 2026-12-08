# Where-engine review: first pass (8 Dec)

This is step 50 of `design-2026-12-08-hippocampus-tem.md`. The two-week review is still to come; this first pass is the build plus a replay of the five days of real logs that exist (2, 3, 4, 5 and 7 Dec).

## What was built
- **`src/concepts/tem.py`:** the engine. It has:
  - families with closed vocabularies;
  - one map per environment;
  - rules shared across a family. An action equals a path of other actions, walked forwards or backwards. A rule is found when a loop closes, scored on every later observation, and trusted once it holds in two places.
  - prediction, with the path that produced it;
  - habit counts;
  - running ahead (`simulate`) and shortest routes (`route`);
  - persistence;
  - a kinship prior learned once from made-up families.
- **`src/concepts/hippocampus.py`:** memories are now *what + where*. The code that separates similar memories is built from the content and the place together, so the same thing seen in two places is stored as two memories (remapping). Recall works both ways (`recall_what`, `where_like`).
- **`src/daemon/temlink.py`:** the link to ASH. It covers people, the computer, the conversation, the day, places, skills, documents and videos. It also has:
  - the speaking bars;
  - the shadow log (`tem_shadow.jsonl`);
  - the free-moment question;
  - confirm and correct, with refusals kept.
- **`tools/tem_replay.py`:** replays the real journal and people, read-only.

## How it did
**Video tests** (`tests/tst_tem.py`):
- On a grid it had never seen, it predicted links it had never crossed **64 of 68** times.
- With under half the links crossed it got **43 of 45**, where a lookup table gets none. This matches the video's finding that accuracy grows with nodes, not edges.
- From "John's sister is Mary; Mary's daughter is Kate" it worked out that **Kate's uncle is John**.
- It found **every uncle and aunt** in a new family tree without being told any.
- It costs **0.05 ms** per event.

**Real logs** (`python tools/tem_replay.py --root <live copy>`):
- **297 window switches.** The next app was right **71 of 151** times (47%). That is below the 80% bar, so the app map stays silent, which is the correct outcome. The habits are real but split: Edge leads to the terminal 10 of 44 times, Opera 10 of 44 and Explorer 5 of 44. A single next-app guess after Edge can't be confident.
- **Splitting by project hurt.** Five days produced 35 project maps, each too thin to learn from, at 40% accuracy. Every switch now goes on one computer map as well, which raised accuracy to 47%.
- **People:** you told ASH about two people (Linda, your sister; Hadi, your brother). Nothing can be worked out from two direct links, so it makes no guesses. That is correct: it never invents a relation.

## What it does not do, honestly
- **Step 4 changed shape.** The structure is symbolic rules, not learned matrices, so every prediction can be read back and corrected. The kinship prior means ASH arrives already knowing how families fit together.
- **Step 20 is not wired.** That is "it"/"that" resolved by the engine. The topic stack already resolves these, and the conversation map has had nothing better to add yet.
- **The day map is fed but has no data yet.** It reads the activity label from the anticipation step, so it starts learning from today. It speaks only once it has been right 20 times at 80% or better.
- **Place map:** it knows "home", plus the name of any other network. Rooms and devices (`smarthome`) are not fed.
- **The video and document order** is recorded when something is learned *after* this change; things learned before it have no order.
- **Skills by analogy** swap only the one word that differs, and only where the steps use it (a site or an app name). Anything else is left to the normal rules.

## Next review (around 22 Dec)
1. Run `tools/tem_replay.py` again and compare next-app accuracy and the day map's accuracy.
2. Read `logs/tem_shadow.jsonl` for families that were confidently wrong.
3. If next-app accuracy stays under 80%, try conditioning on the hour, so the map is the app and the time of day together.
4. Drop any family whose speech you found noisy.
