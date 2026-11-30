# Plan: everything not built yet, what it connects to, and why -- 30 Nov 2026

Written after the live ASH run (33 of 38 cases; the rest were answers arriving a turn late) and the pushes of the knowing gate, GraphStore, "how is X connected to Y", confidence-based confirmation and the digest coverage line.

Rule for all of it (your own, from the coverage commits): **reach by meaning first** (sentence encoder, example sentences, a builder), regex only as a fall back, the language model last. Every item below is one feature or fix, one test, one commit, pushed alone, no attribution, nothing in the diff that is runtime state.

## What is done (the floor the plan stands on)

| Built | Where | Used by (below) |
|---|---|---|
| Meaning router, 17+ labels, honest coverage queue (60 of 119 handlers regex-only, may only shrink) | meaning.py, meaning_more.py, coverage.py, tst_coverage | every new handler adds a label, 4+ seeds and a builder |
| Knowing gate (learn an unknown concept before answering, budgeted, shown with its source; arithmetic excluded) | knowing.py, ambient `_knowing_gate` | S1-S5, L2 |
| GraphStore (one SQLite file: typed edges with provenance, path, around, remove) | graphstore.py | L0-L5, S3, S4, S9, S10 |
| Confirmation by confidence ("Kept: ... say no to drop it" vs "I'm not sure about X") | learnweb.confident | N1, P1, L0 |
| Network layer, background jobs, control layer, dictation, inventory, canrun | net.py, jobs.py, control.py ... | V1-V4, T1-T3 |
| Digest with the coverage percentage (this session) | digest.py | N1 (the number it pushes up) |

## The dependency picture (a thing needs what is above it)

```
                 GraphStore (done)
                      |
      +---------------+----------------+
      |               |                |
 Learned pane L0   Logic engine L1   Study partner needing links (S3 S4 S9 S10)
 (forget / edit)      |                          |
      |        +------+------+                   |
      |        |      |      |                   |
      |       L5     L3     L2 -> L4             Projects C5 (notes, people, constraints C3)
      |      (why) (conflict) (create) (own rules)
      |
 Phrase memory P1 <- tone detector <- feedback words ("thanks", "no, stop")

 Independent of the graph:
   Fast answers N2      <- model streaming, keep-warm, the stop word
   Coverage drafts N1   <- corpus.jsonl (via=model) + the meaning chooser + approve by voice/console
   Study partner S1 S2 S5 S7 <- learned store + video captions
   Video as remote V1-V4    <- control.py keys + youtube captions + media + number-the-screen
   Thinking out loud T1-T4  <- dictation + notes + digest
```

## A. Speed and "the model becomes the filler"

**N2. Fast answers.** Keep the model warm (a no-op request when idle so the first token is not a cold load), stream and speak the first sentence while the rest is generated, and at 12 s say "still thinking -- say stop".
*Why:* the digest shows the slow lines are the ones that went to the model; this makes the unavoidable ones feel short. *Connects:* the speech actuator, the stop word (shut-up handling from this week), the failures log. *Test:* fake streaming model, first sentence spoken before the end, stop cancels.

**N1. The coverage queue shrinks itself.** From corpus.jsonl rows with via=model, find the nearest meaning label (the chooser's score), draft the line as a candidate example sentence and offer it: "I answered 'x' with the model four times; add it to <label>? yes / no". A yes appends to a user seed file the router reads (not source code); a no is kept so it is not offered again.
*Why:* it moves regex-only handlers and model-bound lines to meaning without you writing seeds. *Connects:* meaning.py SEEDS (a loadable extra file), the digest coverage line, the confirmation wording. *Test:* fake corpus gives one proposal; a yes makes the line route by meaning.

**P1. Learned phrasing by tone (not random).** A phrase book keyed by (situation, tone). Situation = the kind of acknowledgement (opening an app, a reminder set, done). Tone = read from the user's line: calm / hurried / frustrated / playful; sarcastic only from context ("oh great" right after a failure) or a label you gave.
The user's next line is the signal: thanks or praise = +1; "no / stop / that's not what I said" = -1. A learned phrase replaces the default only after 3 or more trials in the same (situation, tone) with a clearly positive mean; never when the tone is sarcastic or frustrated; the plain default whenever unsure. Stored beside the graph in state, shown and editable in the Learned pane.
*Why:* it is how rule answers come to sound like you without the model. *Connects:* phrasing.Fresh (its opener rotation becomes the candidate set), the acknowledgements in desktop.py and reminders.py, feelings (tone), L0. *Test:* scripted turns with a fake clock: chosen only after the threshold, never on sarcasm, forgettable.

## B. Seeing and fixing what ASH learned

**L0. A Learned pane (console, and "what did you learn").** One list: lesson, source, confidence, when, Forget, Edit; plus the phrase book from P1. *Why:* you said the confirmation was useless because you could not see what was kept; the spoken "Kept: ..." fixed the sentence, this fixes the place. *Connects:* learnweb.Store, GraphStore provenance, P1, the console UI. *Test:* three lessons give the pane data; Forget removes the lesson and its graph edge.

**F1. Follow-ups carry the last topic.** "Give me an example", "what about the second one" use the last learned or answered concept. *Connects:* followup.py, `_last_why`. *Test:* after "what is a pushdown automaton", "give me an example" is about it.

**F2. "Did you mean" for the other mishearings** (the open/close fix extended to other verbs). *Connects:* misheard.py, phonetic.py.

## C. The logic engine (your 12:47 request: follow logical statements, and create them)

- **L1. A small propositional engine over GraphStore.** Facts and rules ("if the camera is off then I can't see you"), forward chaining, truth table, "is this valid", "what follows". No model. Stored as edges (implies / derived) with their source. Everything else in this section is a view on it, so it is first.
- **L5. Why = proof.** "Why?" after a derived statement prints the chain, through explain.py and `_last_why`.
- **L3. Contradictions.** Two stored facts that cannot both hold are found and asked about; feeds the existing "conflict" wondering.
- **L2. Create statements.** From relations, notes and learned concepts, propose implications and ask yes/no; a yes stores a rule, a no removes it.
- **L4. Constraints as rules.** ASH's own hard rules (no sending without "send it", private windows never read, online only when asked) as rules over its actions, checked before an action: "that would break rule 3, because ...". Connects guard.py, the constitution, control's never-list.
Order: L1, L5, L3, L2, L4.

## D. Study partner (the 10 of ideas-2026-11-30b.md, grouped by what they need)

- Only the learned store and captions: **S1** "what did he just say" (captions near the playback time), **S2** quiz me, **S5** a glossary that builds itself, **S7** notes from the video.
- The graph: **S3** compare X and Y (also the failed 13:17 case), **S4** reading order (prerequisites), **S9** the map of what I know, **S10** correct a link.
- Free moments and the sleep naps: **S6** spaced review (and a study session with focus.py), **S8** recommend a video (online only).
*Why grouped:* S1 / S2 / S5 / S7 ship without the graph, so they come first and give the quickest daily use.

## E. Video as the remote

**V1** like / subscribe / speed / captions as one meaning label `player` (control.py keys). **V2** seek by voice (back ten seconds; to where he explained X, via timestamped captions). **V3** pause while you speak, opt in. **V4 / click by place** "the first video", "the second result", "the longer one": numbered page elements (extension or OCR reading order). *Connects:* control.py number-the-screen, watching.py, youtube.py, media.py. V4 is last because it needs the extension to report element order.

## F. Thinking out loud, words, projects

**T1** fragments said within seconds of each other are joined before ASH answers. **T2** thinking-out-loud mode (quiet, keeps a transcript; "summarise that" gives three points and the open questions; "note that as an idea"). **T3** idea capture: "I want you to be able to X" goes to documentation/requests.md with what ASH can do now; "what have I asked you to add". **T4** "what would that break": the coverage table, the constraints (L4) and the test names for a proposed change.
**C1** pronunciation dictionary (say Iqnaibi right), **C2** a personal lexicon, **C2b** mixed Arabic and English hints. **C3** constraints as a profile (where you live, what arrives, budget) checked on every build or buy suggestion, **C4** build from what is there (salvaged parts), **C5** a project space (notes, to-do, videos, people, constraints, folder).

## Order, and why

1. P1, N2, N1, L0, F1: small, independent, visible in daily use; N1 and P1 move the coverage number. About 3-4 hours.
2. L1, L5, L3, then L2, L4: the logic engine. About 2-3 hours.
3. S1, S2, S5, S7, then S3, S4, S9, S10, S6, S8; V1, V2, V4: the study partner and the remote.
4. T1-T4 and C1-C5 last: they matter, but each touches the speech and notes layers other work is still changing.
Rough total 14-18 hours over several sessions. Each item is its own commit, so any stopping point is a working state.

## Checks every item must pass

- A unit test with fakes, and for anything routed by meaning a line in tests/tst_meaning4.py (an unseen wording reaches the handler) plus a COVERAGE entry (a label, or a JUSTIFY reason).
- A case in tests/live_ash.py when the feature talks to the real model or the real network. The live run is how the arithmetic bug of this session was found.
- The queue of regex-only handlers (60) may not grow.
