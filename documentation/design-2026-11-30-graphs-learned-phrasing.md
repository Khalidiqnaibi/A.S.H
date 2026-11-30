# Two graphs, learned phrasing, learning while answering -- what each would do and how to build it (30 Nov 2026)

You asked four things: (1) a small graph database for relationships and another for the mind -- what would that do; (2) ASH should learn which words people use in response to which situation, by the
speaker's tone, emotion and sarcasm, and use them in its fast (system-1) answers so the language model becomes the filler; (3) when a concept in the question (or a sub-concept) is unknown and it is online, it
should learn it first, show what it learned, ask, then continue the answer -- with any tool, not only the learn rule; (4) the confirmation of learned things is useless because you cannot see what it learned.
(4) is fixed (`b2a9954`: the confirmation shows each item's first sentence and source; "learn about X and tell me what you learned" says it all in the same breath). The rest is below.

## What exists today (so this is not a rewrite)

* **A graph for the mind already exists:** `src/concepts` -- concepts with prototype vectors, weighted synapses, plasticity, sleep (naps strengthen what co-occurs, prune the weak), replay, a causal audit. It is a graph in memory and `state/concepts/graph.json` + `prototypes.npz` on disk.
* **Relationships are in three unrelated places:** `knowledge.json` (people, relation to you, `between` links, roles, terms, facts, habits), `entities.json` (entity attributes and `relations`), the learned store `learned.json` (concept -> summary, source). Plus each episode carries its concepts and the person's mood (`Episode.mood`).
* **Tone is a number, sarcasm is nothing:** the sentiment tool gives one reading per line (stored on the episode), the emotion engine has ASH's own state. There is no detector for sarcasm, no record of tone per phrase.
* **System 1 is rules and fixed sentences** (`phrasing.py`, the answers inside each handler); the model is reached when no rule or meaning takes the line (38 of the 90 corpus lines).

## 1. Two graphs: what that would do

**Recommendation: one embedded store, two graphs on top -- not two database products.** A small SQLite file (stdlib, no service, no install, survives copy to the offline flash drive, merges with the same driver that merges `entities.json`) with tables `nodes(id, kind, label, props)` and `edges(src, dst, type, weight, props, source, at)`. A "graph DB" server (Neo4j) is wrong for a 4 GB laptop that must stay light; an in-memory library (networkx) adds nothing SQLite cannot do at this size (thousands of nodes).

| | **Relationship graph** (symbolic, explicit, confirmed) | **Mind graph** (subsymbolic, learned, forgetful) |
|---|---|---|
| Nodes | person, place, thing, term, project, feature of ASH, source (a video, a page, a note) | concept (prototype vector), episode cluster, emotion/context states |
| Edges | typed and directed: `cousin_of`, `knows`, `part_of`, `is_a`, `learned_from`, `prerequisite_of`, `contradicts`, `compared_with`, `works_on` | weighted, undirected: co-occurrence, activation spread, "said in this tone", causal (predicts) |
| Who writes | you (told, corrected, confirmed), learn-from-web (with source) | experience: plasticity and sleep; decays without use |
| Truth | each edge has a provenance (`said` / `answered` / `learned` / `corrected`) and a time -- what "where did you get that" reads | none: a weight is evidence, not a fact |

What it would do that today's scatter cannot:
1. **Questions that are paths:** "how is Omar connected to the chip project", "what do I know around pushdown automata", "what should I learn before it" (prerequisite edges), "how are logic gates related to my chip idea" -- a bounded breadth-first walk with the edge types spoken as a sentence.
2. **One place for provenance and corrections:** "my brother is not Omar" removes one edge and everything that depended on it is found by walking from it, instead of four files.
3. **The relationship tree you asked for** (13:00, "show me the relationship tree"): a view straight off the table, and "that link is wrong" is a delete.
4. **Facts for the logic engine** (item 19 of the 30): rules and facts are edges; a contradiction is two edges whose types exclude each other; a derived statement is an edge with `source=derived` and the edges it came from (its proof).
5. **The mind graph decides what is worth learning:** a concept with high activation and no relationship-graph node ("pushdown automaton" came up four times, has no definition) is exactly the "knowing gate" below.

Migration: read the existing files into the tables once (a backed-up, dated migration like the name merge), keep the old files as exports for the memory-merge driver, and put the mind graph's save/load behind the same file. No behaviour changes until a feature reads from it.

## 2. Learned phrasing for system-1 answers, conditioned on tone, emotion and sarcasm

The goal as I read it: ASH notices **how people (you, and the words around you) respond in a situation**, keeps the phrasings that worked in that situation and tone, and uses them in its own fast answers, so fewer
things need the model to sound human. Content still comes from rules, the graphs and learned notes; this is the *wording* layer.

**What is learned (a phrase memory, in the same SQLite file):**
`situation = (feature/intent, outcome of the turn, your tone bucket, your emotion bucket, sarcasm flag, time-of-day/session bucket, repair mode on/off)` -> `phrases(text, who said it, count, success)`.
Where the phrases come from: (a) *your own words* in a situation ("alright", "okay cool", "nice one" when something worked; "ugh", "come on" when it did not); (b) words you reply with to what ASH said (a reply that
ends the matter = it landed; a reply that rephrases or says "nevermind" = it did not); (c) a small seed set shipped with ASH so a fresh install is not mute. Every stored phrase has a **safety class** (neutral / warm / playful / blunt) and a **source** ("you said this on 27 Nov").

**How it is chosen (never random):** the situation is looked up; only phrases with enough evidence (seen at least 3 times, success rate above a floor, no repair signal after the last two uses) are candidates; among them the one whose safety class fits the *current* tone wins (warm when you are warm, blunt-short when repair mode is on, nothing playful when you are low or
sarcastic). Less than enough evidence -> the fixed sentence as today -> the model only if no rule took the line. A phrase that gets "nevermind" or a correction twice in its situation is retired.
This is a contextual bandit with a conservative floor, not exploration for its own sake: wrong tone costs more than a bland sentence.

**Tone and emotion of the speaker (inputs):**
* *Text:* the sentiment reading already stored per episode, plus markers (profanity, "bruh", exclamations, repeats, "please").
* *Voice:* the microphone already has the audio. Cheap local prosody features per utterance -- loudness against your running average, speaking rate (words per second from the transcript length and `duration_s`), pitch range (a few lines of numpy autocorrelation) -- no model. Raised and fast with negative words = frustrated; flat and slow = tired.
* *Trend:* the last 10 minutes (`mood_trend` exists), whether repair mode is on, how many cancels. A single line is noisy; the trend is not.

**Sarcasm -- the honest part.** Text-only sarcasm detection is poor, and a small local model would be wrong often. What can be done reliably is to be **conservative and context-based**:
* flag *likely sarcasm* when a positive phrase ("great", "nice job", "smart") arrives right after a failure, a cancel or a wrong answer (the turn record says so), or the line pairs positive words with negative ones ("you're so smart yet so dumb" is *not* sarcasm, it is a mixed complaint -- the mixture is detectable), or the voice is flat while the words are warm;
* when likely, **do not mirror and do not joke**: take the literal-negative reading ("sorry, that wasn't right") -- the cost of misreading sarcasm as praise is high, the cost of misreading praise as sarcasm is a polite apology;
* **learn it from you:** "I was being sarcastic" / "that was a joke" are labelled examples; the flag's rule weights (positive-after-failure, flat voice) are tuned by them per speaker.
Nothing claims certainty; the stored flag is `sarcasm_likely` with its reason ("positive after a wrong answer"), shown by "why did you say that".

**How far this lets the model recede:** it removes the model from *wording* of answers ASH can already compute (greetings, thanks, acknowledgements, errors, small talk after you have said the same kind of thing before) and from *explanations of things already learned* (see 3: a concept's gist is read, not generated). It does not remove it for open-ended reasoning or new content. The measure is the coverage ratio (52 of 90 now) -- each learned phrase and each learned concept moves lines from "model" to "rule", and the digest reports the ratio.

## 3. Learn while answering: the knowing gate

The 28-30 Nov moment: you told it what a pushdown automaton is, it said it didn't know, and it had WiFi and the learn tool. The rule: **before any answer (rule, tool or model), find the concepts the question is about; if one is unknown and learnable, learn it first.**

1. **Find the concepts** in the question: noun phrases (the NER/spaCy pass already runs) plus the mind graph's own match (`net.perceive`); each is checked against the relationship graph, the learned store, the notes and the offline pack.
2. **Unknown = not found in any, and the mind graph's best match below a threshold** (it does not "feel" like anything known). Sub-concepts: for a *learned* concept, its gist's key terms that are themselves unknown are candidates one level down (limit depth 1).
3. **Gate:** online (net.online), not private, not asked in the last hour and refused, at most 2 concepts per turn, never for people's names or private things, never for a question about ASH itself. Offline: queue and say so (exists).
4. **Learn by the existing method** (`learnweb.learn`: your history first, then the web with the relevance check and ad filter, then the pack) on a job, with an acknowledgement ("I don't know *pushdown automaton* yet -- looking it up").
5. **Show, then continue.** What was learned is *spoken as its gist and source* (the fix just pushed), and the answer **continues in the same turn using it** (the gist goes into the model's prompt, or the answer is composed from it directly for "what is X"). The confirmation is not a blocking question (below).
6. **Works for the model too:** the model path gets the same pre-step -- the concepts of the question are resolved before the prompt is built, so the model is handed the learned gist instead of guessing. This is also what makes the model a *filler*: on a known concept it has the facts.

## 4. Confirmation that is worth giving

Today (before this change) it printed names only, so "yes" meant nothing. Now it shows the gist and source. Next steps so that it never wastes your attention:
* **Confidence decides whether to ask.** High (the source is an encyclopaedia lead and the concept's words appear in it, or the pack, or your own notes): *kept, said once, undoable* ("Kept: ... Say 'no' to drop it" -- the default is keep). Low (a web snippet from a generic search, short, shares few words): *asked first*, with the gist, before keeping.
* **A Learned pane in the console** (and "what did you learn today"): each item with its text, source, time, a Forget and an Edit; so the review is something you can do when you want, not a yes/no under pressure.
* **Pipes show it too** ("learn about X and tell me what you learned" is fixed; the same for "learn from this video, then summarize it" -- the learn stage's text is the pipe's result).
* A "no" says what it dropped and offers to try another source.

## Order I would do it in

1. **Confirmation by confidence and the Learned pane** (small; builds on what was pushed).
2. **The knowing gate, rule path first** ("what is X" / "explain X" / any question with an unknown concept: learn -> show -> answer), then the model's pre-step.
3. **The SQLite graph layer with provenance** and the migration; the relationship tree view; paths ("how is X connected to Y").
4. **The phrase memory**, starting with acknowledgements and errors (the highest-volume, lowest-risk), tone buckets from text + trend first; voice prosody and the sarcasm flag after, learned from your labels.
5. **The logic engine over the relationship graph** (facts, rules, contradiction, proof) -- the thing you asked for at 12:47 -- once the graph exists.

Each new request path gets a meaning label with example sentences first (the coverage rule), and a test that the line reaches it without the model.
