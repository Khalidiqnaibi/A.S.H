# Making the concept mind the thing that drives the rest -- design, 1 Dec 2026

You asked: how can the concept mind become the main thing, so ASH understands what it is doing, asking and answering, and can hold a conversation about it -- and why did the hypothesis conversation today get nothing useful, from the rules or from the model.

## 1. What happened at 14:54-15:17 (the hypothesis), line by line

| You | ASH | What went wrong |
|---|---|---|
| "I believe ... my conspiracy theory, that LMs, or really the idea of a neural network, is the most inefficient way to solve a problem ever." | "I don't know *really the idea* or *most inefficient way* yet -- looking it up first." then "What the web gave ... was not about it" | The knowing gate read a **statement of belief** as a question and looked up two junk phrases. Nothing in ASH recognised the real concepts: neural network, LLM, efficiency, problem-solving. |
| (same line, second pass) | "I don't know how to change your conspiracy theory, but I can continue our conversation." | The model was asked to *act* on a thing that was never a request. |
| "My idea is that we need a better neural network that is a simulation of the human neurons" | "I see. Let's focus on refining your ideas." | A generic filler. No neuron, simulation, biology, neuromorphic, spiking network, or cost-per-operation was mentioned anywhere. |
| "What do you think?" | "You told me *Video: The 7 Levels of Logical Thinking* (yesterday)." | The recall door matched a title by word overlap; the thread of the last two minutes was not what "what do you think" meant. |
| "What do you think about my idea and my conspiracy theory?" | "I see. Let's focus on refining your ideas." (same canned line) | No state: it said the same thing for a different question. |
| "What do you remember about my conspiracy theory about the neural network?" | one rule answer: your own sentence read back | True, but it is a quote, not memory of an idea. |
| "What do you think about my conspiracy theory about the neural networks?" | "I don't know if I can provide a meaningful response to that." | Then "Why?" -> "I had no rule or tool for that, so ..." |
| "Give me an example" (after matrix multiplication) | "Your glossary (6 terms)..." | Follow-up carried no topic. |
| "What can you tell me about your memory structure?" | "CPU at 22%, memory at 67% ..." | The question has the concept *memory* in it; it was answered as the machine's RAM. |

## 2. What the mind is today (from the code and state/concepts/graph.json)

- 98 concepts, 4,421 synapses, 10,377 sleep cycles. **72 are "grown", and none has a name** (`label` is empty): each is a *cluster of sentences* whose `seed_text` is a raw utterance ("The user likes marvel movies.", "switched to Windows PowerShell", "At what port are you on"). The other 26 are intents and ASH's own rules.
- It is wired to three things (bindings.py): a **proposer** at the Executive board (deliberately weighted below the embedding classifier), **memory recall** by spreading activation (memory_router.py), and the **latent** the predictor uses. Two of these three decide things ASH does; **none of them reaches the language model, the answer builders, or the conversation.** System 2's prompt does not contain a concept.
- So the mind is a router and a recall index over *sentences*. It does not know what a neural network is, that "efficient" is a property, or that your idea is a claim *about* a neural network. It cannot, because nothing in it is a subject.
- Beside it: GraphStore (typed, confirmed relations with provenance, 30 Nov), the learned store (lessons with sources), notes, people, glossary. They do not share nodes.

## 3. The principle

**Understanding = every line becomes a Reading first, and everything else is chosen from the Reading.**
A Reading is small and explicit:

```
Reading
  act        question | command | statement | hypothesis | feeling | correction | answer-to-ASH | chatter
  about      [concept nodes, resolved: "neural network", "LLM", "efficiency", "human neuron", "simulation"]
  stance     who holds it (user believes / asks / doubts), polarity, strength  -> a claim node
  focus      the concept the line is mainly about; carried from the last turn when the line points back ("it", "that", "give me an example")
  gaps       concepts it mentions that the mind has no definition for
  ask        what ASH needs from you, if anything (a missing slot, an ambiguity)
```

Today the same decisions are made by eleven handlers each with its own regex or seed list, so "what ASH is doing" is not a thing anyone holds. With a Reading, the **why** ("why did you do that") is simply the Reading plus the choice made from it, and the **don't answer a statement as a question** and **don't look up the junk phrases** bugs become impossible by construction (an act of `statement`/`hypothesis` never enters the lookup gate; the gate only gets `gaps` that are concept-shaped).

## 4. Architecture: one Mind in the middle, the rest are organs

```
 hear / see / screen -> COMPREHEND (Reading) -> MIND  <-->  learned store, GraphStore, notes, people
                                                 |
        +----------------+-----------------------+----------------+
        |                |                       |                |
     ROUTE            BRIEF                   DIALOGUE         LEARN
  (which organ:     (what the model        (what to say       (what to take in:
   tool / rule /     or a rule is told:     next, what to      define gaps, grow and
   answer builder)   focus, definitions,    ask, what to       name concepts, link,
                     your stance, related,   offer)             consolidate)
                     contradictions, gaps)
```

- **Mind facade** (one class, `mind.py` in daemon already exists for the Mind page; the facade sits above the concept net, GraphStore and the learned store): `read(line) -> Reading`, `focus`, `brief(topic) -> Briefing`, `know(topic) -> parts`, `learn(gaps)`. All eleven "what do you know/remember/think" doors call `brief`, which is the morning's front-desk item, done properly.
- **Concept nodes become named subjects.** A concept has: a label (the noun phrase), a gloss (one line, from the learned store or the web), aliases (what you called it), kind (idea, thing, person, tool, claim), edges (is-a, part-of, causes, contrasts, supports, contradicts, prerequisite) with provenance. The 72 unnamed clusters get names by a sleep pass (the most central noun phrase of their exemplars; junk like "At what port are you on" is dropped or merged into the topic it is about: "port").
- **Statistical and symbolic halves stay separate but linked.** The concept net (prototype vectors, synapses) answers "what is this line close to" and decays; GraphStore holds what was *said and confirmed*. A concept node id is shared; promotion from candidate to confirmed is the "Kept: ... say no to drop it" step that already exists. (This is the earlier two-graph design, with the missing link between them.)
- **Routing stays an experiment, not a switch.** The classifier-over-meaning route and the concept proposer already compete at the board. The replay corpus (every real journal line through the whole router, built on 30 Nov) is the referee: the concept route gains weight only for labels where it beats the rules on replay. Replacing the habit path outright is the mistake bindings.py itself warns against.

## 5. What the model gets (this is what would have fixed 15:00-15:17)

The model is the filler, so it must be handed what the mind holds, in a fixed shape (a Briefing), and be told not to invent what the mind lacks:

```
[Conversation: the user is thinking aloud about a hypothesis; ASH should engage with it, not act on it.]
[Claim, user's (strong belief): "neural networks / LLMs are the most inefficient way to solve problems".
 Related claim: "a simulation of human neurons would do better".]
[What ASH holds: neural network (learned 1 d ago: ...), matrix multiplication (learned: ...), logic gates ...]
[What ASH does not hold: biological neuron model, neuromorphic computing, spiking network, energy per operation.
 It may offer to look these up; it must not claim knowledge of them.]
[Ask at most one question. Name one thing that supports the claim, one that cuts against it.]
```

The answer then names the neighbours of the idea (spiking networks, neuromorphic chips, Hodgkin-Huxley models, the roughly 20 W the brain runs on against the power of a GPU cluster) *because the gap list asked the learn tool for them first*, instead of "Let's focus on refining your ideas".

## 6. The ideation / hypothesis mode (your second point)

When the act is `hypothesis` (belief words + a claim about concepts) ASH does five things, each from the Mind, each with a plain label:
1. **Restate it as a claim with its parts** ("You're saying: A) current neural networks are inefficient; B) the cause is how they are built; C) a neuron-level simulation would be better. Right?") -- one yes fixes the stance.
2. **Name its assumptions** ("this assumes efficiency means energy per operation, not accuracy per parameter -- which?").
3. **Bring the nearest known work** (from the learned store and a budgeted online learn of the `gaps`: neuromorphic computing, spiking neural networks, brain simulation projects), with sources.
4. **Support and challenge**: one known fact for, one against, each tagged with where it came from.
5. **Offer the next move**: a test you could do ("measure joules per inference for X and Y"), a reading order (S4), "save it as a project" (C5), or "I'll watch for it" -- and keep the claim, with its status (open / supported / challenged), in the graph so the next day "what do you remember about my idea" returns the claim, its parts and what was found, not the quote.

## 7. The conversation (your first point)

A thread has a **topic stack** of concepts (the working memory the brain already keeps as `context_concepts`, made visible), and a **dialogue move** is chosen from (Reading, thread): answer, clarify, offer, challenge, recap, drop. Rules for asking, so it is never a quiz:
- ask only when the Reading's `ask` is not empty (a missing slot, two readings that tie, a topic-less "what do you know") and never twice in a row;
- a question offers the choices it found ("I hold 3 things you taught me, 2 notes, 37 pages about myself -- which?");
- it carries the focus: "give me an example", "what about the second one", "why" are resolved against the stack (today: the glossary, a quote, a CPU reading).

## 8. Phases (each is a commit that works alone; the replay of 14:54-15:17 is the test of the whole)

| Phase | What | Fixes of today | Size |
|---|---|---|---|
| M0 | Name the 72 grown concepts, drop the junk ones, store gloss + aliases | `label` empty; clusters of raw sentences | 1-2 h |
| M1 | `comprehend.py`: Reading (act, about, stance, gaps), journaled and shown in "why"; the knowing gate takes only `gaps` and never a statement/hypothesis | looking up "really the idea"; "Good luck"; why that explains the user's yes | 3 h |
| M2 | Focus / topic stack as a first-class thing; follow-ups, "it", "that", "give me an example", "why" resolve against it | glossary for "give me an example"; "what do you think" -> a video title | 2 h |
| M3 | `brief()`: the Briefing is built from the Mind and put into System 2's prompt (and used by rule answers) | the canned "I see. Let's focus on refining your ideas." | 3 h |
| M4 | Hypothesis mode (the five steps) + claims in the graph with status | the whole 14:54 conversation; "what do you remember about my idea" | 4 h |
| M5 | Dialogue manager: ask/offer/challenge/recap with the never-twice and one-question rules; the memory front desk (11 doors -> `brief`) | "what do you know" -> the manual; "memory structure" -> CPU | 4 h |
| M6 | Concept route weighted per label by replay evidence; concept nodes shared with GraphStore | routing by understanding, not wording | 3 h |
| M7 | Learning loop: gaps are defined online (budgeted), relations are read from learned text, sleep names and merges clusters | the mind keeps growing in *subjects* | 3 h |
About 23 hours; M0-M3 (9 hours) is the part that makes the next day's conversation feel different.

## 9. How it is tested (new ways of testing)

- **The 14:54-15:17 replay** with a fake model that echoes its prompt: the prompt must contain the claim, the gap list and the "do not invent" line; the answer to "give me an example" must be about the neural-network thread; no look-up may fire on the belief statement.
- **Reading table tests**: 60 real lines of 28 Nov - 1 Dec with the act, focus and gaps written by hand; the table may only get longer.
- **Comprehension property**: for every handler in the coverage table, the Reading's `about` of its seed sentences contains the handler's own concept (so a rule can never again be reached by wording the mind does not understand).
- **Live ASH** case for the hypothesis (real model, real web for `gaps`), checked for: names a neighbour concept, asks at most one question, does not say "I don't know how to change your theory".

## 10. What this does not claim

The mind will not "understand" in the human sense; it will hold named subjects, who said what about them and with what confidence, and use that to decide, ask and brief. The language model still does the wording. The gain is that the model is given what the mind knows and told what it does not, instead of a bare sentence and the last few lines. Nothing in this is built yet; M0 is the first commit.
