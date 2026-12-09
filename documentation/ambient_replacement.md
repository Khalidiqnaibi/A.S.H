### 1. Core Idea: Multi-Type Soft Activation + State Context

Instead of an atomic statement mapping to **one exclusive bucket** via an `if/elif` chain, every registered **type/aspect** produces a **confidence/activation score** $a_t \in [0, 1]$ for that atomic input:

$$a_t = \text{clamp}\Big(w_{\text{emb}} \cdot \text{sim}(x, P_t) + \text{state\_bias}(t, \text{state}) + \text{guard\_delta}(t, x, \text{state}),\; 0,\; 1\Big)$$

* **Semantic match ($\text{sim}(x, P_t)$):** Embedding similarity of the atomic input $x$ against type $t$'s **type definition + rule/behavior anchors** (what the type means *and* when/how it applies).
* **State modulation ($\text{state\_bias}$):** Adjusts each type's activation dynamically based on live runtime state—for example:
* If ASH just had errors, high memory usage, or a slow model turn, **status** gets lifted on *"how are you"* / *"how's it going"*.
* If `_study_quiz`, `_forget_pending`, or `_pending` is open, **reply/confirmation** gets lifted.
* If the user is in a call/game/focus/quiet state, **proactive/chatty** types are dampened while **control/status** types stay accessible.


* **Resulting representation:** Not a single winner, but a **scored set / top-$k$ types** (e.g., `[("question", 0.84), ("status", 0.76), ("greeting", 0.68)]`), where multiple types can be active at once.

---

### 2. Registry Design for Atomic Types

Each entry in the `TypeRegistry` defines a **type/aspect** and how it participates in a response:

* **`name`**: e.g., `greeting`, `question`, `status`, `command`, `memory_query`, `feedback`, `brain_fallback`.
* **`anchors`**: Short descriptions of the type's meaning, intent, and rule conditions (embedded once at init/reload using `chooser_embed`).
* **`state_fn(state)`**: Returns a state-dependent score adjustment (and optional eligibility/veto) from current runtime state.
* **`contribute(x, score, ctx)`**: Produces a **response contribution** (a line, fact, slot/hint, or routing directive) rather than assuming it is the *only* handler that will ever speak.
* **`priority` & `blendable**`: Controls whether a type can merge/layer into a combined reply (`greeting` + `status` + `question` answer) or must run standalone/exclusive.

---

### 3. How to Respond Based on the Active Types

Once all types are scored for the atomic input, how you respond depends on **which types clear the threshold and how they relate**:

1. **Multi-aspect blend (overlapping types above threshold):**
* Example: *"how are you"* scores high on `greeting`, `status`, and `question`.
* Instead of picking *only* a canned greeting or *only* a system dump, combine what's relevant to the current state: a brief greeting + real current status/mood/health if notable + answering/inviting the question naturally.


2. **Primary + modifier (main action/answer + secondary aspect):**
* Example: a request/question that also carries `feedback`/frustration or `brevity`/repair state—the main handler answers, while state/modifier types shape tone, length, or whether a note is logged.


3. **Ambiguous / close top-$k$ (no clear separation between competing types):**
* If two distinct action/query types score similarly and can't both be satisfied cleanly, ask a short disambiguating question or attach the top candidate hints to the brain/model context.


4. **Low confidence across specialized types:**
* Fall back cleanly to the general brain/LLM path (`brain.think()`), passing along any high-scoring hints or state notes as context rather than forcing a rigid rule match.



---

### 4. Wiring This Into `AmbientRuntime`

* **Keep `response_sink` as the single finalizer:** Let type contributors return structured pieces/directives (text, pathway/outcome hints, metadata) that merge into one reply before `response_sink` runs your existing grounding, repeat-guard, speech/TTS, and logging checks—so you don't get duplicate or fragmented utterances.
* **Snapshot `state` once per handled event:** Build a small read-only state view (`busy`, `mood`/`repair`, `errors`, `mem_pct`, `active_prompts`, `recent_turn`) once when handling the atomic event so all type `state_fn` checks see a consistent picture.
* **Use top-$k$ logs as your tuning loop:** Log `(top_k_types_and_scores, state_snapshot)` on turns so you can adjust anchor wording and `state_bias` curves empirically without brittle regex patches.