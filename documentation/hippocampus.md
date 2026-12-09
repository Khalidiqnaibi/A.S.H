You can build a working **Tolman-Eichenbaum Machine (TEM)** today using standard neural network and associative-memory primitives, though making it accept **any pattern**, **switch effortlessly between domains**, and treat **inputs and outputs interchangeably as a black box** requires strict interface engineering rather than magic [[05:58](https://www.youtube.com/watch?v=cufOEzoVMVA&t=358)], [[20:53](https://www.youtube.com/watch?v=cufOEzoVMVA&t=1253)].

As explained in Artem Kirsanov's *Can We Build an Artificial Hippocampus?* (`[http://www.youtube.com/watch?v=cufOEzoVMVA](http://www.youtube.com/watch?v=cufOEzoVMVA)`), TEM frames learning as **next-observation prediction** from sequences of observations and actions [[03:19](https://www.youtube.com/watch?v=cufOEzoVMVA&t=199)]:

* **Position module (structural / "where" path):** Tracks location purely from actions via **path integration**, learning transition rules (such as closing loops on a 2D grid or traversing kinship relations like *sister -> daughter -> uncle*) without seeing sensory labels [[06:36](https://www.youtube.com/watch?v=cufOEzoVMVA&t=396)], [[09:07](https://www.youtube.com/watch?v=cufOEzoVMVA&t=547)].
* **Memory module (associative / "what + where" binding):** Stores conjunctions of structural position and sensory observation so it can retrieve an observation from a position or infer a position from a sensory cue [[07:40](https://www.youtube.com/watch?v=cufOEzoVMVA&t=460)], [[08:27](https://www.youtube.com/watch?v=cufOEzoVMVA&t=507)].
* **Emergent structure & Transformer link:** Minimizing prediction error across varied environments produces grid-like, boundary, object-vector, place-like, and splitter-like units without hardcoding them [[14:00](https://www.youtube.com/watch?v=cufOEzoVMVA&t=840)], [[15:19](https://www.youtube.com/watch?v=cufOEzoVMVA&t=919)], [[16:28](https://www.youtube.com/watch?v=cufOEzoVMVA&t=988)], [[17:17](https://www.youtube.com/watch?v=cufOEzoVMVA&t=1037)], and TEM shares deep structural ties with Transformer attention and associative memory [[20:53](https://www.youtube.com/watch?v=cufOEzoVMVA&t=1253)].

---

### How to Realistically Build It

1. **Define a sequence generator with relational structure:** Generate episodes of `(observation_t, action_t, observation_{t+1})` across many distinct graphs or environments (grids, trees, mazes, relational tables) [[03:19](https://www.youtube.com/watch?v=cufOEzoVMVA&t=199)], [[09:07](https://www.youtube.com/watch?v=cufOEzoVMVA&t=547)]. The system only learns reusable structure if observations follow underlying transition regularities rather than pure random noise [[05:37](https://www.youtube.com/watch?v=cufOEzoVMVA&t=337)].
2. **Separate slow structural weights from fast episode memory:**
* Train a **transition / position network** (or recurrent/Transformer block) across many environments so it learns general relational movement rules [[05:53](https://www.youtube.com/watch?v=cufOEzoVMVA&t=353)], [[10:44](https://www.youtube.com/watch?v=cufOEzoVMVA&t=644)].
* Maintain an **episodic associative memory** (such as a fast Hebbian matrix, key-value slot buffer, or in-context attention state) that binds new sensory tokens to inferred positions within an episode without overwriting general rules [[08:00](https://www.youtube.com/watch?v=cufOEzoVMVA&t=480)], [[20:53](https://www.youtube.com/watch?v=cufOEzoVMVA&t=1253)].


3. **Train with next-step prediction loss:** Supervise the model to predict the next sensory token (and optionally reconstruct the current token/position), forcing internal representations to compress structural regularities [[05:14](https://www.youtube.com/watch?v=cufOEzoVMVA&t=314)], [[05:45](https://www.youtube.com/watch?v=cufOEzoVMVA&t=345)].
4. **Benchmark sample efficiency against a lookup table:** Test on unseen environments or unseen edges in a known graph—true structural generalization shows up when accuracy scales with **nodes/states visited** rather than requiring every `(state, action)` edge to be memorized [[11:50](https://www.youtube.com/watch?v=cufOEzoVMVA&t=710)], [[13:07](https://www.youtube.com/watch?v=cufOEzoVMVA&t=787)].

---

### Making It Generalized, Switchable, and Interchangeable

#### 1. Can any pattern be input?

Yes, **provided any pattern can be tokenized or embedded into a sequence/graph** and contains **reusable relational structure** [[05:37](https://www.youtube.com/watch?v=cufOEzoVMVA&t=337)], [[09:07](https://www.youtube.com/watch?v=cufOEzoVMVA&t=547)]. Audio frames, time-series windows, text tokens, sensor readings, or symbolic graph nodes all work once mapped into a common embedding dimension. Completely unstructured or stateless random sequences have no relational geometry to compress [[05:37](https://www.youtube.com/watch?v=cufOEzoVMVA&t=337)].

#### 2. Can it easily switch between patterns?

Yes, **if episode-specific bindings are isolated in fast memory/context** while slow weights hold general transition priors [[02:31](https://www.youtube.com/watch?v=cufOEzoVMVA&t=151)], [[08:00](https://www.youtube.com/watch?v=cufOEzoVMVA&t=480)]. Switching to a new environment or pattern then means resetting or scoping the fast associative memory and feeding new observations. However, switching across **fundamentally different transition algebras** (for example, 2D spatial grids vs. hierarchical trees vs. non-stationary state machines) works reliably only if those structural families were represented during training.

#### 3. Can input and output be used interchangeably as a black box?

**Partially—with a standardized I/O adapter, not raw wire-swapping.** TEM already has natural symmetry in associative retrieval: given position, it can predict sensory content; given sensory content, it can infer position [[08:27](https://www.youtube.com/watch?v=cufOEzoVMVA&t=507)]. To expose a uniform "black-box" interface where any port can act as input query or output prediction:

* **Use a shared latent embedding bus:** Route every external channel through a learned encoder/decoder projection into a fixed-width latent vector space so the core engine never depends on raw sensor width or modality.
* **Explicitly tag transitions vs. observations:** A black box still needs a way to distinguish *what changed / what step was taken* (an action or transition signal) from *what was observed* (a state/content signal), or else infer transitions from paired consecutive states `(s_t -> s_{t+1})`.
* **Expect cold-start adaptation:** If you suddenly swap which channel is predicted or change signal rates without retraining or adapting the projection heads, prediction error will spike until the associative memory and readout heads align with the new I/O contract.