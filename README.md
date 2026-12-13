# A.S.H

A personal assistant that lives on your own computer. It listens, watches your screen when you let it, remembers you, opens your apps, answers questions about your day and about itself -- and
it does nearly all of that **without a language model**. Rules, memory and small local classifiers decide and act; the language model is the very last thing it asks, for what nothing else can answer.

* **Local.** Nothing leaves your machine unless you turn a feature on. The internet is optional; everything core works offline.
* **Private by switch.** `privacy on` stops it looking and listening. `mute` turns the microphone off. “What can you see right now?” tells you the truth.
* **Yours.** It starts with an empty memory and learns you from use. Your memory stays in your folder.

---

## 1. Install

You need **Python 3.10 - 3.12** and (recommended) **[Ollama](https://ollama.com)** for the language model.

```bash
git clone https://github.com/Khalidiqnaibi/A.S.H.git
cd A.S.H
python -m venv .venv
.venv\Scripts\activate                     # Linux / macOS:  source .venv/bin/activate
pip install -r requirements.txt            # the brain, the memory, the console
python -m spacy download en_core_web_sm    # the name-finder (one time, ~12 MB)
```

Smaller torch (CPU only, ~200 MB instead of ~2.4 GB), if you have no GPU -- run this *before* the line above:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### The voice (optional, local)

```bash
pip install --no-deps kokoro-onnx==0.5.0
mkdir models
curl -L -o models/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
curl -L -o models/voices-v1.0.bin  https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
```

### Ears, eyes, screen and PC control (all optional)

```bash
pip install -r requirements-daemon.txt
```

Every one of those is optional. ASH runs without any of them and just perceives less; `python ashd.py --check` lists what is on and what is missing.

### The language model

```bash
ollama pull mistral        # a plain, non-reasoning model works best
```

ASH talks to Ollama at `http://127.0.0.1:11434` by default. To use another model or backend set `ASH_LLM_MODE` (`ollama`, `openrouter`, `local`) and `OLLAMA_MODEL`. With no model at all, ASH
still routes, remembers and acts; it only stops putting answers into words for open questions.

---

## 2. Run it

```bash
python ashd.py            # start ASH (the always-on daemon). First run writes daemon.json with defaults
python ashctl.py status   # talk to the running daemon: what is on, what it is doing
python ashctl.py pause    # privacy: stop looking and listening, at once
python ashctl.py mute     # stop speaking
```

ASH opens a small **console** window (a chat box and its face). Type to it, or turn on the microphone and say its name: *“Ash, what time is it?”*

First things to try:

| Say | What happens |
|---|---|
| `open chrome` · `switch to discord` · `minimize it` | controls your apps, and checks they really opened |
| `remember Lieth is my friend` · `who is Lieth?` | keeps people and facts; answers from them |
| `remind me in ten minutes to stretch` | reminders, timers, alarms |
| `what model are you running?` · `what can you see?` | answers from its live state, never a guess |
| `find my lease, summarize it, then save it as a note` | chains steps like a Unix pipe (`call that lease check` keeps it) |
| `from Google, learn how to make a thumbnail` | breaks it into concepts, reads the web, keeps each as a skill |
| `what can you do?` · `how do I teach you something new?` | answers from its own capability list |
| `check my memory` · `clean up my memory` · `undo the cleanup` | audits and tidies what it has kept (backup first) |
| `never mind` · `shh` | stops what it is doing |

You do not need exact wording: ASH reads what you *mean* (it asks “Did you mean ...?” when unsure, and learns your phrasing from your yes or no).

---

## 3. How it works

```
 what you say / type / what it senses
              |
   +----------v-----------+    cheap, confident, reversible?   +--------------------+
   |  rules and tools     |----------------------------------->|  do it, say it     |
   |  (hundreds, ordered) |                                    +--------------------+
   +----------+-----------+
              | not a rule?
   +----------v-----------+   by meaning, not by wording
   |  meaning + chooser   |   sentence encoder picks the feature -> runs its own rule
   |  "Did you mean ...?" |   (yes/no teaches it your wording)
   +----------+-----------+
              | still nothing?
   +----------v-----------+
   |  memory, its own     |   facts about itself, your notes, what it learned
   |  record, capabilities|
   +----------+-----------+
              | only if nothing above could answer
   +----------v-----------+
   |  the language model  |   the narrator, last. Its answer is checked: it may not claim
   +----------------------+   to have done, seen or remembered what ASH did not.
```

* **Brain-first.** `src/brain/` routes each sentence; `src/daemon/` has one module per feature; the model only phrases what is left. Replies that claim an action that did not happen
  (“I opened Chrome”, “I can see you”, “I remember you said ...”) are replaced with the truth.
* **Layered memory** (`src/memory/`): *core* (ASH's manual and rules), *entity* (people and things), *episodic* (what happened). A nightly “sleep” pass consolidates and prunes.
  `check my memory` / `clean up my memory` keep it free of junk, with an undo.
* **Concepts** (`src/concepts/`): ideas that keep coming up are linked when they appear together, so related things surface together.
* **Senses and actuators** (`src/senses/`): microphone (local Whisper), screen (OCR), camera, window titles, battery and memory; and the things it can do -- open apps, media keys, clipboard.
  Anything that changes your machine is **dry-run until you switch it on**, and everything is behind a fake in the tests.
* **Pipes** (`src/daemon/nlu/pipeline.py`): steps (find, search, read, summarize, note, ...) are chained; each stage declares what it takes and gives; a plan that changes something is read back once.
* **The face** (`src/face/`): an animated face that reacts to what is happening. `python ashctl.py face happy` triggers one.

* **Offline knowledge pack** (`knowledge/*.json`): when there is no internet (or a search comes back empty), “learn how to ...” falls back on short entries that ship with ASH -- add your own as `[{"title", "aliases", "text"}]` in that folder, or point `ASH_KNOWLEDGE_DIR` at another.

Deeper reading: [documentation/ASH-reference.md](documentation/ASH-reference.md) -- every feature, with its settings and tests.

---

## 4. Your data

ASH keeps its memory in the folder it runs from (`entities.json`, `episodic_memory.jsonl`, `state/`), or in `ASH_MEMORY_DIR` if you set it. **A fresh clone has none of it** -- it starts empty and
learns you from use; only `core_memory.json` (ASH's own manual) ships with it. None of it is ever committed (see `.gitignore`).

To start over: close ASH, delete `entities.json`, `episodic_memory.jsonl` and the `state/` folder, and start it again. To back it up, copy those same files.

---

## 5. Testing, offline and service installs

```bash
python tests/run_all.py                 # every test, with a summary (they never touch your memory or your machine)
python tests/tst_capabilities.py        # one of them
```

* **No internet at all?** `offline/` builds a flash drive that installs ASH on an air-gapped machine -- see [offline/OFFLINE_README.md](offline/OFFLINE_README.md).
* **Start with the computer?** `deploy/` has a Windows Task Scheduler script, a systemd unit and a launchd plist.

## License

See [LICENSE](LICENSE).
