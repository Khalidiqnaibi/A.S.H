"""
src/daemon/devices/doctor.py

"Is ASH set up right?" -- what is missing on this machine and the exact command that fixes each. A new user's first hour is mostly this: a Python package, the spaCy model, an Ollama model that was never
pulled. `python ashd.py --check`, `python ashctl.py doctor` and "check your setup" all give the same answer.

    run(probes=None)       [Check(name, ok, detail, fix, need)]   probes are injectable (tests); the defaults look at this machine, once, and change nothing
    report(checks)         the text for a terminal
    say(checks)            one spoken sentence
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

CORE = [("numpy", "numpy==1.26.4"), ("requests", "requests"), ("psutil", "psutil"), ("sentence_transformers", "sentence-transformers==2.6.1"), ("transformers", "transformers==4.38.2"),
        ("spacy", "spacy==3.8.11"), ("torch", "torch"), ("flask", "flask")]
OPTIONAL = [("faster_whisper", "faster-whisper", "local speech-to-text (the microphone)"), ("sounddevice", "sounddevice", "the microphone"), ("cv2", "opencv-python", "the camera"),
            ("mss", "mss", "fast screenshots"), ("rapidocr_onnxruntime", "rapidocr-onnxruntime", "reading the screen"), ("webrtcvad", "webrtcvad", "telling speech from noise"), ("pyautogui", "pyautogui", "keyboard and mouse control"),
            ("pyperclip", "pyperclip", "the clipboard"), ("kokoro_onnx", "kokoro-onnx==0.5.0 (with --no-deps)", "ASH's voice")]


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    fix: str = ""
    need: bool = True                 # False: optional -- ASH runs without it


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _spacy_model(name: str = "en_core_web_sm") -> bool:
    try:
        import spacy.util
        return bool(spacy.util.is_package(name))
    except Exception:
        return False


def _ollama(url: str, timeout: float = 2.0) -> Optional[List[str]]:
    """The model names Ollama has, or None when it is not reachable."""
    import urllib.request
    base = re.sub(r"/api/.*$", "", url or "http://127.0.0.1:11434/api/chat")
    try:
        with urllib.request.urlopen(base + "/api/tags", timeout=timeout) as r:
            return [str(m.get("name", "")) for m in (json.loads(r.read().decode("utf-8", "ignore")).get("models") or [])]
    except Exception:
        return None


DEFAULT_PROBES: Dict[str, Callable[..., Any]] = {"module": _has_module, "spacy_model": _spacy_model, "ollama": _ollama, "python": lambda: sys.version_info[:3]}


def run(probes: Optional[Dict[str, Callable[..., Any]]] = None, env: Optional[Dict[str, str]] = None) -> List[Check]:
    pr = dict(DEFAULT_PROBES, **(probes or {}))
    env = os.environ if env is None else env
    out: List[Check] = []
    v = pr["python"]()
    out.append(Check("Python 3.10 - 3.12", (3, 10) <= tuple(v[:2]) <= (3, 12), ".".join(str(x) for x in v[:3]), "install Python 3.11 from python.org and make a new virtual environment"))
    missing = [pip for mod, pip in CORE if not pr["module"](mod)]
    out.append(Check("core packages", not missing, "all present" if not missing else "missing: " + ", ".join(missing), "pip install -r requirements.txt"))
    out.append(Check("spaCy name model (en_core_web_sm)", bool(pr["spacy_model"]()), "", "python -m spacy download en_core_web_sm"))
    url = env.get("OLLAMA_URL", "http://127.0.0.1:11434/api/chat")
    model = env.get("OLLAMA_MODEL", "mistral:latest")
    mode = env.get("ASH_LLM_MODE", "ollama")
    if mode == "ollama":
        names = pr["ollama"](url)
        if names is None:
            out.append(Check("Ollama running", False, f"nothing answered at {url}", "install Ollama from ollama.com, start it, then:  ollama pull " + model.split(":")[0], need=False))
        else:
            have = any(n == model or n.split(":")[0] == model.split(":")[0] for n in names)
            out.append(Check(f"language model ({model})", have, "ready" if have else "Ollama is running but does not have it", "ollama pull " + model.split(":")[0], need=False))
    for mod, pip, why in OPTIONAL:
        if not pr["module"](mod):
            out.append(Check(f"optional: {why}", False, f"{mod} is not installed", "pip install " + pip, need=False))
    return out


def report(checks: List[Check]) -> str:
    lines = ["ASH setup:"]
    for c in checks:
        lines.append(f"  [{'ok' if c.ok else ('--' if not c.need else 'XX')}] {c.name}" + (f" -- {c.detail}" if c.detail else ""))
    todo = [c for c in checks if not c.ok]
    if todo:
        lines.append("To fix:")
        for c in todo:
            lines.append(f"  {'(optional) ' if not c.need else ''}{c.name.replace('optional: ', '')}: {c.fix}")
    else:
        lines.append("Everything needed is in place.")
    return "\n".join(lines)


def say(checks: List[Check]) -> str:
    bad = [c for c in checks if not c.ok and c.need]
    soft = [c for c in checks if not c.ok and not c.need]
    if not bad and not soft:
        return "My setup is complete: everything I need and everything optional is in place."
    parts = []
    if bad:
        parts.append("Missing and needed: " + "; ".join(f"{c.name} (fix: {c.fix})" for c in bad[:3]))
    if soft:
        parts.append("Optional and missing: " + ", ".join(c.name.replace("optional: ", "") for c in soft[:4]) + (f" and {len(soft) - 4} more" if len(soft) > 4 else "") + " -- run `python ashd.py --check` for the commands")
    return ". ".join(parts) + "."


_ASK = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:can|could)\s+you\s+)?(?:please\s+)?(?:(?:check|verify|test|diagnose)\s+(?:your|my|the)\s+(?:own\s+)?(?:setup|install(?:ation)?|set[-\s]up|dependencies|requirements)|is\s+(?:everything|all)\s+(?:installed|set\s*up|in\s+place)|what(?:'s|\s+is)\s+(?:missing|not\s+installed)|what\s+(?:are\s+you|do\s+you\s+need)\s+(?:missing|lacking)|what\s+do\s+you\s+need\s+(?:installed|downloaded)|run\s+(?:the\s+)?doctor)\W*$", re.I)


def asks(text: str) -> bool:
    return bool(_ASK.match((text or "").strip()))


# ---- Suggesting what is missing, and installing it only once the user said yes -------------------------------------------------------------------------------------------------------------------

def installable(checks: List[Check]) -> List[Check]:
    """The optional packages that are missing and that one plain `pip install <name>` fixes (a fix that needs extra flags is left to the user)."""
    return [c for c in checks if not c.ok and not c.need and c.fix.startswith("pip install ") and "(" not in c.fix and "--" not in c.fix]


def offer(checks: List[Check]) -> Optional[str]:
    """The one question that suggests the download, naming what each piece is for; None when nothing is missing that can be fetched this way."""
    todo = installable(checks)
    if not todo:
        return None
    names = [f"{c.fix[len('pip install '):]} ({c.name.replace('optional: ', '')})" for c in todo[:4]]
    return "I'm missing " + ", ".join(names) + (f" and {len(todo) - 4} more" if len(todo) > 4 else "") + ". Want me to download " + ("it" if len(todo) == 1 else "them") + "?"


def pip_install(names: List[str]) -> Dict[str, bool]:
    """Really installs (only after a yes): one `pip install` per name, in this Python. Returns {name: worked}."""
    import subprocess
    done: Dict[str, bool] = {}
    if os.environ.get("ASH_ALLOW_INSTALL") != "1":
        return {n: False for n in names}                 # only the real daemon (ashd.py) installs; a test, a replay or a tool never does
    for n in names:
        try:
            r = subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", n], capture_output=True, timeout=1500)
            done[n] = r.returncode == 0
        except Exception:
            done[n] = False
    return done


def installed_line(done: Dict[str, bool]) -> str:
    ok = [n for n, w in done.items() if w]
    bad = [n for n, w in done.items() if not w]
    parts = []
    if ok:
        parts.append("Installed " + ", ".join(ok) + " -- I need a restart to use " + ("it" if len(ok) == 1 else "them"))
    if bad:
        parts.append("could not install " + ", ".join(bad) + " (try pip install " + bad[0] + " yourself to see why)")
    return "; ".join(parts) + "."
