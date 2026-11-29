"""
src/daemon/learnfolder.py

"Learn from my documents folder": what a folder (or one file) says, kept as something learned -- offline, no model. Each readable file (text, markdown, Word, PDF) becomes one concept named by
its file, with the gist of what is in it (pipeline.summarize), kept in learnweb's store beside what was learned from the web, with its source named ("your folder Documents/notes").

    parse(text)                      "learn from my documents folder", "learn from the folder C:\\work\\notes", "study this file C:\\a\\b.pdf" -> a path, or None
    resolve(spec, home)              a folder name ("documents", "downloads", "desktop") or a path -> a real path (or "")
    learn(path, store, read, ...)    -> {"learned": [...], "skipped": n, "folder": name}
    say(out)                         the sentence to say

Only reads. Never more than MAX_FILES files, MAX_BYTES each; hidden folders and anything that is not text are skipped.
"""

from __future__ import annotations

import os
import re
from typing import Any, Callable, Dict, List, Optional

MAX_FILES = 25
MAX_BYTES = 2_000_000
READABLE = {".txt", ".md", ".rst", ".csv", ".log", ".json", ".py", ".docx", ".pdf"}

_ASK = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:can|could)\s+you\s+)?(?:please\s+)?(?:go\s+(?:and\s+)?)?(?:learn|study|read\s+up|get\s+smart)(?:\s+(?:from|on|about|in))?\s*(?:(?:the|my|this|that)\s*)?"
                  r"(?:(?P<k>folder|directory|file)\s*)?[:=-]?\s*(?P<spec>[A-Za-z]:[\\/][^\"]*?|\"[^\"]+\"|(?:documents|downloads|desktop|notes|pictures)(?:\s+(?:folder|directory))?|[\w .-]+?\s+(?:folder|directory))\W*$", re.I)


def parse(text: str) -> Optional[str]:
    """The folder or file asked about, as said ("documents", "C:\\work\\notes"); None for anything else (so "learn from google" is not taken)."""
    m = _ASK.match((text or "").strip())
    if not m:
        return None
    spec = m.group("spec").strip().strip('"')
    spec = re.sub(r"\s+(?:folder|directory)$", "", spec, flags=re.I).strip()
    if re.fullmatch(r"(?:google|the web|web|the internet|internet|online|youtube|wikipedia)", spec, re.I):
        return None
    return spec or None


def resolve(spec: str, home: str, exists: Callable[[str], bool] = os.path.exists) -> str:
    s = (spec or "").strip().strip('"')
    if re.match(r"^[A-Za-z]:[\\/]", s) or s.startswith(("/", "~")):
        p = os.path.expanduser(s)
        return p if exists(p) else ""
    for base in (home, os.path.join(home, "OneDrive")):
        p = os.path.join(base, s[:1].upper() + s[1:])
        if exists(p):
            return p
        if exists(os.path.join(base, s)):
            return os.path.join(base, s)
    return ""


def _files(path: str, listdir=os.listdir, isdir=os.path.isdir, isfile=os.path.isfile) -> List[str]:
    if isfile(path):
        return [path]
    out: List[str] = []
    for dp, dn, fn in os.walk(path):
        dn[:] = [d for d in dn if not d.startswith((".", "_", "node_modules", "__pycache__"))]
        for f in sorted(fn):
            if os.path.splitext(f)[1].lower() in READABLE and not f.startswith("."):
                out.append(os.path.join(dp, f))
            if len(out) >= MAX_FILES * 3:
                return out
    return out


def learn(path: str, store, read: Callable[[str, int], str], summarize: Callable[[str], str], getsize: Callable[[str], int] = os.path.getsize) -> Dict[str, Any]:
    from . import learnweb
    files = _files(path)
    name = os.path.basename(path.rstrip("\\/")) or path
    out: Dict[str, Any] = {"learned": [], "skipped": 0, "folder": name}
    for f in files:
        if len(out["learned"]) >= MAX_FILES:
            out["skipped"] += 1
            continue
        try:
            if getsize(f) > MAX_BYTES:
                out["skipped"] += 1
                continue
            text = read(f, 20000)
        except Exception:
            text = ""
        text = " ".join((text or "").split())
        if len(text) < 40:
            out["skipped"] += 1
            continue
        concept = os.path.splitext(os.path.basename(f))[0].replace("_", " ").replace("-", " ").strip()[:60]
        gist = " ".join(summarize(text).split())[:300] or text[:300]
        learnweb._save(store, concept, gist, f"your {'file' if os.path.isfile(path) else 'folder'} {name}", None)
        out["learned"].append(concept)
    if out["learned"]:
        store.save()
    return out


def say(out: Dict[str, Any]) -> str:
    n = len(out["learned"])
    if not n:
        return f"I couldn't read anything useful in {out['folder']} -- I read text, markdown, Word and PDF files."
    shown = ", ".join(out["learned"][:5]) + (f" and {n - 5} more" if n > 5 else "")
    return f"I read {n} file{'s' if n != 1 else ''} in {out['folder']} and kept what each says: {shown}." + (f" ({out['skipped']} skipped: too big or empty.)" if out["skipped"] else "") + " Is that right?"
