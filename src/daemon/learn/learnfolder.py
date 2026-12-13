"""
src/daemon/learn/learnfolder.py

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
MAX_BYTES_PASSAGES = 300_000_000                 # with a passage store a long book is read page by page (bookreader.py: a page cap and a time budget), so size alone no longer skips it
READABLE = {".txt", ".md", ".rst", ".csv", ".log", ".json", ".py", ".docx", ".pdf"}

_ASK = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:can|could)\s+you\s+)?(?:please\s+)?(?:go\s+(?:and\s+)?)?(?:learn|study|read\s+up|get\s+smart)(?:\s+(?:from|on|about|in))?\s*(?:(?:the|my|this|that)\s*)?"
                  r"(?:(?P<k>folder|directory|file)\s*)?[:=-]?\s*(?P<spec>[A-Za-z]:[\\/][^\"]*?|\"[^\"]+\"|(?:documents|downloads|desktop|notes|pictures)(?:\s+(?:folder|directory))?|[\w .-]+?\s+(?:folder|directory))\W*$", re.I)

_LEARN_VERB = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:learn|study|read\s+up)\b", re.I)
_DRIVE_PATH = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]:[\\/](?![/])[^\"?*<>|]*?)\W*$")


def parse(text: str) -> Optional[str]:
    """The folder or file asked about, as said ("documents", "C:\\work\\notes"); None for anything else (so "learn from google" is not taken)."""
    m = _ASK.match((text or "").strip())
    if not m:
        # "learn all of the documents in this path : C:\KB" (3 Dec): any wording that starts with a learn verb and names a drive path is that path
        if _LEARN_VERB.match((text or "").strip()):
            pm = _DRIVE_PATH.search((text or "").strip())
            if pm:
                return pm.group(1).strip()
        return None
    spec = m.group("spec").strip().strip('"')
    spec = re.sub(r"\s+(?:folder|directory)$", "", spec, flags=re.I).strip()
    if re.fullmatch(r"(?:google|the web|web|the internet|internet|online|youtube|wikipedia)", spec, re.I):
        return None
    if re.match(r"^(?:how\s+to|to)\s", spec, re.I) or re.search(r"\b(?:a|an|new)\s*$", spec, re.I):
        return None                    # 'learn how to make a new folder' is a how-to, not a folder to read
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


def readable(raw: str):
    """(title, plain text) of a file's text: a front-matter block (--- name: ... description: ... ---) gives the title and the description and is not part of the text; markdown marks are dropped.
    29 Nov: a folder of skill files was learned as "--- name: connector-discovery-selection description: Find and use the user's connected app..."."""
    t = str(raw or "")
    title = ""
    m = re.match(r"^\s*---\s*\n(?P<fm>.*?)\n---\s*\n?(?P<body>.*)$", t, re.S)
    if m:
        fm, t = m.group("fm"), m.group("body")
        desc = ""
        for line in fm.splitlines():
            k, _, v = line.partition(":")
            if k.strip().lower() == "name":
                title = v.strip().strip("\"'")
            elif k.strip().lower() == "description" and not desc:
                desc = v.strip().strip("\"'")
    else:
        desc = ""
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = re.sub(r"^\s{0,3}#{1,6}\s*.*$", " ", t, count=1, flags=re.M) if desc else re.sub(r"^\s{0,3}#{1,6}\s*", "", t, flags=re.M)      # with a description, the heading only repeats the title
    t = re.sub(r"[*_`>]+", "", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)
    if desc:
        t = desc.rstrip(". ") + ". " + t
    if not title:
        h = re.search(r"^\s{0,3}#{1,6}\s*(.+)$", str(raw or ""), re.M)
        title = h.group(1).strip() if h else ""
    return title.replace("-", " ").replace("_", " ").strip(), " ".join(t.split())


def description(raw: str) -> str:
    """The description line of a front-matter block ("" when there is none)."""
    m = re.match(r"^\s*---\s*\n(?P<fm>.*?)\n---", str(raw or ""), re.S)
    if not m:
        return ""
    for line in m.group("fm").splitlines():
        k, _, v = line.partition(":")
        if k.strip().lower() == "description" and v.strip():
            return v.strip().strip("\"'")
    return ""


def steps(raw: str, limit: int = 8):
    """The numbered steps of a procedure in a file (the first numbered list of three or more under a heading that says algorithm / steps / how / procedure, else the first such list): each cut to
    its first sentence. A how-question about the lesson is then answered with them."""
    t = re.sub(r"^\s*---\s*\n.*?\n---\s*\n?", "", str(raw or ""), count=1, flags=re.S)
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    lists, cur, head = [], [], ""
    for line in t.splitlines():
        h = re.match(r"^\s{0,3}#{1,6}\s*(.+)$", line)
        if h:
            if len(cur) >= 3:
                lists.append((head, cur))
            cur, head = [], h.group(1).lower()
            continue
        m = re.match(r"^(\d{1,2})[.)]\s+(.+)$", line)
        if m:
            cur.append(m.group(2))
        elif cur and line.strip() and not line.startswith((" ", "	")):
            if len(cur) >= 3:
                lists.append((head, cur))
            cur = []
    if len(cur) >= 3:
        lists.append((head, cur))
    if not lists:
        return []
    pick = next((c for h, c in lists if re.search(r"algorithm|steps|how|procedure|process|method", h)), lists[0][1])
    out = []
    for item in pick[:limit]:
        item = re.sub(r"[*_`]+", "", item).strip()
        item = re.split(r"(?<=[.!?])\s", item, maxsplit=1)[0].strip(" .:")
        out.append(item[:110])
    return out


def learn(path: str, store, read: Callable[[str, int], str], summarize: Callable[[str], str], getsize: Callable[[str], int] = os.path.getsize,
          passages=None, pager: Optional[Callable[[str], Dict[str, Any]]] = None) -> Dict[str, Any]:
    """`passages` (passages.PassageStore) and `pager` (bookreader.read_pages) make it keep what each file SAYS, page by page, not only a 300-character gist: out["docs"] says what was read of each file and out["skipped_files"] names what was not."""
    from . import learnweb
    files = _files(path)
    name = os.path.basename(path.rstrip("\\/")) or path
    out: Dict[str, Any] = {"learned": [], "skipped": 0, "folder": name, "single": os.path.isfile(path), "docs": [], "skipped_files": []}
    limit = MAX_BYTES_PASSAGES if passages is not None and pager is not None else MAX_BYTES
    for f in files:
        base = os.path.basename(f)
        if len(out["learned"]) >= MAX_FILES:
            out["skipped"] += 1
            out["skipped_files"].append((base, "more files than I read in one go"))
            continue
        doc = None
        try:
            if getsize(f) > limit:
                out["skipped"] += 1
                out["skipped_files"].append((base, "too big"))
                continue
            if passages is not None and pager is not None:
                doc = pager(f)
                text = "\n".join(t for _p, t in doc.get("pieces", [])[:8])[:20000]
                if not text.strip():
                    text = read(f, 20000)
            else:
                text = read(f, 20000)
        except Exception:
            text = ""
        desc = description(text)
        how = steps(text)
        title, text = readable(text)
        if len(text) < 40:
            out["skipped"] += 1
            out["skipped_files"].append((base, (doc or {}).get("reason") or "nothing readable in it"))
            continue
        stem = os.path.splitext(os.path.basename(f))[0]
        concept = re.sub(r"^\d+[\s_.-]*", "", stem).replace("_", " ").replace("-", " ").strip()[:60] or stem[:60]        # "01_tool_availability_check" -> "tool availability check"
        if doc and doc.get("pieces"):
            full = str(doc.get("title") or "").strip()
            short = re.split(r"\s*[:|(]\s*", full)[0].strip() or full
            concept = (short if 3 <= len(short) <= 60 else full[:60]) or concept           # named for what the document IS called, not for its file name turned into a sentence
            res = passages.add_document(full or concept, f, doc["pieces"], note=str(doc.get("reason") or ""))
            terms = passages.terms(full or concept, 8)
            out["docs"].append({"title": full or concept, "concept": concept, "passages": res["passages"], "pages_read": doc.get("pages_read", 0), "pages_total": doc.get("pages_total", 0),
                                "partial": bool(doc.get("partial")), "reason": str(doc.get("reason") or ""), "terms": terms, "file": base})
        gist = desc[:300] if desc else (" ".join(summarize(text).split())[:300] or text[:300])      # the author's own one-line description beats a guess at the gist (29 Nov: a middle step of the file was kept)
        if title and title.lower() != concept.lower() and title.lower() not in gist.lower()[:80]:
            gist = (title + ": " + gist)[:300]
        if out["docs"] and out["docs"][-1]["file"] == base and out["docs"][-1]["terms"]:
            gist = (f"{out['docs'][-1]['title']}: covers " + ", ".join(out["docs"][-1]["terms"][:8]) + ". " + gist)[:300]
        learnweb._save(store, concept, gist, f"your {'file' if os.path.isfile(path) else 'folder'} {name}", None)
        if out["docs"] and out["docs"][-1]["file"] == base:
            store.items[concept]["doc"] = out["docs"][-1]["title"]              # which document's passages this lesson stands for (forgetting the lesson forgets them too)
        if how:
            store.items[concept]["steps"] = how
        out["learned"].append(concept)
        out.setdefault("gists", {})[concept] = gist
    if out["learned"]:
        store.save()
    return out


def say_docs(out: Dict[str, Any]) -> str:
    """What was read of each document, and what was not and why -- so 'I read the book' is checkable."""
    bits = []
    for d in out.get("docs", []):
        part = f"pages {d['pages_read']} of {d['pages_total']}" if d["partial"] and d["pages_total"] else f"{d['pages_read'] or d['pages_total']} pages"
        eg = d["terms"][0] if d.get("terms") else ""
        bits.append(f"I read “{d['title'][:70]}” ({part}, {d['passages']} passages{'; ' + d['reason'] if d['reason'] and d['partial'] else ''})" + (f" -- ask me about it, for example “what does it say about {eg}”." if eg else "."))
    if out.get("skipped_files"):
        bits.append("Not read: " + "; ".join(f"{n} ({why})" for n, why in out["skipped_files"][:3]) + ".")
    return " ".join(bits)


def say(out: Dict[str, Any]) -> str:
    n = len(out["learned"])
    if out.get("docs"):
        return say_docs(out) + " Is that right?"
    if not n:
        return f"I couldn't read anything useful in {out['folder']} -- I read text, markdown, Word and PDF files."
    shown = ", ".join(out["learned"][:5]) + (f" and {n - 5} more" if n > 5 else "")
    if n == 1 and out.get("single") and out.get("gists"):
        what = "; ".join(f"“{c}”: {out['gists'][c][:160].rstrip('. ')}" for c in out["learned"] if c in out["gists"])
        return f"I read {out['folder']} and kept {what}." + (f" ({out['skipped']} skipped.)" if out["skipped"] else "") + " Is that right?"
    return f"I read {n} file{'s' if n != 1 else ''} in {out['folder']} and kept what each says: {shown}." + (f" ({out['skipped']} skipped: too big or empty.)" if out["skipped"] else "") + " Is that right?"
