"""
src/daemon/learn/bookreader.py

Read a whole document, page by page, for passages.py. The old reader took the first six pages of a PDF and at most 20,000 characters, and then kept 300 of them. This one reads the pages (up to a cap and a time budget,
so a 70 MB scanned book cannot freeze anything), blocks of a text or Word file as pseudo-pages, and finds a real title: the PDF's own title, else the first heading or the first short line -- not the file name turned into a sentence.

    read_pages(path, max_pages=400, budget_s=90.0, clock=time.time) -> {"title", "pieces": [(page, text)], "pages_read", "pages_total", "partial": bool, "reason": str}
    title_from(text, fallback)   a title from the first lines
    humanize(stem)               "how-to-invent-everything-..._compress" -> "How to invent everything ..." (only as a last resort)
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, List, Tuple

BLOCK = 3000
TEXT_EXT = {".txt", ".md", ".rst", ".csv", ".log", ".json", ".py"}


def humanize(stem: str) -> str:
    s = re.sub(r"[_]+compress(?:ed)?$", "", str(stem or ""), flags=re.I)
    s = re.sub(r"[-_]+", " ", s)
    s = re.sub(r"\b(?:1nbsped|nbsp\w*|\d{9,13})\b", " ", s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip()[:90]


def title_from(text: str, fallback: str = "") -> str:
    for ln in str(text or "").splitlines()[:25]:
        t = " ".join(ln.split()).strip("#*_ -")
        if 6 <= len(t) <= 90 and not re.match(r"^(?:page\s+\d+|\d+|contents?|copyright|www\.|http)", t, re.I) and len(t.split()) >= 2:
            return t
    return fallback


def _blocks(text: str) -> List[Tuple[int, str]]:
    t = str(text or "")
    out, i, n = [], 0, 1
    while i < len(t):
        j = min(len(t), i + BLOCK)
        if j < len(t):
            k = t.rfind("\n", i, j)
            if k > i + BLOCK // 2:
                j = k
        out.append((n, t[i:j]))
        i, n = j, n + 1
    return out


def read_pages(path: str, max_pages: int = 400, budget_s: float = 90.0, clock=time.time) -> Dict[str, Any]:
    ext = os.path.splitext(path)[1].lower()
    stem = os.path.splitext(os.path.basename(path))[0]
    out: Dict[str, Any] = {"title": "", "pieces": [], "pages_read": 0, "pages_total": 0, "partial": False, "reason": ""}
    t0 = clock()
    try:
        if ext in TEXT_EXT:
            with open(path, "r", encoding="utf-8", errors="ignore") as fh:
                text = fh.read(2_000_000)
            out["pieces"] = _blocks(text)[:max_pages]
            out["pages_total"] = len(_blocks(text))
            out["title"] = title_from(text, humanize(stem))
        elif ext == ".docx":
            import docx                                                     # type: ignore
            text = "\n".join(p.text for p in docx.Document(path).paragraphs)
            out["pieces"] = _blocks(text)[:max_pages]
            out["pages_total"] = len(_blocks(text))
            out["title"] = title_from(text, humanize(stem))
        elif ext == ".pdf":
            from pypdf import PdfReader                                     # type: ignore
            rd = PdfReader(path)
            pages = rd.pages
            out["pages_total"] = len(pages)
            meta = ""
            try:
                meta = str((rd.metadata or {}).get("/Title") or "").strip()
            except Exception:
                meta = ""
            first = ""
            for i, pg in enumerate(pages):
                if i >= max_pages:
                    out["partial"], out["reason"] = True, f"I stopped after {max_pages} pages"
                    break
                if clock() - t0 > budget_s:
                    out["partial"], out["reason"] = True, "I ran out of the time I give a book"
                    break
                try:
                    txt = pg.extract_text() or ""
                except Exception:
                    txt = ""
                if i < 6 and not first:
                    first = txt
                if txt.strip():
                    out["pieces"].append((i + 1, txt))
                out["pages_read"] = i + 1
            out["title"] = meta if 6 <= len(meta) <= 120 and meta.lower() not in ("untitled", "microsoft word") else title_from(first, humanize(stem))
            if not out["pieces"]:
                out["reason"] = "the pages are pictures with no text I can read"
    except Exception as e:
        out["reason"] = f"I couldn't read it ({type(e).__name__})"
    if ext != ".pdf":
        out["pages_read"] = len(out["pieces"])
    if not out["title"]:
        out["title"] = humanize(stem)
    return out
