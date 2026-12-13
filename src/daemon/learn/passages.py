"""
src/daemon/learn/passages.py

What a document SAYS, kept as passages you can ask. 5 Dec: "learn from this folder" read a book and kept 300 characters of its title page as one lesson; asked about anything in it, ASH did not know what was meant, because nothing
but the blurb had been kept, and nothing it "learned" reached an answer, the concepts or the model. A learned document is now cut into passages (about 700 characters, on sentence ends, with a little overlap), each with the
document it is from and the page, in one small SQLite file with full-text search (stdlib, no server, copies to the flash drive). A question is matched against the passages; a match is only a match when most of the question's
content words are in the passage (a weak match is no answer, so ASH says it found nothing rather than quoting something near).

    PassageStore(path).add_document(title, source, pieces, note="") -> {"passages", "pages", "terms"}     pieces = [(page, text)]
    .search(query, k=3, doc=None) -> [{"score", "doc", "page", "text", "covers"}]       best first; covers = share of the question's words found
    .confident(query) -> bool                                                           the best passage covers enough of the question to be an answer
    .docs() .forget(title) .count() .terms(title, n)
    chunk(text, size, overlap)   content_words(text)
"""

from __future__ import annotations

import os
import re
import sqlite3
import threading
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

STOP = set("""a an the and or but of to in on at for from with by as is are was were be been being it its this that these those i you he she we they me my your our their what which who whom whose how why when where
does do did can could would should will may might about into over under between than then so if not no yes there here have has had also just very more most some any such up out down off again too book chapter page say says said tell
explain describe make makes making made use used using get getting need needs want wants work works one thing things way ways long much many them even place other must through
because being both each few other own same than too while after before during again further once only still well really often always never ever like need take takes taking give gives giving let lets put keep many lot lots
first second next last new old good bad big small great high low part parts people person time times day days year years don forget everyday final resulting consists repeat thin dry lower main another around together
different process surface top end side back start help form turn until inside bottom move two all add create produce""".split())
MIN_COVER = 0.6          # the share of the question's content words a passage must contain to count as an answer


def content_words(text: str) -> List[str]:
    out = []
    for w in re.findall(r"[a-z0-9][a-z0-9'+#.-]*", str(text or "").lower()):
        w = w.strip(".-'")
        if len(w) >= 3 and w not in STOP:
            out.append(w)
    return out


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def chunk(text: str, size: int = 700, overlap: int = 100) -> List[str]:
    """Passages on sentence ends: each about `size` characters, the next one starting `overlap` characters back so a sentence cut at a border is whole in one of them."""
    t = re.sub(r"[ \t]+", " ", str(text or "")).strip()
    if not t:
        return []
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n{2,}", t) if s.strip()]
    out: List[str] = []
    cur = ""
    for s in sents:
        if len(s) > size * 1.6:                                     # a run with no sentence ends (a table, a list): cut it
            if cur:
                out.append(cur)
                cur = ""
            for i in range(0, len(s), size):
                out.append(s[i:i + size])
            continue
        if cur and len(cur) + len(s) + 1 > size:
            out.append(cur)
            cur = (cur[-overlap:].split(" ", 1)[-1] + " " + s) if overlap else s
        else:
            cur = (cur + " " + s).strip()
    if cur:
        out.append(cur)
    return [c for c in out if len(c) >= 30]


class PassageStore:
    def __init__(self, path: Optional[str] = None, clock=time.time):
        self.path, self.clock = path, clock
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(path or ":memory:", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        with self._lock:
            self.db.executescript(
                "CREATE TABLE IF NOT EXISTS docs(id INTEGER PRIMARY KEY, title TEXT NOT NULL, source TEXT NOT NULL UNIQUE, pages INTEGER, passages INTEGER, at REAL, note TEXT DEFAULT '');"
                "CREATE VIRTUAL TABLE IF NOT EXISTS ps USING fts5(text, doc_id UNINDEXED, page UNINDEXED, tokenize='porter unicode61');")
            self.db.commit()

    # ---- writing --------------------------------------------------------------------------------------------------------
    def add_document(self, title: str, source: str, pieces: List[Tuple[int, str]], note: str = "") -> Dict[str, Any]:
        title = " ".join(str(title or "").split())[:120] or os.path.basename(source)
        with self._lock:
            old = self.db.execute("SELECT id FROM docs WHERE source=?", (source,)).fetchone()
            if old:
                self.db.execute("DELETE FROM ps WHERE doc_id=?", (old["id"],))
                self.db.execute("DELETE FROM docs WHERE id=?", (old["id"],))
            cur = self.db.execute("INSERT INTO docs(title, source, pages, passages, at, note) VALUES(?,?,?,?,?,?)", (title, source, 0, 0, self.clock(), note))
            did = cur.lastrowid
            n, pages = 0, set()
            for page, text in pieces:
                for c in chunk(text):
                    self.db.execute("INSERT INTO ps(text, doc_id, page) VALUES(?,?,?)", (c, did, int(page)))
                    n += 1
                    pages.add(int(page))
            self.db.execute("UPDATE docs SET pages=?, passages=? WHERE id=?", (len(pages), n, did))
            self.db.commit()
        cb = getattr(self, "on_document", None)
        if cb is not None:                         # the document's parts in order, for "what comes after the part about X" (temlink.py)
            try:
                cb(title, [t for _p, t in pieces])
            except Exception:
                pass
        return {"passages": n, "pages": len(pages), "doc_id": did, "title": title}

    def forget(self, title: str) -> int:
        with self._lock:
            rows = self.db.execute("SELECT id FROM docs WHERE lower(title)=lower(?)", (title,)).fetchall()
            for r in rows:
                self.db.execute("DELETE FROM ps WHERE doc_id=?", (r["id"],))
                self.db.execute("DELETE FROM docs WHERE id=?", (r["id"],))
            self.db.commit()
        return len(rows)

    # ---- reading --------------------------------------------------------------------------------------------------------
    def count(self) -> int:
        with self._lock:
            return int(self.db.execute("SELECT COALESCE(SUM(passages),0) FROM docs").fetchone()[0])

    def docs(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self.db.execute("SELECT * FROM docs ORDER BY at DESC").fetchall()]

    def search(self, query: str, k: int = 3, doc: Optional[str] = None) -> List[Dict[str, Any]]:
        words = content_words(query)
        if not words or not self.count():
            return []
        stems = list(dict.fromkeys(_stem(w) for w in words))
        match = " OR ".join('"' + s.replace('"', "") + '"' for s in stems)
        sql = ("SELECT ps.rowid AS rid, ps.text AS text, ps.page AS page, d.title AS title, bm25(ps) AS b FROM ps JOIN docs d ON d.id = ps.doc_id WHERE ps MATCH ?"
               + (" AND lower(d.title)=lower(?)" if doc else "") + " ORDER BY b LIMIT 60")
        try:
            with self._lock:
                rows = self.db.execute(sql, (match, doc) if doc else (match,)).fetchall()
        except sqlite3.Error:
            return []
        out = []
        for r in rows:
            low = r["text"].lower()
            found = sum(1 for s in stems if re.search(r"\b" + re.escape(s), low))
            cover = found / len(stems)
            out.append({"score": round(cover * 10.0 - float(r["b"]) * 0.1, 3), "doc": r["title"], "page": r["page"], "text": r["text"], "covers": round(cover, 2)})
        out.sort(key=lambda x: (-x["covers"], -x["score"]))
        return out[:k]

    def confident(self, query: str) -> bool:
        words = content_words(query)
        if not words:
            return False
        hits = self.search(query, 1)
        return bool(hits) and hits[0]["covers"] >= MIN_COVER and (len(words) >= 2 or hits[0]["covers"] >= 1.0)

    def terms(self, title: str, n: int = 12) -> List[str]:
        """The words and pairs that mark this document: frequent in it, rare in the others' passages (a small tf-idf over passages)."""
        with self._lock:
            d = self.db.execute("SELECT id FROM docs WHERE lower(title)=lower(?)", (title,)).fetchone()
            if not d:
                return []
            mine = [r["text"] for r in self.db.execute("SELECT text FROM ps WHERE doc_id=?", (d["id"],)).fetchall()]
            rest = [r["text"] for r in self.db.execute("SELECT text FROM ps WHERE doc_id!=? LIMIT 4000", (d["id"],)).fetchall()]
        tf: Counter = Counter()
        for t in mine:
            ws = content_words(t)
            tf.update(set(ws))
            tf.update(set(f"{a} {b}" for a, b in zip(ws, ws[1:])))
        df: Counter = Counter()
        for t in rest:
            ws = content_words(t)
            df.update(set(ws))
        scored = []
        for term, c in tf.items():
            pair = " " in term
            if len(term) < 4 or (pair and c < 4) or (not pair and (c < 10 or len(term) < 6)):
                continue                                              # pairs mark a document ("sulfuric acid", "water wheel"); a single word must be long and frequent to count
            idf = 1.0 / (1.0 + df.get(term.split()[0], 0) * 0.5)
            scored.append((1 if pair else 0, c * idf, term))              # pairs first, then the long frequent single words
        scored.sort(reverse=True)
        out: List[str] = []
        for _pair, _s, term in scored:
            if not any(term in o or o in term for o in out):
                out.append(term)
            if len(out) >= n:
                break
        return out
