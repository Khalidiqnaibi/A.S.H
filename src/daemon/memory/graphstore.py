"""
src/daemon/memory/graphstore.py

The relationship graph: people, places, things, terms, projects and sources, joined by typed edges that remember where they came from -- in one small embedded SQLite file (standard library, no server,
copies to the offline flash drive, merges like the other state files).

It is the symbolic half. ASH's other graph, the mind (src/concepts: prototype vectors, weighted synapses, plasticity, sleep), stays in memory and is saved on a timer -- a network of thousands of weights
changing every turn is not a database workload. This one holds what is known and confirmed:

    nodes   id = "<kind>:<normalised label>", kind (person, place, thing, term, concept, project, source, feature), label, props
    edges   src, dst, type (cousin_of, knows, part_of, is_a, learned_from, prerequisite_of, compared_with, contradicts, works_on ...), weight, source (said, answered, learned, corrected, derived), at, props

    add_edge / remove_edge / remove_node          one place for a correction ("my brother is not Omar" is one delete, found by walking from it)
    neighbours(node, types, direction)           what is directly joined
    path(a, b, max_depth)                        the shortest chain between two things, as edges ("how is Omar connected to the chip project")
    around(node, depth)                          everything within a few steps
    provenance(src, dst, type)                   where an edge came from and when
    import_knowledge(kb, user)                   the people store, the links between people and the terms read into edges (a backed-up, repeatable migration: nothing is deleted from the old files)
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from collections import deque
from typing import Any, Dict, Iterable, List, Optional, Tuple

SYMMETRIC = {"knows", "friend_of", "sibling_of", "cousin_of", "related_to", "compared_with", "contradicts", "colleague_of", "similar_to", "goes_with", "same_as"}


def norm(label: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9+#. ]+", " ", (label or "").lower())).strip()


def node_id(kind: str, label: str) -> str:
    return f"{kind}:{norm(label)}"


class GraphStore:
    def __init__(self, path: Optional[str] = None, clock=time.time):
        self.file = path or ":memory:"
        self.clock = clock
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(self.file, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        with self._lock:
            self.db.executescript(
                "CREATE TABLE IF NOT EXISTS nodes(id TEXT PRIMARY KEY, kind TEXT NOT NULL, label TEXT NOT NULL, props TEXT NOT NULL DEFAULT '{}');"
                "CREATE TABLE IF NOT EXISTS edges(src TEXT NOT NULL, dst TEXT NOT NULL, type TEXT NOT NULL, weight REAL NOT NULL DEFAULT 1.0, source TEXT NOT NULL DEFAULT 'said', "
                "at REAL NOT NULL DEFAULT 0, props TEXT NOT NULL DEFAULT '{}', PRIMARY KEY(src, dst, type));"
                "CREATE INDEX IF NOT EXISTS edges_dst ON edges(dst);")
            self.db.commit()

    # ---- nodes ------------------------------------------------------------------------------------------
    def add_node(self, kind: str, label: str, **props) -> str:
        nid = node_id(kind, label)
        with self._lock:
            row = self.db.execute("SELECT props FROM nodes WHERE id=?", (nid,)).fetchone()
            if row is None:
                self.db.execute("INSERT INTO nodes(id, kind, label, props) VALUES(?,?,?,?)", (nid, kind, label.strip(), json.dumps(props, ensure_ascii=False)))
            elif props:
                merged = {**json.loads(row["props"] or "{}"), **props}
                self.db.execute("UPDATE nodes SET props=? WHERE id=?", (json.dumps(merged, ensure_ascii=False), nid))
            self.db.commit()
        return nid

    def node(self, nid: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            r = self.db.execute("SELECT * FROM nodes WHERE id=?", (nid,)).fetchone()
        return None if r is None else {"id": r["id"], "kind": r["kind"], "label": r["label"], "props": json.loads(r["props"] or "{}")}

    def find(self, label: str, kind: Optional[str] = None) -> Optional[str]:
        """The id of the node with this label (any kind, or the given one); None when there is none."""
        tries = [norm(label)]
        short = re.sub(r"^(?:my|the)\s+|\s+(?:project|app|team|club|group|thing|idea)$", "", tries[0]).strip()      # "the chip project" is "chip"
        if short and short != tries[0]:
            tries.append(short)
        with self._lock:
            for n in tries:
                rows = self.db.execute("SELECT id FROM nodes WHERE id LIKE ?", (f"%:{n}",)).fetchall() if kind is None else self.db.execute("SELECT id FROM nodes WHERE id=?", (node_id(kind, n),)).fetchall()
                if rows:
                    return rows[0]["id"]
        return None

    def remove_node(self, nid: str) -> int:
        """The node and every edge touching it; how many edges went."""
        with self._lock:
            n = self.db.execute("SELECT COUNT(*) c FROM edges WHERE src=? OR dst=?", (nid, nid)).fetchone()["c"]
            self.db.execute("DELETE FROM edges WHERE src=? OR dst=?", (nid, nid))
            self.db.execute("DELETE FROM nodes WHERE id=?", (nid,))
            self.db.commit()
        return int(n)

    # ---- edges ------------------------------------------------------------------------------------------
    def add_edge(self, src: str, dst: str, type: str, weight: float = 1.0, source: str = "said", at: Optional[float] = None, directed: Optional[bool] = None, **props) -> None:
        """src --type--> dst, with where it came from. A symmetric type (cousin_of, knows ...) is stored both ways. Adding it again updates it (the newest source and time win)."""
        at = self.clock() if at is None else at
        pairs = [(src, dst)]
        if (directed is False) or (directed is None and type in SYMMETRIC):
            pairs.append((dst, src))
        with self._lock:
            for a, b in pairs:
                self.db.execute("INSERT INTO edges(src,dst,type,weight,source,at,props) VALUES(?,?,?,?,?,?,?) ON CONFLICT(src,dst,type) DO UPDATE SET weight=excluded.weight, source=excluded.source, at=excluded.at, props=excluded.props",
                                (a, b, type, float(weight), source, float(at), json.dumps(props, ensure_ascii=False)))
            self.db.commit()

    def remove_edge(self, src: str, dst: str, type: Optional[str] = None) -> int:
        """Removes src --type--> dst (every type, both directions, when `type` is None); a symmetric type also loses its mirror. How many rows went."""
        with self._lock:
            if type is None:
                cur = self.db.execute("DELETE FROM edges WHERE (src=? AND dst=?) OR (src=? AND dst=?)", (src, dst, dst, src))
            else:
                cur = self.db.execute("DELETE FROM edges WHERE src=? AND dst=? AND type=?", (src, dst, type))
                n = cur.rowcount
                if type in SYMMETRIC:
                    n += self.db.execute("DELETE FROM edges WHERE src=? AND dst=? AND type=?", (dst, src, type)).rowcount
                self.db.commit()
                return n
            self.db.commit()
            return cur.rowcount

    def neighbours(self, nid: str, types: Optional[Iterable[str]] = None, direction: str = "out") -> List[Dict[str, Any]]:
        """[{"id", "label", "kind", "type", "weight", "source", "at", "dir"}] joined to `nid` ('out': edges from it, 'in': edges to it, 'both')."""
        out: List[Dict[str, Any]] = []
        ts = list(types) if types else None
        with self._lock:
            for d, col, other in (("out", "src", "dst"), ("in", "dst", "src")):
                if direction not in (d, "both"):
                    continue
                q = f"SELECT e.*, n.label, n.kind FROM edges e JOIN nodes n ON n.id = e.{other} WHERE e.{col}=?" + (f" AND e.type IN ({','.join('?' * len(ts))})" if ts else "")
                for r in self.db.execute(q, (nid, *(ts or []))).fetchall():
                    out.append({"id": r[other], "label": r["label"], "kind": r["kind"], "type": r["type"], "weight": r["weight"], "source": r["source"], "at": r["at"], "dir": d})
        return out

    def path(self, a: str, b: str, max_depth: int = 4, types: Optional[Iterable[str]] = None) -> Optional[List[Tuple[str, str, str]]]:
        """The shortest chain of edges from a to b as [(from, type, to), ...] following edges in either direction; [] when a == b; None when there is none within max_depth."""
        if a == b:
            return []
        seen = {a}
        q = deque([(a, [])])
        while q:
            cur, trail = q.popleft()
            if len(trail) >= max_depth:
                continue
            for nb in self.neighbours(cur, types, "both"):
                if nb["id"] in seen:
                    continue
                step = (cur, nb["type"], nb["id"]) if nb["dir"] == "out" else (nb["id"], nb["type"], cur)
                if nb["id"] == b:
                    return trail + [step]
                seen.add(nb["id"])
                q.append((nb["id"], trail + [step]))
        return None

    def around(self, nid: str, depth: int = 2, limit: int = 40) -> List[Dict[str, Any]]:
        """Every node within `depth` steps (either direction), nearest first, each with the edge type it was reached by."""
        seen, out, q = {nid}, [], deque([(nid, 0)])
        while q and len(out) < limit:
            cur, d = q.popleft()
            if d >= depth:
                continue
            for nb in self.neighbours(cur, None, "both"):
                if nb["id"] not in seen:
                    seen.add(nb["id"])
                    out.append({**nb, "depth": d + 1})
                    q.append((nb["id"], d + 1))
        return out[:limit]

    def provenance(self, src: str, dst: str, type: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            r = self.db.execute("SELECT * FROM edges WHERE src=? AND dst=? AND type=?", (src, dst, type)).fetchone()
        return None if r is None else {"source": r["source"], "at": r["at"], "weight": r["weight"], "props": json.loads(r["props"] or "{}")}

    def counts(self) -> Dict[str, int]:
        with self._lock:
            return {"nodes": self.db.execute("SELECT COUNT(*) c FROM nodes").fetchone()["c"], "edges": self.db.execute("SELECT COUNT(*) c FROM edges").fetchone()["c"]}

    def close(self):
        with self._lock:
            self.db.close()

    # ---- speaking about paths ---------------------------------------------------------------------------
    def label(self, nid: str) -> str:
        n = self.node(nid)
        return n["label"] if n else nid.split(":", 1)[-1]

    def say_path(self, a_label: str, b_label: str) -> str:
        """'Omar -> cousin of -> Khalid -> works on -> chip' as a sentence; honest when one is unknown or they are not connected."""
        a, b = self.find(a_label), self.find(b_label)
        if a is None or b is None:
            miss = a_label if a is None else b_label
            return f"I don't have {miss} in what I know, so I can't connect them."
        p = self.path(a, b)
        if p is None:
            return f"I don't see a connection between {self.label(a)} and {self.label(b)} in what I know."
        if not p:
            return "That's the same thing."
        bits = []
        for s, t, d in p:
            bits.append(f"{self.label(s)} is {t.replace('_', ' ')} {self.label(d)}" if t.endswith(("_of", "_to", "_for")) or t in ("is_a",) else f"{self.label(s)} {t.replace('_', ' ')} {self.label(d)}")
        return "; ".join(bits) + "."

    # ---- migration --------------------------------------------------------------------------------------
    def import_knowledge(self, kb, user: str = "") -> Dict[str, int]:
        """The people store (relation to you, the links between people), terms and roles of wondering.Knowledge, read into nodes and edges. Repeatable (edges are updated, not duplicated);
        nothing in the old files is touched. Each edge keeps how it was learned when the people store recorded it."""
        n0 = self.counts()
        me = self.add_node("person", user or "me", is_user=True)
        with kb._lock:
            people = {k: dict(v) for k, v in kb.people.items()}
            terms = {k: dict(v) for k, v in getattr(kb, "terms", {}).items()}
        for key, p in people.items():
            name = p.get("name") or key
            pid = self.add_node("person", name, description=p.get("desc", ""))
            rel = (p.get("relation") or "").strip().lower().replace(" ", "_")
            if rel:
                src = p.get("src") or {}
                self.add_edge(me, pid, f"{rel}_of" if not rel.endswith("_of") else rel, source=src.get("via", "said"), at=src.get("at") or p.get("t") or self.clock(), text=src.get("text", ""), directed=True)
            for other, label in (p.get("between") or {}).items():
                oid = self.add_node("person", (people.get(other) or {}).get("name") or other.title())
                self.add_edge(pid, oid, "related_to", source="said", label=str(label))
        for key, t in terms.items():
            term = t.get("term") or key
            tid = self.add_node("term", term, definition=t.get("definition") or t.get("meaning") or "")
            self.add_edge(me, tid, "told_me_about", source="said")
        n1 = self.counts()
        return {"nodes": n1["nodes"] - n0["nodes"], "edges": n1["edges"] - n0["edges"]}
