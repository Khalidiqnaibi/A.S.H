"""
src/daemon/learn/vault.py

A markdown copy of the lessons, one note each, that the person can read, edit and delete.

    <life_dir>/vault/lessons/<name>.md

learned.json stays the store. The notes follow it, and what the person does to a note is taken back into it:

    a note deleted          -> the lesson is dropped
    its text edited         -> the lesson says the new text
    renamed or moved inside -> still the same lesson (it is found by its `lesson:` line, not by its file name)

Nothing is dropped when the folder itself is missing (a drive not mounted, a folder moved): it is written again.
A note that cannot be read or parsed is left exactly as it is, and so is its lesson.
If the lesson was learned again since the note was written, the newer lesson wins.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from ...memory import atomic

log = logging.getLogger("ash.vault")

_HEAD = re.compile(r"\A\ufeff?---[ \t]*\r?\n(.*?)\r?\n---[ \t]*\r?\n", re.S)
_RELATED = "\n## Related\n"


def _hash(text: str) -> str:
    return hashlib.sha1(" ".join((text or "").split()).encode("utf-8")).hexdigest()[:16]


def _filename(name: str) -> str:
    """Safe on Windows, and two lessons never share one."""
    stem = re.sub(r"[^\w +#-]+", " ", name, flags=re.U)
    stem = " ".join(stem.split())[:60] or "lesson"
    return f"{stem} ({_hash(name)[:6]}).md"


def _when(at: Any) -> str:
    try:
        return datetime.datetime.fromtimestamp(float(at)).isoformat(timespec="seconds") if at else ""
    except (ValueError, OverflowError, OSError):
        return ""


def parse(text: str) -> Optional[Tuple[str, str]]:
    """(lesson name, summary) from a note, or None when it is not a lesson note."""
    m = _HEAD.match(text or "")
    if not m:
        return None
    found = re.search(r"^lesson:[ \t]*(.+?)[ \t]*\r?$", m.group(1), re.M)
    if not found:
        return None
    raw = found.group(1)
    try:
        name = json.loads(raw) if raw.startswith('"') else raw.strip("'")
    except ValueError:
        return None
    body = text[m.end():].replace("\r\n", "\n").split(_RELATED)[0]
    return str(name), body.strip()


class Vault:
    def __init__(self, folder: str):
        self.folder = folder

    def _scan(self) -> Tuple[Dict[str, Tuple[str, str]], set]:
        """({lesson: (path, summary)}, the file names that exist but could not be understood)."""
        notes: Dict[str, Tuple[str, str]] = {}
        unclear: set = set()
        for root, dirs, files in os.walk(self.folder):
            dirs[:] = [d for d in dirs if not d.startswith(".")]      # .obsidian, .trash
            for f in sorted(files):
                if not f.lower().endswith(".md"):
                    continue
                path = os.path.join(root, f)
                try:
                    with open(path, "r", encoding="utf-8") as fh:
                        got = parse(fh.read())
                except (OSError, UnicodeError):
                    got = None
                if got is None:
                    unclear.add(f)
                else:
                    notes.setdefault(got[0], (path, got[1]))
        return notes, unclear

    def pull(self, items: Dict[str, Dict[str, Any]], seen: Dict[str, Dict[str, Any]]) -> Tuple[List[str], List[str]]:
        """Take the person's edits and deletions into `items`. Returns (edited, dropped)."""
        edited: List[str] = []
        dropped: List[str] = []
        if not os.path.isdir(self.folder):
            seen.clear()
            return edited, dropped
        notes, unclear = self._scan()
        for name, rec in list(seen.items()):
            item = items.get(name)
            if item is None or item.get("at") != rec.get("at"):
                continue                                    # forgotten or learned again in the program: push() settles it
            if name in notes:
                summary = notes[name][1]
                if summary and _hash(summary) != rec.get("hash"):
                    item["summary"], item["edited"] = summary, True
                    rec["hash"] = _hash(summary)
                    edited.append(name)
            elif rec.get("file") not in unclear:
                items.pop(name)
                seen.pop(name)
                dropped.append(name)
        return edited, dropped

    def push(self, items: Dict[str, Dict[str, Any]], seen: Dict[str, Dict[str, Any]]) -> None:
        """Make the notes say what `items` says. Only files that differ are written."""
        os.makedirs(self.folder, exist_ok=True)
        notes, unclear = self._scan()
        for name in [n for n in seen if n not in items]:
            if name in notes:
                try:
                    os.remove(notes[name][0])
                except OSError:
                    continue                                # kept in `seen`, tried again next time
            seen.pop(name)
        for name, item in list(items.items()):              # a copy: a lesson saved by the study thread meanwhile stopped the whole save ("dictionary changed size during iteration")
            path = notes[name][0] if name in notes else os.path.join(self.folder, _filename(name))
            if name not in notes and os.path.basename(path) in unclear:
                continue                                    # the person's half-edited note is not overwritten
            text = self.render(name, item, items)
            try:
                old = None
                if os.path.exists(path):
                    with open(path, "r", encoding="utf-8") as fh:
                        old = fh.read()
                if old != text:
                    atomic.write_text(path, text)
                seen[name] = {"file": os.path.basename(path), "hash": _hash(parse(text)[1]), "at": item.get("at")}
            except (OSError, UnicodeError) as e:
                atomic.log_io_failure(log, path, e)

    def render(self, name: str, item: Dict[str, Any], items: Dict[str, Any]) -> str:
        summary = str(item.get("summary", "")).strip()
        head = ["---", f"lesson: {json.dumps(name, ensure_ascii=False)}", "type: lesson",
                f"source: {json.dumps(str(item.get('source', 'unknown')), ensure_ascii=False)}",
                f"learned: {_when(item.get('at'))}", f"last_used: {_when(item.get('last_used'))}",
                f"uses: {int(item.get('uses', 0) or 0)}", f"edited: {'true' if item.get('edited') else 'false'}", "---", ""]
        text = "\n".join(head) + summary + "\n"
        low = summary.lower()
        # 31 Dec: past 512 lessons `re` forgets its compiled patterns and every pair was compiled again: 33 s a save, the whole loop frozen. The plain test first leaves only the few that can match.
        related = [o for o in list(items) if o != name and len(o) >= 4 and o.lower() in low and re.search(r"(?<!\w)" + re.escape(o.lower()) + r"(?!\w)", low)]
        if related:
            text += _RELATED + "".join(f"- [[{_filename(o)[:-3]}|{o}]]\n" for o in sorted(related))
        return text
