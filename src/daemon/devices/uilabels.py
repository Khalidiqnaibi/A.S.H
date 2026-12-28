"""
src/daemon/devices/uilabels.py

What the page-in-front report (extension/ash-tabs/inject.js, ashAreas) is turned into: icons that have no label of their own, named by the person ("call number 3 download") and remembered per
site, and areas of the page that scroll on their own. Nothing is looked up and nothing is clicked to find out what an icon does: an icon with no name stays "unnamed" until someone names it.
The report holds hints and sizes, never page text.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger("ash.daemon.devices.uilabels")


def icon_key(icon: Dict[str, Any]) -> str:
    hint = re.sub(r"[^a-z0-9 _-]", "", str(icon.get("hint", "")).lower())[:40]
    return f"{hint}|{int(icon.get('w', 0)) // 8}x{int(icon.get('h', 0)) // 8}"


class IconNames:
    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.names: Dict[str, Dict[str, str]] = {}
        if path and os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    raw = json.load(fh)
                self.names = raw if isinstance(raw, dict) else {}
            except (OSError, ValueError):
                logger.debug("icon names not read", exc_info=True)

    def name(self, host: str, icon: Dict[str, Any]) -> Optional[str]:
        return (self.names.get(host) or {}).get(icon_key(icon))

    def teach(self, host: str, icon: Dict[str, Any], name: str) -> None:
        self.names.setdefault(host, {})[icon_key(icon)] = re.sub(r"\s+", " ", name).strip()[:40]
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)) or ".", exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as fh:
                json.dump(self.names, fh, ensure_ascii=False, indent=1)
        except OSError:
            logger.debug("icon names not written", exc_info=True)


def icons_phrase(icons: List[Dict[str, Any]], names: IconNames, host: str) -> str:
    if not icons:
        return "Every button on this page has a name of its own; I don't see any bare icons."
    parts = []
    for i in icons[:8]:
        nm = names.name(host, i)
        parts.append(f"{int(i['n']) + 1} {nm}" if nm else f"{int(i['n']) + 1} unnamed" + (f" ({i['hint']})" if i.get("hint") else ""))
    more = f", and {len(icons) - 8} more" if len(icons) > 8 else ""
    return "Icons without a label: " + ", ".join(parts) + more + ". Say “call number” and a number and a name, and I'll remember it for this site."


def scrolls_phrase(scrolls: List[Dict[str, Any]]) -> str:
    if not scrolls:
        return "Nothing on this page scrolls except the page itself."
    parts = []
    for s in scrolls[:6]:
        where = "more below" if s.get("below", 0) > 0 else "at the end"
        parts.append(f"the {s['name']} ({where})")
    return "These scroll: " + ", ".join(parts) + ". Say “scroll the” and a name and “down” or “up”."


def find_area(scrolls: List[Dict[str, Any]], what: str) -> Optional[Dict[str, Any]]:
    want = set(re.findall(r"[a-z0-9]+", (what or "").lower())) - {"the", "page", "area", "panel", "list"}
    if not want:
        return None
    for s in scrolls:
        if want <= set(re.findall(r"[a-z0-9]+", str(s.get("name", "")).lower())):
            return s
    return None
