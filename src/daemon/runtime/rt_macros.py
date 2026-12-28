"""
Macros and page areas (devices/macros.py, devices/uilabels.py): "start recording a macro called export", "stop recording", "run export", "stop the macro"; "which icons are on this page",
"call number 3 download", "scroll the sidebar down". Nothing here needs a connection. Recording keeps only what ASH itself pressed or typed after the person said to record.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from typing import Tuple

logger = logging.getLogger("ash.daemon.ambient")

_LEAD = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|so|please)[,\s]+)*"
_NAME = r"(?P<n>[a-z0-9][a-z0-9 '\-]{0,40}?)"


class MacroMixin:
    _MAC_START = re.compile(_LEAD + r"(?:(?:start|begin)\s+recording(?:\s+(?:a\s+)?(?:macro|shortcut))?|record\s+(?:a\s+)?(?:macro|shortcut))(?:\s+(?:called|named|for|as)\s+" + _NAME + r")?\W*$", re.I)
    _MAC_STOP = re.compile(_LEAD + r"(?:stop|finish|end|save)\s+(?:the\s+)?recording\W*$", re.I)
    _MAC_CANCEL = re.compile(_LEAD + r"(?:cancel|discard|scrap)\s+(?:the\s+)?recording\W*$", re.I)
    _MAC_RUN = re.compile(_LEAD + r"(?:run|play|do|use)\s+(?:the\s+)?(?:macro|shortcut)\s+" + _NAME + r"\W*$", re.I)
    _MAC_RUN_BARE = re.compile(_LEAD + r"(?:run|play|do)\s+" + _NAME + r"(?:\s+(?:macro|shortcut))?\W*$", re.I)
    _MAC_LIST = re.compile(_LEAD + r"(?:what|which|list)\s+(?:are\s+)?(?:my\s+|the\s+)?(?:macros|shortcuts)(?:\s+do\s+i\s+have)?\W*$", re.I)
    _MAC_DEL = re.compile(_LEAD + r"(?:delete|remove|forget)\s+(?:the\s+)?(?:macro|shortcut)\s+" + _NAME + r"\W*$", re.I)
    _MAC_HALT = re.compile(_LEAD + r"(?:stop|cancel|abort)\s+(?:the\s+)?(?:macro|shortcut)\W*$", re.I)
    _PG_ICONS = re.compile(_LEAD + r"(?:what|which|list|show)\s+(?:are\s+)?(?:the\s+)?(?:icons|unlabell?ed\s+(?:icons|buttons))(?:\s+(?:are\s+)?(?:on|in)\s+(?:this|the)\s+page|\s+here)?\W*$", re.I)
    _PG_SCROLLS = re.compile(_LEAD + r"(?:what|which|list|show)\s+(?:parts?|areas?|panels?|sections?)\s+(?:of\s+(?:this|the)\s+page\s+)?(?:can\s+)?scroll\W*$", re.I)
    _PG_TEACH = re.compile(_LEAD + r"(?:call|name)\s+(?:icon\s+|number\s+)(?P<k>\d{1,2})\s+(?P<name>[a-z0-9 '\-]{2,40})\W*$", re.I)
    _PG_SCROLL = re.compile(_LEAD + r"scroll\s+(?:the\s+)?(?P<what>[a-z0-9 '\-]{2,40}?)\s+(?P<d>up|down)\W*$", re.I)

    # -- state ------------------------------------------------------------------------------------------------------------------------------------------------
    def _macros_obj(self):
        m = self.__dict__.get("_macros")
        if m is None:
            from ..devices.macros import Macros
            base = getattr(self.cfg, "corpus_path", None)
            m = self.__dict__["_macros"] = Macros(os.path.join(os.path.dirname(os.path.abspath(base)), "macros.json") if base else None, clock=lambda: self.clock())
        return m

    def _macro_names(self):
        try:
            return self._macros_obj().names()
        except Exception:
            return []

    def _macro_blocked(self, title: str) -> bool:
        try:
            aw = getattr(self.periphery, "sensors", {}).get("active_window")
            return bool(aw is not None and title and aw.is_blocked(title))
        except Exception:
            return False

    def _macro_run(self, name: str, now: float, wait: bool = True) -> Tuple[bool, str]:
        from ..devices import macros as M
        mac = self._macros_obj()
        m = mac.get(name)
        c = getattr(self, "control", None)
        if m is None:
            return False, f"I don't have a macro called {name}."
        if c is None or not getattr(getattr(c, "cfg", None), "enabled", False):
            return False, "Keyboard and mouse control is off, so I can't run a macro."
        if mac.rec is not None:
            return False, "I'm recording right now. Say “stop recording” first."
        if self.__dict__.get("_macro_running"):
            return False, "A macro is already running."
        self._macro_running, self._macro_stop = True, False

        def perform(a, title) -> bool:
            before = (c.stats["failed"], c.stats["refused"])
            c._do(a, self.clock(), title, False, False, confirmed=True)
            return (c.stats["failed"], c.stats["refused"]) == before

        try:
            return M.run(m, perform, self._front_title, self._macro_blocked, lambda: bool(self.privacy.paused),
                         lambda: bool(self.__dict__.get("_macro_stop")) or M.pause_key_down())
        finally:
            self._macro_running = False

    # -- the lines --------------------------------------------------------------------------------------------------------------------------------------------
    def _macro_say(self, ev, line: str) -> bool:
        self._wonder_say(ev, type("R", (), {"say": line, "outcome": "answered"})())
        return True

    def _macro_request(self, ev, now: float) -> bool:
        if not self._user_source(ev) or self._is_guest(ev) or not self._meant_for_ash(ev):
            return False
        text = str(getattr(ev, "text", "") or "").strip()
        if not text or len(text) > 160:
            return False
        mac = self._macros_obj()
        m = self._MAC_START.match(text)
        if m:
            name = (m.group("n") or "").strip()
            c = getattr(self, "control", None)
            if c is None or not getattr(getattr(c, "cfg", None), "enabled", False):
                return self._macro_say(ev, "Keyboard and mouse control is off, so there's nothing for me to record.")
            if not name:
                return self._macro_say(ev, "What should I call it? Say “start recording a macro called” and the name.")
            why = mac.start(name, self._front_title())
            if why:
                return self._macro_say(ev, why)
            c.recorder = mac.note
            return self._macro_say(ev, f"Recording “{name}”. Tell me what to press or type; I only keep my own key presses and typing. Say “stop recording” when you're done.")
        if self._MAC_STOP.match(text) or self._MAC_CANCEL.match(text):
            keep = bool(self._MAC_STOP.match(text))
            if mac.rec is None:
                return self._macro_say(ev, "I'm not recording anything.")
            c = getattr(self, "control", None)
            if c is not None:
                c.recorder = None
            name, n, skipped = mac.stop(save=keep)
            if not keep:
                return self._macro_say(ev, "Dropped it. Nothing was saved.")
            if not n:
                return self._macro_say(ev, "There was nothing to keep, so I didn't save it." + (f" ({skipped[0]}.)" if skipped else ""))
            return self._macro_say(ev, f"Saved “{name}” with {n} step{'s' if n != 1 else ''}." + (f" Note: {skipped[0]}." if skipped else "") + " Say “run " + name + "” any time; the Pause key stops it.")
        if self._MAC_LIST.match(text):
            names = mac.names()
            return self._macro_say(ev, ("Your macros: " + ", ".join(names) + ".") if names else "You haven't saved any macros yet. Say “start recording a macro called” and a name.")
        m = self._MAC_DEL.match(text)
        if m:
            return self._macro_say(ev, f"Deleted {m.group('n')}." if mac.delete(m.group("n")) else f"I don't have a macro called {m.group('n')}.")
        if self._MAC_HALT.match(text) and self.__dict__.get("_macro_running"):
            self._macro_stop = True
            return self._macro_say(ev, "Stopping it.")
        m = self._MAC_RUN.match(text) or self._MAC_RUN_BARE.match(text)
        if m and (mac.get(m.group("n")) is not None or self._MAC_RUN.match(text)):
            name = m.group("n")

            def go():
                ok, say = self._macro_run(name, self.clock(), wait=True)
                try:
                    self._macro_say(ev, say)
                except Exception:
                    logger.debug("macro result not said", exc_info=True)

            if mac.get(name) is None:
                return self._macro_say(ev, f"I don't have a macro called {name}.")
            threading.Thread(target=go, name="ash-macro", daemon=True).start()          # not on the loop: a macro can take seconds, and ASH must hear “stop”
            return True
        return self._page_areas_request(ev, now, text)

    # -- icons and scroll areas of the page in front ---------------------------------------------------------------------------------------------------------
    def _page_areas_request(self, ev, now: float, text: str) -> bool:
        bt = self.periphery.sensors.get("browser_tabs") if getattr(self, "periphery", None) is not None else None
        if bt is None or not hasattr(bt, "page_areas") or not bt.page_connected():
            return False                                   # no page access: the line goes on to the rest (the screen reader, the model)
        from ..devices import uilabels
        names = self.__dict__.get("_icon_names")
        if names is None:
            base = getattr(self.cfg, "corpus_path", None)
            names = self.__dict__["_icon_names"] = uilabels.IconNames(os.path.join(os.path.dirname(os.path.abspath(base)), "icon_names.json") if base else None)
        if self._PG_ICONS.match(text):
            r = bt.page_areas()
            if r is None or r.get("blocked"):
                return False
            return self._macro_say(ev, uilabels.icons_phrase(r.get("icons", []), names, str(r.get("host", "page"))))
        if self._PG_SCROLLS.match(text):
            r = bt.page_areas()
            if r is None or r.get("blocked"):
                return False
            return self._macro_say(ev, uilabels.scrolls_phrase(r.get("scrolls", [])))
        m = self._PG_TEACH.match(text)
        if m:
            r = bt.page_areas()
            if r is None or r.get("blocked"):
                return False
            icon = next((i for i in r.get("icons", []) if int(i["n"]) + 1 == int(m.group("k"))), None)
            if icon is None:
                return self._macro_say(ev, f"There's no icon number {m.group('k')} on this page.")
            names.teach(str(r.get("host", "page")), icon, m.group("name"))
            return self._macro_say(ev, f"Okay, number {m.group('k')} is {m.group('name').strip()} on this site from now on.")
        m = self._PG_SCROLL.match(text)
        if m:
            r = bt.page_areas()
            if r is None or r.get("blocked"):
                return False
            area = uilabels.find_area(r.get("scrolls", []), m.group("what"))
            if area is None:
                return False                               # not one of this page's areas: plain "scroll down" is the control's
            ok = bt.page_scroll(int(area["n"]), 400 if m.group("d").lower() == "down" else -400)
            return self._macro_say(ev, f"Scrolled the {area['name']} {m.group('d').lower()}." if ok else f"I couldn't scroll the {area['name']}.")
        return False
