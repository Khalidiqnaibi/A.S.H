"""
src/senses/uia.py

The front desktop window through Windows UI Automation, as screenmodel nodes. Names only: never a password field, never what is typed in a box.
"""

from __future__ import annotations

import logging
import sys
import time
from typing import Optional

from .screenmodel import Node, Screen

logger = logging.getLogger("ash.senses.uia")

_ROLES = {50000: "button", 50002: "button", 50003: "field", 50004: "field", 50005: "link", 50007: "button",
          50011: "button", 50013: "button", 50019: "button", 50020: "text", 50024: "button"}
_EDIT = 50004
MAX_NODES, MAX_DEPTH, MAX_S = 300, 25, 0.8


def snapshot(title: str = "", proc: str = "") -> Optional[Screen]:
    if not sys.platform.startswith("win"):
        return None
    try:
        import ctypes

        import comtypes
        import comtypes.client
        comtypes.CoInitialize()                               # once per calling thread; repeating it is harmless
        comtypes.client.GetModule("UIAutomationCore.dll")
        from comtypes.gen import UIAutomationClient as U
        auto = comtypes.client.CreateObject(U.CUIAutomation, interface=U.IUIAutomation)
        u32 = ctypes.windll.user32
        u32.GetForegroundWindow.restype = ctypes.c_void_p
        hwnd = u32.GetForegroundWindow()
        if not hwnd:
            return None
        walker = auto.ControlViewWalker
        screen = Screen(proc, title)
        deadline = time.time() + MAX_S
        stack = [(auto.ElementFromHandle(hwnd), 0)]
        while stack and len(screen.nodes) < MAX_NODES and time.time() < deadline:
            el, depth = stack.pop()
            try:
                if el.CurrentIsPassword or (depth and el.CurrentIsOffscreen):
                    continue
                kind = el.CurrentControlType
                role, name = _ROLES.get(kind), " ".join(str(el.CurrentName or "").split())[:120]
                r = el.CurrentBoundingRectangle
                if role and name and r.right > r.left and r.bottom > r.top:
                    states = () if el.CurrentIsEnabled else ("disabled",)
                    screen.nodes.append(Node(role, name, (r.left, r.top, r.right - r.left, r.bottom - r.top), "", "uia", "main", states))
                if kind == _EDIT or depth >= MAX_DEPTH:
                    continue                                  # inside a text box is what the person typed
                kids, child = [], walker.GetFirstChildElement(el)
                while child and len(kids) < MAX_NODES and time.time() < deadline:
                    kids.append((child, depth + 1))
                    child = walker.GetNextSiblingElement(child)
                stack.extend(reversed(kids))
            except Exception:
                continue                                      # an element that vanished while being read
        return screen
    except Exception:
        logger.debug("UI Automation unavailable", exc_info=True)
        return None
