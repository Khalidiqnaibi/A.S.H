# -*- coding: utf-8 -*-
"""
tst_names.py -- 5 Dec: the notification app was called "SamsungFlux" (the Store package id) and "its samsung flow not flux" went to the model ("You mentioned Samsung Flow not Flux. Is there anything specific..."); a window
title said aloud was a file slug ("the-book-the-ultimate-guide-to-rebuilding-civilization-1nbsp"). Package ids are cleaned and aliased, a correction of a name is learned and kept, titles are said as words.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_names.py
"""

import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
import tst_effects as te  # noqa: E402
from src.daemon import activity, toasts  # noqa: E402

check = tw.check


def n1_units():
    print(chr(10) + "=== N1. Names ===")
    check("the package id of Samsung Flow is called Samsung Flow", toasts.app_name("SAMSUNGELECTRONICSCoLtd.SamsungFlux_wyx1vj98g3asy!App") == "Samsung Flow", toasts.app_name("SAMSUNGELECTRONICSCoLtd.SamsungFlux_wyx1vj98g3asy!App"))
    check("a package id with no alias is split into words, not run together", toasts.app_name("Foo.FooBarBaz_abc!App") == "Foo Bar Baz", toasts.app_name("Foo.FooBarBaz_abc!App"))
    check("WhatsApp keeps its own name", toasts.app_name("5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App") == "WhatsApp")
    toasts.learn_alias("FooBarBaz", "Foo Tools")
    check("a learned alias is used", toasts.app_name("Foo.FooBarBaz_abc!App") == "Foo Tools")
    d = tempfile.mkdtemp()
    p = os.path.join(d, "a.json")
    toasts.save_aliases(p)
    toasts.ALIASES.pop("foobarbaz")
    toasts.load_aliases(p)
    check("aliases survive a restart", toasts.ALIASES.get("foobarbaz") == "Foo Tools")
    toasts.ALIASES.pop("foobarbaz")
    slug = "the-book-the-ultimate-guide-to-rebuilding-civilization-1nbsp"
    check("a file slug is said as words, the junk dropped, and short", activity.say_name(slug) == "the book the ultimate guide to rebuilding civilization" or activity.say_name(slug).startswith("the book the ultimate guide to rebuilding"), activity.say_name(slug))
    check("a real title is left alone", activity.say_name("Samsung Flow") == "Samsung Flow" and activity.say_name("A.S.H - Visual Studio Code") == "A.S.H - Visual Studio Code")


def n2_runtime():
    print(chr(10) + "=== N2. 'It's Samsung Flow, not Flux' in the runtime ===")
    rt = te.rig()
    rt.cfg.life_dir = tempfile.mkdtemp()
    rt.toasts = toasts.Toasts(enabled=True, reader=lambda a: [], clock=lambda: rt.clock())
    base = rt.clock()
    rt.toasts.recent.extend([(base - 60, "Samsung Flux", ""), (base - 30, "WhatsApp", "Omar")])
    n = len(rt.ash.calls)
    rt.say("its samsung flow not flux")
    check("the correction is taken, no model, and said", len(rt.ash.calls) == n and rt.out[-1] == "Okay -- I'll call it Samsung Flow.", rt.out[-1])
    check("what was already kept is renamed, and the name is remembered for the next notification", [a for _w, a, _f in rt.toasts.recent][0] == "Samsung Flow" and toasts.ALIASES.get("samsungflux") == "Samsung Flow"
          and os.path.exists(os.path.join(rt.cfg.life_dir, "app_aliases.json")))
    rt.say("it's pizza not pasta")
    check("a correction about something that is not an app name is not taken here", not rt.out[-1].startswith("Okay -- I'll call it"), rt.out[-1])


if __name__ == "__main__":
    n1_units()
    n2_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
