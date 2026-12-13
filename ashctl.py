#!/usr/bin/env python3
"""
ashctl.py -- talk to a running ASH daemon.

    python ashctl.py status
    python ashctl.py sensors
    python ashctl.py say "what was I doing an hour ago"
    python ashctl.py why
    python ashctl.py pause / resume        # privacy: halt sensitive sensors
    python ashctl.py mute / unmute         # attention: stay quiet, keep watching
    python ashctl.py enable microphone
    python ashctl.py disable screenshot
    python ashctl.py sleep                 # force a consolidation pass
    python ashctl.py rollup                # force journal -> episodic memory
    python ashctl.py history               # last 50 decision traces (json)
    python ashctl.py history 200            # last N decision traces
    python ashctl.py history-export out.json  # write history to a file for
                                               # tools/web/decision_explorer.html
    python ashctl.py game                  # is game mode on (a game is up, ASH is out of the way)
    python ashctl.py wonders               # what ASH is wondering about
    python ashctl.py wonder off|on         # master switch
    python ashctl.py wonder dismiss <id>   # drop one question
    python ashctl.py wonder snooze 120     # no questions for 2 hours
    python ashctl.py activity              # what it has learned you do, and what it connects to
    python ashctl.py activity forget       # clear it
    python ashctl.py profile               # what you (and the people you mention) like and dislike
    python ashctl.py profile forget [name] # forget one person's tastes, or everyone's
    python ashctl.py vision                # who and what it can recognise, and what the camera features are doing
    python ashctl.py mind [--root DIR] [--out FILE] [--open]   # what it learned and how it keeps it, as a page (works without the daemon)
    python ashctl.py hud                   # the heads-up widget: a small always-on-top panel (clock, what's next, who's here)
    python ashctl.py vision doctor         # will it work here? takes one picture, tests each model, says how long it took
    python ashctl.py vision forget [name]  # forget one person or thing it was shown, or everyone and everything
    python ashctl.py vision install        # the face models it needs: says what would be downloaded; add --yes to do it
    python ashctl.py followups             # events it will ask how they went
    python ashctl.py followups dismiss <id>
    python ashctl.py corrections           # readings you corrected ("no, I meant ...")
    python ashctl.py corrections forget
    python ashctl.py routines              # openings it noticed, and the routines you kept
    python ashctl.py briefing [morning|evening]   # the briefing it would give now
    python ashctl.py watches [stop]        # what it is watching for you
    python ashctl.py review [days]         # what ASH said, how it landed, what to tune
    python ashctl.py shutdown

    python ashctl.py simulate mic hey ash what time is it
    python ashctl.py simulate active_window switched to Notepad
    python ashctl.py simulate idle 120
    python ashctl.py simulate battery_critical
    python ashctl.py simulate battery_low
    python ashctl.py simulate cpu_high

`say` waits as long as the brain is allowed to take (ASH_LLM_TIMEOUT, 300s
by default, plus a margin), because a full cognitive cycle on a CPU-bound
local model is minutes rather than seconds. Everything else answers out of
in-memory state and gives up after ASH_CTL_TIMEOUT (30s), so a wedged daemon
still looks wedged instead of hanging the terminal.

`pause` and `mute` are different on purpose: pause stops *perceiving*
(microphone, camera, screen), mute stops *speaking* while continuing to
observe and remember. In a meeting you usually want pause; while
concentrating you usually want mute.

`simulate` injects a synthetic sensor event through the exact same
AttentionGate/journal/response path a real sensor's event takes -- no
hardware, no quiet room, no draining a real battery required. `mic` runs
through the same src/senses/address.py scorer real speech does -- including
the follow-up window, so `simulate mic what about tomorrow` lands
differently moments after ASH has spoken than it does cold; the
system presets (battery_low/battery_critical/cpu_high) match the real
salience/urgency numbers src/senses/devices.py uses for those conditions.
It's injected async (queued for the next tick, same as real sensors) --
follow up with `why` or `status` a moment later to see what happened.

`why` shows the most recent cognitive cycle only -- the next ambient tick
(idle/window-switch/etc. observations run every few seconds regardless)
overwrites it. `history` returns the rolling buffer of recent cycles
(bounded, oldest dropped) so a decision is still inspectable afterwards.
`history-export` writes that buffer to a JSON file that
tools/web/decision_explorer.html (open it directly in a browser, no server needed)
can load to show a timeline of decisions with a click-through board-vote
breakdown per decision.
"""

import json
import os
import sys

# A response containing an em dash or a narrow no-break space (e.g. from
# date_time_tool) can raise UnicodeEncodeError on a non-UTF-8 Windows
# console codepage. A global sys.stdout.reconfigure() "fixed" that but was
# found (on a real air-gapped machine, in ashd.py's own process) to crash
# an unrelated native library's import outright -- so instead of touching
# the stream globally, _safe_print() below catches it only where printed
# text is actually shown, at these two call sites.
def _safe_print(text: str, **kwargs):
    try:
        print(text, **kwargs)
    except UnicodeEncodeError:
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        print(text.encode(enc, errors="replace").decode(enc, errors="replace"), **kwargs)

sys.path.insert(0, __file__.rsplit("/", 1)[0] if "/" in __file__ else ".")

from src.daemon.service import control_client  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2

    if sys.argv[1] == "history-export":
        if len(sys.argv) < 3:
            print("usage: ashctl.py history-export <path.json> [n]", file=sys.stderr)
            return 2
        out_path = sys.argv[2]
        n = sys.argv[3] if len(sys.argv) > 3 else ""
        try:
            reply = control_client(f"history {n}".strip())
        except ConnectionRefusedError:
            print("No ASH daemon listening on 127.0.0.1:8787. Is ashd.py running?",
                  file=sys.stderr)
            return 1
        except Exception as e:
            print(f"Control error: {e}", file=sys.stderr)
            return 1
        if not reply.get("ok"):
            print(json.dumps(reply, indent=2, default=str), file=sys.stderr)
            return 1
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(reply.get("history", []), f, indent=2, default=str)
        _safe_print(f"Wrote {len(reply.get('history', []))} traces to {out_path}")
        return 0

    if sys.argv[1:2] == ["doctor"]:
        # What is missing on this machine and the command that fixes each; needs no daemon.
        from src.daemon.devices import doctor
        print(doctor.report(doctor.run()))
        return 0

    if sys.argv[1:2] == ["mind"]:
        # Read-only: reads the saved graph and memory files and writes one HTML file. No daemon, no model, no writes to memory.
        import argparse
        ap = argparse.ArgumentParser(prog="ashctl.py mind")
        ap.add_argument("--root", default=os.getcwd(), help="the ASH folder whose state/ and memory files to read")
        ap.add_argument("--out", default="", help="where to write the page (default state/exports/mind.html)")
        ap.add_argument("--open", action="store_true", help="open it in the browser")
        a = ap.parse_args(sys.argv[2:])
        from src.daemon.memory import mind
        root = os.path.abspath(a.root)
        data = mind.build(state_dir=os.path.join(root, "state"), entities_path=os.path.join(root, "entities.json"),
                          episodic_path=os.path.join(root, "episodic_memory.jsonl"),
                          core_path=os.path.join(root, "core_memory.json"))
        out = a.out or os.path.join(os.getcwd(), "state", "exports", "mind.html")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(mind.standalone_html(data, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "ui", "static", "mind.html")))
        g = data.get("graph") or {}
        _safe_print(f"Wrote {out}: {g.get('stats', {}).get('concepts', 0)} concepts, {g.get('stats', {}).get('synapses', 0)} wires, "
                    f"{len([f for f in data['findings'] if f['level'] != 'info'])} things to fix.")
        if a.open:
            import webbrowser
            webbrowser.open("file:///" + os.path.abspath(out).replace(os.sep, "/"))
        return 0

    if sys.argv[1:3] == ["vision", "install"]:
        # Local, and the only thing here that touches the network -- never without --yes.
        from src.vision import models as vision_models
        return vision_models.cli(sys.argv[3:], out=_safe_print)

    cmd = " ".join(sys.argv[1:])
    try:
        reply = control_client(cmd)
    except ConnectionRefusedError:
        print("No ASH daemon listening on 127.0.0.1:8787. Is ashd.py running?",
              file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Control error: {e}", file=sys.stderr)
        return 1

    if "report" in reply and isinstance(reply["report"], str):
        _safe_print(reply["report"])
    elif "text" in reply:
        _safe_print(reply["text"])
    else:
        print(json.dumps(reply, indent=2, default=str))
    return 0 if reply.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
