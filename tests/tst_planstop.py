"""A failed step stops the plan; the rest is named, not run."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.daemon.agenda.tasks import Tasks


def main():
    r = [{"step": "open Claude", "said": "Opened Claude."}, {"step": "switch to Claude", "said": "", "why": "no window"}, {"step": "shut down", "said": "", "skipped": True}]
    s = Tasks.summary(r)
    assert "I couldn't do: switch to Claude (no window)" in s and "did not do: shut down" in s and "I couldn't do: switch to Claude (no window), shut down" not in s, s
    print("planstop ok")


if __name__ == "__main__":
    main()
