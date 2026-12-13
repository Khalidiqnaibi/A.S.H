"""7 Dec: 'learn how to copy and paste' kept dictionary boilerplate as the lesson."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.daemon.learn import learnweb as lw


def main():
    assert lw.is_junk("Copy: Look up copy in Wiktionary, the free dictionary.")
    assert lw.is_junk("What it is: Paste: up paste in Wiktionary")
    assert lw.is_junk("You've mentioned learning from a video before.")
    assert not lw.is_junk("Press Ctrl plus C to copy, then Ctrl plus V to paste.")
    item = {"summary": "Copy: Look up copy in Wiktionary, the free dictionary.", "source": "google"}
    assert not lw.sound("copy", item)
    print("junklessons ok")


if __name__ == "__main__":
    main()
