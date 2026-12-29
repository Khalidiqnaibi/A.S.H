"""tst_playverify.py -- after the play key, ASH checks whether something is playing before saying so.
3 Dec 11:20: "play a song" got "Playing." with nothing playing; "no u didnt" was right. Fake sensor only.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_playverify.py"""
import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402

check = tw.check


def with_np(items):
    rt = tm.rig()
    np = types.SimpleNamespace(playing_now=lambda: list(items))
    real = rt.periphery.sensors

    class Sensors(dict):
        def get(self, k, d=None):
            return np if k == "now_playing" else real.get(k, d)
    rt.periphery.sensors = Sensors(real)
    return rt


def main():
    rt = with_np([types.SimpleNamespace(item="Blue in Green by Miles Davis")])
    check("something came on: named", rt._verify_playing("Playing.", wait_s=0.1) == "Playing Blue in Green by Miles Davis.")
    rt = with_np([])
    say = rt._verify_playing("Playing.", wait_s=0.3)
    check("nothing came on: said plainly, with what to do", say.startswith("I pressed play, but nothing seems to be playing"), say)
    rt._front_title = lambda: "Stremio - Freedom to Stream"
    say = rt._verify_playing("Playing.", wait_s=0.1)
    check("Stremio in front: it can't tell, and says so", "can't tell from here whether the video is running" in say, say)
    rt = tm.rig()
    check("no sensor: the key press is said, not a claim", rt._verify_playing("Playing.", wait_s=0.1) == "Pressed play.")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
