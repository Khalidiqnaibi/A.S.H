"""featurerig.py -- the real runtime with the real sentence encoder AND the real feature services (media, weather, mail, research, define, clipboard, reminders, desktop), each with a fake executor or
fetcher in place of the machine and the network: nothing is pressed, opened, sent or fetched, but a line is judged by the code that would handle it. (live_ash.py switches these features off, so it can
not tell whether "pause the song" is routed to the media keys; this can.)  rig() returns (runtime, took, fakes)."""
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_desktop as tdk  # noqa: E402
import tst_inbox as tib  # noqa: E402
import tst_media as tmd  # noqa: E402
import tst_realclassifier as trc  # noqa: E402
import tst_weather as twx  # noqa: E402
from src.daemon.devices.clipboard import Clipboard  # noqa: E402
from src.daemon.devices.filesearch import FileSearch  # noqa: E402
from src.daemon.agenda.define import Define, DefineConfig  # noqa: E402
from src.daemon.agenda.reminders import Reminders  # noqa: E402
from src.daemon.agenda.research import Research, ResearchConfig  # noqa: E402


class Fakes:
    pass


def rig():
    rt, took = trc.rig_with_encoder()
    f = Fakes()
    f.media = tmd.mrig()
    rt.media = f.media
    f.weather = twx.wrig(place="Amman")
    rt.weather = f.weather
    f.inbox = tib.rig()
    rt.inbox = f.inbox
    f.define = Define(DefineConfig(enabled=True), fetch=lambda url, to: {"en": [{"partOfSpeech": "noun", "definitions": [{"definition": "A pleasant surprise."}]}]})
    rt.define = f.define
    f.clip = {"text": "meeting notes for monday"}
    rt.clipboard = Clipboard(read=lambda: f.clip["text"], write=lambda s: f.clip.update(text=s) or True)
    f.reminders = Reminders(path=os.path.join(tempfile.mkdtemp(), "r.json"), clock=time.time)
    rt.reminders = f.reminders
    f.research = Research(ResearchConfig(), lookup=None, clock=time.time, background=False)
    rt.research = f.research
    f.desktop = tdk.drig()
    rt.desktop = f.desktop
    d = tempfile.mkdtemp()
    for nm in ("cv.txt", "university transcript.txt", "tax return.txt", "rental agreement.txt"):
        open(os.path.join(d, nm), "w").write(nm)
    f.files = FileSearch(folders=[d], index_path=os.path.join(d, "idx.json"), embed=lambda ts: [[1.0, 0.0]] * len(ts), clock=time.time)
    rt.filesearch = f.files
    rt._doctor_checks = []
    return rt, took, f
