"""tst_expected.py -- ASH told the person exactly what to say ('Say "open Claude"'); a spoken line that sounds like it, soon after, is taken as it.
5 Dec 23:45: 'Organ, Claude.' was heard, scored as not for ASH, and the person had to say it again.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_expected.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
from src.senses.base import Modality, SensorEvent  # noqa: E402

check = tw.check


def ev(text, addressed=False, conf=0.48):
    return SensorEvent(source="microphone", modality=Modality.TEXT, text=text, addressed=addressed, meta={"address": {"confidence": conf}})


def main():
    rt = tm.rig()
    rt._last_out, rt._last_out_at = 'Claude isn’t open. Want me to open it? Say “open Claude”.', rt.clock()
    e = ev("Organ, Claude.")
    rt._expected_phrase(e)
    check("'Organ, Claude.' is the phrase ASH asked for, and said to ASH", e.text == "open Claude" and e.addressed and e.meta.get("heard_as") == "Organ, Claude.", f"{e.text} {e.addressed}")
    e = ev("open chrome")
    rt._expected_phrase(e)
    check("a different app is not swapped in", e.text == "open chrome", e.text)
    e = ev("what time is it")
    rt._expected_phrase(e)
    check("an unrelated line is left alone", e.text == "what time is it" and not e.addressed)
    e = ev("open Claude")
    rt._expected_phrase(e)
    check("said exactly: for ASH", e.text == "open Claude" and e.addressed)
    rt._last_out_at = rt.clock() - 120
    e = ev("Organ, Claude.")
    rt._expected_phrase(e)
    check("two minutes later: left alone", e.text == "Organ, Claude.")
    far = ev("Organ, Claude.", conf=0.05)
    rt._last_out_at = rt.clock()
    rt._expected_phrase(far)
    check("overheard (scored far from ASH): the words may be fixed, but it is not made a line for ASH", not far.addressed, str(far.addressed))
    typed = SensorEvent(source="console", modality=Modality.TEXT, text="Organ, Claude.", addressed=True)
    rt._last_out_at = rt.clock()
    rt._expected_phrase(typed)
    check("a typed line is what was typed", typed.text == "Organ, Claude.")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
