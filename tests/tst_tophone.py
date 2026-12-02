"""
tst_tophone.py -- JARVIS 21: 'send my last lesson / today's recap to my phone': a notification on the paired phone with what it carries named; nothing without a paired phone. Reached by meaning (real encoder).

Run:  PYTHONIOENCODING=utf-8 python tests/tst_tophone.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402

check = tw.check


def p1_runtime():
    print(chr(10) + "=== P1. By meaning, in the runtime ===")
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    rt.cfg.life_dir = tempfile.mkdtemp()
    sent = []
    st = rt._learn_store()
    st.items["use fpgas"] = {"summary": "An FPGA is a chip you can rewire in software. You describe a circuit in Verilog and load it onto the board.", "source": "the web", "at": rt.clock()}
    took.clear()
    used, out = rt.say("send my last lesson to my phone")
    check("with no paired phone it says so and sends nothing", not used and out and "isn't connected" in out[-1], f"model={used} took={took} {out[-1:]}")
    rt.phone = type("Ph", (), {"ready": True, "notify": lambda self, text, alert=False: sent.append(text) or True, "slow": lambda self, *a, **k: False, "hear": lambda self, *a, **k: None})()
    for said in ["send my last lesson to my phone", "send the lesson about FPGAs to my phone", "put that explanation on my phone so I can read it later"]:
        sent.clear()
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} sends the FPGA lesson and says what it sent", not used and sent and sent[0].startswith("use fpgas: An FPGA is a chip") and "the lesson “use fpgas”" in out[-1], f"model={used} took={took} sent={sent} {out[-1:]}")
    sent.clear()
    used, out = rt.say("send what I learned today to my phone")
    check("'what I learned today' sends the recap", sent and "use fpgas" in sent[0] and "today's recap" in out[-1], f"{sent} {out[-1:]}")
    for said in ["find my phone", "text Omar I am late"]:
        sent.clear()
        used, out = rt.say(said)
        check(f"{said!r} stays the phone module's own, nothing of ours sent", not sent, f"{sent} {out[-1:]}")


if __name__ == "__main__":
    p1_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
