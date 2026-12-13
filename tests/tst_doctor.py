"""tst_doctor.py -- the setup doctor: what is missing and the command that fixes it, with injected probes (nothing on this machine is looked at, changed or installed) and, once, the real probes on this
machine to see they run. The spoken form, the terminal report, and the question ("check your setup") through the real runtime. Run:  PYTHONIOENCODING=utf-8 python tests/tst_doctor.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.devices import doctor  # noqa: E402

check = tw.check


def probes(missing=(), spacy=True, ollama=("mistral:latest",), py=(3, 11, 3)):
    return {"module": lambda m: m not in missing, "spacy_model": lambda: spacy, "ollama": lambda url: None if ollama is None else list(ollama), "python": lambda: py}


def main():
    print("\n=== Y1. A complete machine ===")
    cs = doctor.run(probes())
    check("nothing to fix", all(c.ok for c in cs) and doctor.say(cs).startswith("My setup is complete") and "Everything needed is in place." in doctor.report(cs), doctor.report(cs))
    print("\n=== Y2. A new user's machine ===")
    cs = doctor.run(probes(missing=("spacy", "sentence_transformers", "cv2"), spacy=False, ollama=None))
    by = {c.name: c for c in cs}
    check("missing core packages are named, with the one command", not by["core packages"].ok and "spacy==3.8.11" in by["core packages"].detail and by["core packages"].fix == "pip install -r requirements.txt")
    check("the spaCy model has its command", by["spaCy name model (en_core_web_sm)"].fix == "python -m spacy download en_core_web_sm")
    check("Ollama not running is optional, and says how to start", not by["Ollama running"].ok and not by["Ollama running"].need and "ollama pull mistral" in by["Ollama running"].fix)
    check("an optional package is listed as optional", any(c.name.startswith("optional: the camera") and not c.need for c in cs))
    rep = doctor.report(cs)
    check("the report says to fix, and what is optional", "To fix:" in rep and "(optional)" in rep and "[XX] core packages" in rep, rep)
    sp = doctor.say(cs)
    check("the spoken form leads with what is needed", sp.startswith("Missing and needed: core packages") and "spaCy" in sp, sp)
    print("\n=== Y3. Ollama is there but the model was never pulled; an old Python ===")
    cs = doctor.run(probes(ollama=["llama3:8b"], py=(3, 9, 1)))
    by = {c.name: c for c in cs}
    check("the model is named and the pull command given", not by["language model (mistral:latest)"].ok and by["language model (mistral:latest)"].fix == "ollama pull mistral")
    check("Python 3.9 is flagged", not by["Python 3.10 - 3.12"].ok)
    print("\n=== Y4. The real probes run here ===")
    real = doctor.run()
    check("they return checks and none raises", len(real) >= 4 and all(isinstance(c.name, str) for c in real), str([c.name for c in real]))
    print("\n=== Y5. Asking ===")
    for t in ["check your setup", "is everything installed", "what is missing", "run the doctor"]:
        check(f"{t!r} asks", doctor.asks(t))
    for t in ["check my memory", "what time is it", "test yourself"]:
        check(f"{t!r} does not", not doctor.asks(t))
    import tst_modellast as tm
    rt = tm.rig()
    rt._doctor_checks = doctor.run(probes(missing=("spacy",), spacy=False))
    used, said = rt.say("check your setup")
    check("through the runtime: answered by rule, no model", not used and said and said[-1].startswith("Missing and needed: core packages"), f"{used} {said}")
    print("=== Y5. It suggests the download, and installs only after a yes ===")
    cs = doctor.run(probes(missing=("rapidocr_onnxruntime", "webrtcvad", "kokoro_onnx")))
    q = doctor.offer(cs)
    check("the offer names each piece and what it is for", q and "rapidocr-onnxruntime (reading the screen)" in q and "webrtcvad" in q and "kokoro" not in q, str(q))
    check("nothing missing, no offer", doctor.offer(doctor.run(probes())) is None)
    check("what are you missing asks", doctor.asks("what are you missing"))
    rt = tm.rig()
    rt._doctor_checks = cs
    got = []
    rt._installer = lambda names: (got.append(list(names)) or {n: True for n in names})
    rt._install_inline = True
    used, said = rt.say("what are you missing")
    check("it asks whether to download", said and "Want me to download" in said[-1], str(said))
    check("nothing was installed before the yes", got == [])
    used, said = rt.say("Yes.")
    check("a yes installs exactly what was offered", got == [["rapidocr-onnxruntime", "webrtcvad"]], str(got))
    check("it says it is done and needs a restart", any("Installed rapidocr-onnxruntime" in x and "restart" in x for x in said), str(said))
    rt = tm.rig()
    rt._doctor_checks = cs
    got = []
    rt._installer = lambda names: (got.append(list(names)) or {})
    rt._install_inline = True
    rt.say("what are you missing")
    used, said = rt.say("No.")
    check("a no installs nothing", got == [] and said and "won't download" in said[-1], str(said))

    print("=== Y5b. Without the daemon's permission the real installer installs nothing ===")
    os.environ.pop("ASH_ALLOW_INSTALL", None)
    check("pip_install refuses outside ashd", doctor.pip_install(["definitely-not-a-package"]) == {"definitely-not-a-package": False})
    print("=== Y6. Offered once at a calm moment, not again for a week after a no ===")
    rt = tm.rig()
    rt._doctor_checks = cs
    now = rt.clock()
    got = rt._missing_tools_note(None, now)
    check("a free moment offers the download", got and "Want me to download" in got[0], str(got))
    check("not twice in a day", rt._missing_tools_note(None, now + 3600) is None)
    rt._installer = lambda names: {}
    used, said = rt.say("No.")
    check("a no is kept", said and "in a week" in said[-1], str(said))
    check("and it is not offered for a week", rt._missing_tools_note(None, now + 3 * 86400) is None and rt._missing_tools_note(None, now + 8 * 86400) is not None)

    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
