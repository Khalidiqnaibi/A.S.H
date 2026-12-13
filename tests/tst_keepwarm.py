"""tst_keepwarm.py -- N2, keep the model warm: with keep_warm_s set, a model used in the last half hour is asked (an empty prompt, nothing generated, keep_alive 10m) to stay loaded every keep_warm_s seconds, so the
first answer is not a cold load. Never when it is off (the default), when the model was unloaded on purpose, when memory is at 80% or more, during a call/presentation/game, when nobody asked anything for half an
hour, or for a model that is not on this machine. A fake poster records the request: nothing goes anywhere. Run:  python tests/tst_keepwarm.py"""
import os
import sys
import tempfile
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_modellast as tm  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.devices.gamemode import warm_ollama  # noqa: E402

check = tw.check


def main():
    sent = []
    post = lambda url, body: sent.append((url, body))  # noqa: E731
    print("\n=== W1. The request ===")
    check("an empty prompt, keep_alive, a local model only", warm_ollama("mistral:latest", "http://127.0.0.1:11434/api/chat", post=post) and b'"prompt": ""' in sent[-1][1] and b"keep_alive" in sent[-1][1] and sent[-1][0].endswith("/api/generate"))
    check("a remote address is refused", warm_ollama("m", "http://10.0.0.5:11434/api/chat", post=post) is False)
    print("\n=== W2. When ASH asks ===")
    rt = tm.rig()
    rt.ash.llm = NS(_ollama_model="mistral:latest", _ollama_url="http://127.0.0.1:11434/api/chat")
    rt._memory_percent = lambda: 40.0
    now = 10000.0
    rt._last_model_at = now - 60
    check("off by default: no request", rt._keep_model_warm(now, post=post) is False)
    rt.cfg.keep_warm_s = 240.0
    n = len(sent)
    check("on, model used a minute ago: asked once", rt._keep_model_warm(now, post=post) is True and len(sent) == n + 1)
    check("not again within the interval", rt._keep_model_warm(now + 100, post=post) is False)
    check("again after it", rt._keep_model_warm(now + 300, post=post) is True)
    rt._last_model_at = now - 4000
    check("nobody asked anything for an hour: let it go cold", rt._keep_model_warm(now + 700, post=post) is False)
    rt._last_model_at = now + 600
    rt._model_unloaded = True
    check("unloaded on purpose: not warmed", rt._keep_model_warm(now + 1000, post=post) is False)
    rt._model_unloaded = False
    rt._memory_percent = lambda: 91.0
    check("memory at 91%: not warmed", rt._keep_model_warm(now + 1000, post=post) is False)
    rt._memory_percent = lambda: 40.0
    rt._avail = NS(state="call")
    check("in a call: not warmed", rt._keep_model_warm(now + 1000, post=post) is False)
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
