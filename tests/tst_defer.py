"""tst_defer.py -- with memory critical a question for the language model is kept, not sent (29 Nov: at 95% the model failed after two minutes of "One sec / Still working on it"); rules still answer;
when memory is back under the question is asked, with a line saying so; an old one is dropped; three at most. The test rig; nothing real.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_defer.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402

check = tw.check


def main():
    print("\n=== D1. Memory critical: the question is kept, not sent ===")
    rt = tm.rig()
    rt.cfg.defer_mem_pct = 92.0
    mem = [95.0]
    rt._memory_percent = lambda: mem[0]
    q = "write me a limerick about a lighthouse keeper"
    used, said = rt.say(q)
    check("the model is not asked, and the line says why and what still works", not used and said and "Memory is at 95%" in said[-1] and "I'll answer it when memory frees up" in said[-1], f"{used} {said}")
    check("the question is kept", [d["text"] for d in rt._deferred] == [q], str(getattr(rt, "_deferred", None)))
    used, said = rt.say("what model are you running")
    check("a rule still answers at 95%", not used and said and "thinking with" in said[-1].lower() or (said and "model" in said[-1].lower()), f"{used} {said}")
    print("\n=== D2. Memory back under: it is asked ===")
    n = len(rt.calls)
    rt._deferred_step(rt.clock())
    check("not while memory is still within five points of the limit", len(rt.calls) == n and len(rt._deferred) == 1)
    mem[0] = 70.0
    out_before = []
    sink = rt.response_sink
    rt.response_sink = lambda text, meta: (out_before.append(text), sink(text, meta))
    rt._deferred_step(rt.clock())
    rt._tick()
    check("then it goes to the model, with a line saying it is the earlier question", len(rt.calls) == n + 1 and rt.calls[-1] == q and any("You asked me earlier" in t for t in out_before), f"{rt.calls[-2:]} {out_before}")
    check("and is not kept any more", not rt._deferred)
    print("\n=== D2b. Moved on, or about what is in front of them: not answered late ===")
    rt = tm.rig()
    rt.cfg.defer_mem_pct = 92.0
    mem = [95.0]
    rt._memory_percent = lambda: mem[0]
    rt.say("write me a limerick about a lighthouse keeper")
    rt.clock = (lambda c=rt.clock: c() + 60.0)
    rt.say("what model are you running")                  # the person said something else since
    mem[0] = 50.0
    n = len(rt.calls)
    out = []
    sink = rt.response_sink
    rt.response_sink = lambda text, meta: (out.append(text), sink(text, meta))
    rt._deferred_step(rt.clock())
    check("not asked: a line said since means they moved on", len(rt.calls) == n and not rt._deferred and any("moved on" in t for t in out), f"{rt.calls[n:]} {out}")
    rt = tm.rig()
    rt.cfg.defer_mem_pct = 92.0
    rt._memory_percent = lambda: 95.0
    used, said = rt.say("tell me what you suggest for this diagram")
    check("a question about what is in front of them is not promised an answer later", not used and said and "won't keep it" in said[-1] and not getattr(rt, "_deferred", []), f"{used} {said}")
    rt._memory_percent = lambda: 40.0
    n = len(rt.calls)
    rt._deferred_step(rt.clock())
    check("and is never replayed against a later screen", len(rt.calls) == n and not getattr(rt, "_deferred", []), str(rt.calls[n:]))
    print("\n=== D2c. A fragment is not kept ===")
    rt = tm.rig()
    rt.cfg.defer_mem_pct = 92.0
    rt._memory_percent = lambda: 97.0
    used, said = rt.say("Southerly, our own.")         # a real 5 Dec garble
    check("a short fragment is said plainly and not kept", not used and not getattr(rt, "_deferred", []) and said and "too short" in said[-1], f"{used} {said} {getattr(rt, '_deferred', None)}")
    print("\n=== D3. Three at most, and the old ones go ===")
    rt = tm.rig()
    rt.cfg.defer_mem_pct = 92.0
    rt._memory_percent = lambda: 96.0
    for i in range(4):
        used, said = rt.say(f"tell me a long story number {i} about a dragon")
    check("a fourth is said plainly, not kept", len(rt._deferred) == 3 and "already holding three" in said[-1], f"{len(rt._deferred)} {said}")
    rt._memory_percent = lambda: 40.0
    rt._deferred[0]["at"] = rt.clock() - 8000.0
    rt._deferred_step(rt.clock())
    check("one that is two hours old is dropped, not asked", all("number 0" not in d["text"] for d in rt._deferred) and len(rt.calls) == 0, f"{[d['text'] for d in rt._deferred]} {rt.calls}")
    rt2 = tm.rig()
    rt2._memory_percent = lambda: 99.0
    used, said = rt2.say("write me a limerick about a lighthouse keeper")
    check("off by default: a bare runtime sends it", used)
    print("\n=== D6. Memory critical: what the clock and the calculator answer is still answered (6 Dec live run: 'what's the date' and '12 times 12' were held at 94%) ===")
    rt = tm.rig()
    rt.cfg.defer_mem_pct = 92.0
    rt._memory_percent = lambda: 94.0
    asked = []
    model = rt.ash.think

    def think(query, image=None, context="", fast_only=False):
        asked.append((query, fast_only))
        if "times" in query:
            r = tw.Resp("144")
            r.pathway = type("P", (), {"value": "fast"})()
            r.tool_used = "calculate"
            return r
        return None if fast_only else model(query, image, context)
    rt.ash.think = think
    used, said = rt.say("what is 12 times 12")
    check("a sum the brain answers by its calculator is answered, not held", said and said[-1].startswith("144") and not getattr(rt, "_deferred", None), f"{said} {asked}")
    check("and the brain was told to stay off the model", asked and asked[-1][1] is True, str(asked))
    used, said = rt.say("write me a limerick about a lighthouse keeper")
    check("a line that needs the model is still held", not used and said and "Memory is at 94%" in said[-1] and len(rt._deferred) == 1, f"{used} {said}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
