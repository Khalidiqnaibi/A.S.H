"""
tst_fastpath.py -- why every request went to the language model, and the fix.

On 2026-11-06 all 31 replies took the slow path -- even "what's 15 times 23"
(calculate at 0.85) -- because of three feedback loops:

  F1  The critic was trained with -0.4 on every turn that went slow, tool or
      not. Talk is most turns, so it learned "everything is worth -0.4", its
      values sank, more turns went slow... Now a turn that ran no tool does
      not train it; a tool that worked (fast or slow) is rewarded, one that
      failed is not.
  F2  A critic saved under that reward starts again from the warm-start
      priors; one saved under the new reward is kept.
  F3  "Outcome surprise" rose with every first successful use of a tool,
      because the untried 0.5 counted as a prediction. Now surprise is
      weighted by the evidence behind the prediction.
  F4  The novelty ceiling no longer sends a confident match on a harmless,
      reversible tool to the model; consequential or weak matches still go.
  F5  End to end, with the warm-start critic: confident tool requests take
      the fast path, weak ones and talk still deliberate.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_fastpath.py
"""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import numpy as np  # noqa: E402

import tst_wondering as tw  # noqa: E402
from src.brain import system1 as S1  # noqa: E402
from src.brain.signals import ActionClass, ActionProposal, Drives, PerceptBundle, Prediction  # noqa: E402

check = tw.check


def policy():
    return S1.System1Policy(classifier=lambda q: {}, registry=type("R", (), {"match": lambda self, i: None})(),
                            persist=False)


def staged(p, tool_success, escalated, query="what's 15 times 23"):
    prop = ActionProposal(intent="calculate", tool_name="calculate", args=query, confidence=0.85)
    prop.__dict__["_features"] = np.ones(len(S1.FEATURE_NAMES), dtype=np.float32) * 0.5
    p.stage_reward(prop, tool_success=tool_success, escalated=escalated)


def f1_reward():
    print("\n=== F1. The critic's reward ===")
    p = policy()
    w0 = p.critic.w.copy()
    staged(p, tool_success=None, escalated=True, query="tell me about yourself")
    r = p.settle_reward("thanks", None)
    check("a conversation turn (slow, no tool) does not train it", r is None and p.critic.updates == 0
          and np.allclose(p.critic.w, w0))
    staged(p, tool_success=True, escalated=False)
    r = p.settle_reward("great, thanks", None)
    check("a tool that worked on the fast path: rewarded", r == 1.0 and p.critic.updates == 1)
    staged(p, tool_success=True, escalated=True)
    r = p.settle_reward("ok", None)
    check("a tool that worked after deliberating: still rewarded", r is not None and r > 0, str(r))
    staged(p, tool_success=False, escalated=False)
    r = p.settle_reward("ok", None)
    check("a tool that failed: punished", r is not None and r < 0, str(r))
    staged(p, tool_success=None, escalated=False, query="hello")
    r = p.settle_reward("hi", "POSITIVE")
    check("a fast, toolless turn still counts the user's reaction", r == 0.3, str(r))


def f2_reset():
    print("\n=== F2. A critic trained on the old reward ===")
    d = tempfile.mkdtemp()
    old = S1.STATE_DIR
    try:
        p = policy()
        p.path = os.path.join(d, "critic.json")
        bad = [1.123, -0.687, -0.038, -1.009, 0.823, 0.189, -0.547, -0.057, -0.263, 0.234, -0.266]
        json.dump({"w": bad, "updates": 41}, open(p.path, "w"))
        warm = S1.Critic().w.copy()
        p.critic = S1.Critic()
        p._load()
        check("old reward: back to the warm-start priors", np.allclose(p.critic.w, warm) and p.critic.updates == 0)
        json.dump({"w": bad, "updates": 41, "reward_version": S1.REWARD_VERSION}, open(p.path, "w"))
        p.critic = S1.Critic()
        p._load()
        check("new reward: kept", np.allclose(p.critic.w, np.array(bad, dtype=np.float32)) and p.critic.updates == 41)
        p.persist = True
        S1.STATE_DIR = d
        p.save()
        check("saved with the reward version", json.load(open(p.path))["reward_version"] == S1.REWARD_VERSION)
    finally:
        S1.STATE_DIR = old


def f3_surprise():
    print("\n=== F3. Outcome surprise needs a prediction ===")
    from src.brain.predictive import PredictiveModel
    pm = PredictiveModel(dim=16, persist=False)
    for intent in ("calculate", "get_time", "unit_convert", "list_directory", "read_file"):
        pm.record_outcome(intent, True)
    check("first successful uses of tools: no surprise", pm._outcome_err < 0.01, f"{pm._outcome_err:.3f}")
    for _ in range(30):
        pm.record_outcome("get_time", True)
    before = pm._outcome_err
    pm.record_outcome("get_time", False)
    check("a reliable tool failing: surprise", pm._outcome_err > before + 0.1, f"{before:.3f} -> {pm._outcome_err:.3f}")
    pm2 = PredictiveModel(dim=16, persist=False)
    pm2.record_outcome("new_tool", False)
    check("a never-tried tool failing once: hardly any", pm2._outcome_err < 0.05, f"{pm2._outcome_err:.3f}")


def f4_novelty():
    print("\n=== F4. Novelty and a confident, harmless tool ===")
    from src.brain.executive import ExecutiveCore
    ex = ExecutiveCore()
    d = Drives()
    d.effort_budget = 0.5
    pred = Prediction()
    novel = PerceptBundle()
    novel.novelty = 0.85

    def gate(conf, reversible=True, cls=ActionClass.COMPUTE, value=1.0):
        p = ActionProposal(intent="x", tool_name="x", confidence=conf, value=value, reversible=reversible,
                           action_class=cls)
        return ex.gate(p, d, pred, novel, margin=1.0, deadlocked=False)

    path, why = gate(0.85)
    check("confident and harmless: novelty does not send it to the model", path.value == "fast", str(why))
    path, why = gate(0.45)
    check("a weak match on a new topic: deliberates", any("novelty" in r for r in why), str(why))
    path, why = gate(0.85, reversible=False, cls=ActionClass.IRREVERSIBLE)
    check("something that can't be undone: deliberates", path.value == "slow" and any("novelty" in r for r in why),
          str(why))
    calm = PerceptBundle()
    calm.novelty = 0.1
    p = ActionProposal(intent="x", tool_name="x", confidence=0.45, value=1.0, action_class=ActionClass.COMPUTE)
    path, why = ex.gate(p, d, pred, calm, margin=1.0, deadlocked=False)
    check("(no novelty, no novelty reason)", not any("novelty" in r for r in why))


def f5_end_to_end():
    print("\n=== F5. End to end ===")
    from src.brain.executive import ExecutiveCore
    ex = ExecutiveCore()
    p = policy()

    def decide(intent, match, novelty, surprise, p_success=0.5):
        d = Drives()
        pred = Prediction()
        pred.surprise = surprise
        b = PerceptBundle()
        b.novelty = novelty
        x = p.features(match, b, d, pred, p_success, True)
        prop = ActionProposal(intent=intent, tool_name=intent, args="", origin="system1",
                              action_class=ActionClass.COMPUTE, confidence=match, value=p.critic.value(x),
                              expected_success=p_success, reversible=True)
        return ex.arbitrate([prop], b, d, pred)

    # (the numbers from the session: match, novelty, surprise, and the tool's
    # track record -- get_time had worked 78% of the time)
    for intent, match, nov, sur, ps in (("calculate", 0.85, 0.74, 0.25, 0.5), ("get_time", 0.60, 0.77, 0.27, 0.78),
                                        ("system_stats", 0.74, 0.30, 0.27, 0.5),
                                        ("list_directory", 0.65, 0.55, 0.30, 0.5)):
        v = decide(intent, match, nov, sur, ps)
        check(f"{intent} @ {match}: fast", v.pathway.value == "fast", f"{v.score:.3f} {v.escalation_reasons}")
    v = decide("system_stats", 0.30, 0.5, 0.3)
    check("a weak match (0.30): deliberates", v.pathway.value == "slow", f"{v.score:.3f} {v.escalation_reasons}")


def f6_clear_reflex():
    print("\n=== F6. A clear reflex needs only a positive score ===")
    from src.brain.executive import ExecutiveCore
    ex = ExecutiveCore()
    p = policy()

    def decide(intent, match, value, cls=ActionClass.RETRIEVAL, reversible=True, origin="system1", tool=True):
        d = Drives()
        pred = Prediction()
        b = PerceptBundle()
        prop = ActionProposal(intent=intent, tool_name=intent if tool else None, args="", origin=origin,
                              action_class=cls, confidence=match, value=value, expected_success=0.5,
                              reversible=reversible)
        return ex.arbitrate([prop], b, d, pred)

    # the numbers from the session: "read the file" scored 0.044-0.090, under the 0.10 bar
    v = decide("read_file", 0.64, 0.56)
    check("read_file @ 0.64, value 0.56: fast", v.pathway.value == "fast", f"{v.score:.3f} {v.escalation_reasons}")
    v = decide("unit_convert", 0.66, 0.46)
    check("unit_convert @ 0.66, value 0.46: fast", v.pathway.value == "fast", f"{v.score:.3f} {v.escalation_reasons}")
    v = decide("read_file", 0.55, 0.56)
    check("a moderate match (0.55) still needs the usual bar", v.pathway.value == "slow", f"{v.score:.3f}")
    v = decide("read_file", 0.64, 0.10)
    check("a low critic value still needs the usual bar", v.pathway.value == "slow", f"{v.score:.3f}")
    v = decide("set_reminder", 0.79, 0.80, cls=ActionClass.MUTATION)
    check("something that changes things deliberates", v.pathway.value == "slow", f"{v.escalation_reasons}")
    # 2026-11-20: "what is 12 times 7" matched calculate at 0.85 and the critic's value for the moment was low, so it went to the model
    v = decide("calculate", 0.85, 0.05)
    check("a strong match (0.85) on a harmless tool goes even when the critic is lukewarm", v.pathway.value == "fast", f"{v.score:.3f} {v.escalation_reasons}")
    v = decide("read_file", 0.80, 0.10)
    check("read_file @ 0.80 (a path in the sentence), critic 0.10: fast", v.pathway.value == "fast", f"{v.score:.3f} {v.escalation_reasons}")
    v = decide("read_file", 0.74, 0.10)
    check("...while 0.74 with that critic still needs the usual bar", v.pathway.value == "slow", f"{v.score:.3f}")
    v = decide("calculate", 0.85, -0.5)
    check("...but not when the critic really objects (-0.5)", v.pathway.value == "slow", f"{v.score:.3f}")
    v = decide("set_reminder", 0.85, 0.05, cls=ActionClass.MUTATION)
    check("...and never for something that changes things", v.pathway.value == "slow")
    v = decide("shell", 0.9, 0.9, cls=ActionClass.IRREVERSIBLE, reversible=False)
    check("something that can't be undone deliberates", v.pathway.value == "slow")
    def cleared(match, value, outcome_surprise=0.0, p_success=0.5):
        """(pathway, whether it was the minimum score that stopped it)."""
        d = Drives()
        d.urgency, d.effort_budget = 0.0, 0.3
        pred = Prediction()
        pred.outcome_surprise = outcome_surprise
        prop = ActionProposal(intent="x", tool_name="x", args="", origin="system1", action_class=ActionClass.RETRIEVAL,
                              confidence=match, value=value, expected_success=p_success, reversible=True)
        v = ex.arbitrate([prop], PerceptBundle(), d, pred)
        return v.pathway.value, any("no proposal cleared" in r for r in v.escalation_reasons), v.score

    path, stopped, sc = cleared(0.55, 0.56)
    check("a 0.55 match: the shortcut is not for it", path == "slow" and stopped, f"{sc:.3f}")
    path, stopped, sc = cleared(0.64, 0.25)
    check("a critic value of 0.25: the shortcut is not for it", path == "slow" and stopped, f"{sc:.3f}")
    path, stopped, sc = cleared(0.64, 0.40, outcome_surprise=0.5, p_success=0.3)
    check("a clear reflex still needs a positive score", path == "slow" and stopped and sc < 0.02, f"{sc:.3f}")
    path, stopped, sc = cleared(0.64, 0.35, outcome_surprise=0.5, p_success=0.5)
    check("...and with one it goes", path == "fast", f"{sc:.3f}")
    v = decide("read_file", 0.64, 0.56, origin="system2")
    check("only a reflex's own proposal gets the shortcut", v.pathway.value == "slow" or v.score >= 0.10,
          f"{v.pathway.value} {v.score:.3f}")


def f7_same_tool_from_deliberator():
    print("\n=== F7. The deliberator proposing the same tool does not undo a clear reflex ===")
    from src.brain.executive import ExecutiveCore
    ex = ExecutiveCore()

    def run(rival_conf=None, s1_conf=0.74, s1_value=0.40, s2_value=0.79, s2_conf=0.74, effort=0.55):
        d = Drives()
        d.effort_budget = effort
        d.urgency = 0.3
        pred = Prediction()
        pred.surprise = 0.0
        props = [ActionProposal(intent="system_stats", tool_name="system_stats", args="", origin="system1",
                                action_class=ActionClass.RETRIEVAL, confidence=s1_conf, value=s1_value,
                                expected_success=0.5, reversible=True),
                 ActionProposal(intent="system_stats", tool_name="system_stats", args="", origin="system2",
                                action_class=ActionClass.RETRIEVAL, confidence=s2_conf, value=s2_value,
                                expected_success=0.5, reversible=True)]
        if rival_conf is not None:
            props.append(ActionProposal(intent="file_info", tool_name="file_info", args="", origin="system2",
                                        action_class=ActionClass.RETRIEVAL, confidence=rival_conf, value=0.58,
                                        expected_success=0.5, reversible=True))
        return ex.arbitrate(props, PerceptBundle(), d, pred)

    v = run()
    check("reflex 0.74/0.40 with the same tool from System 2 on top: fast (the floor 0.45 no longer stops it)",
          v.pathway.value == "fast", str(v.escalation_reasons))
    v = run(rival_conf=0.22)
    check("...and a rival that is a far worse match is not a contest", v.pathway.value == "fast", str(v.escalation_reasons))
    v = run(rival_conf=0.70)
    check("a rival nearly as good a match still contests it", v.pathway.value == "slow", str(v.escalation_reasons))
    v = run(s1_conf=0.55)
    check("a moderate reflex match (0.55) is not 'clear'", v.pathway.value == "slow" or v.score >= 0.10,
          f"{v.pathway.value} {v.score:.3f}")
    v = run(s1_value=0.20, s2_value=0.30)
    check("a low critic value is still not clear", v.pathway.value == "slow", str(v.escalation_reasons))
    prop = ActionProposal(intent="shell", tool_name="shell", args="", origin="system1",
                          action_class=ActionClass.IRREVERSIBLE, confidence=0.9, value=0.9, reversible=False)
    p2 = ActionProposal(intent="shell", tool_name="shell", args="", origin="system2",
                        action_class=ActionClass.IRREVERSIBLE, confidence=0.9, value=0.9, reversible=False)
    v = ex.arbitrate([prop, p2], PerceptBundle(), Drives(), Prediction())
    check("something irreversible still deliberates", v.pathway.value == "slow")

    def make_proposal(origin, conf, val, intent="system_stats"):
        return ActionProposal(intent=intent, tool_name=intent, args="", origin=origin, action_class=ActionClass.RETRIEVAL,
                              confidence=conf, value=val, expected_success=0.5, reversible=True)

    def go(props):
        d = Drives()
        d.effort_budget, d.urgency = 0.55, 0.3
        return ex.arbitrate(props, PerceptBundle(), d, Prediction())

    v = go([make_proposal("system1", 0.74, 0.40)])
    check("a lone reflex at 0.74 / critic 0.40 is not stopped by the effort floor (0.45)", v.pathway.value == "fast",
          str(v.escalation_reasons))
    v = go([make_proposal("system1", 0.74, 0.31), make_proposal("system2", 0.74, 0.36)])
    check("System 2 winning the vote with a low score: the reflex beside it still counts as clear",
          v.pathway.value == "fast" and v.chosen.origin == "system2" and v.score < 0.10, f"{v.pathway.value} {v.score:.3f}")
    v = go([make_proposal("system1", 0.74, 0.40), make_proposal("system2", 0.74, 0.36), make_proposal("system2", 0.35, 0.99, "file_info")])
    check("a rival that scores high but is a far worse match (0.35 vs 0.74) is noise", v.pathway.value == "fast",
          str(v.escalation_reasons))
    v = go([make_proposal("system1", 0.74, 0.40), make_proposal("system2", 0.74, 0.36), make_proposal("system2", 0.55, 0.99, "file_info")])
    check("one that is nearly as good a match (0.55) is a real contest", v.pathway.value == "slow", str(v.escalation_reasons))

    from src.brain import system1 as S1
    entry = type("E", (), {"name": "calculate"})()
    pol = S1.System1Policy(classifier=lambda q: {"intent": "calculate", "score": 0.85},
                           registry=type("R", (), {"match": lambda self, i: entry})(), persist=False)
    prop = pol.propose("Ash, what's 7 times 8 please", PerceptBundle(), Drives(), Prediction())
    check("the tool is handed the request, not the politeness", prop.args == "what's 7 times 8", repr(prop.args))


def f8_politeness():
    print("\n=== F8. Politeness is not part of the request ===")
    from src.brain.phrasing import clean
    cases = {"what's 16 times 23 please": "what's 16 times 23", "Ash, what's 7 times 8 please": "what's 7 times 8",
             "could you please convert 10 km to miles": "convert 10 km to miles",
             "can you tell me the time please?": "tell me the time", "hey ash what time is it, thank you": "what time is it",
             "please read the file notes.txt": "read the file notes.txt", "what time is it": "what time is it",
             "can you hear me": "can you hear me", "would you like some tea": "would you like some tea",
             "thanks": "thanks", "please": "please"}
    for q, want in cases.items():
        check(f"{q!r} -> {want!r}", clean(q) == want, clean(q))
    check("only a name, for the classifier: nothing", clean("hey ash", keep_original=False) == "")
    check("only a name, for a tool: kept", clean("hey ash") == "hey ash")
    check("never raises on odd input", clean(None) == "" and clean("") == "" and clean("   ") == "")


if __name__ == "__main__":
    for fn in (f1_reward, f2_reset, f3_surprise, f4_novelty, f5_end_to_end, f6_clear_reflex,
               f7_same_tool_from_deliberator, f8_politeness):
        fn()
    print("\n" + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
