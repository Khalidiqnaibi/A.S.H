"""tst_coverage.py -- a feature cannot be added by wording alone. Every handler in ambient._rules is in coverage.COVERAGE (reached by meaning, or conversational) or in BASELINE below (regex only, the work
queue). A handler that is in neither fails; BASELINE may only shrink (move a handler into COVERAGE once the encoder reaches it, then delete it here). Also: every meaning label COVERAGE names has
example sentences and a builder, and the intent classes have enough seeds. Run:  python tests/tst_coverage.py"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from daemon import intents, meaning  # noqa: E402
from daemon.coverage import COVERAGE  # noqa: E402

failures = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f"  {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


BASELINE = {
    "_summons_request",
    "_devicehelp_request",
    "_skill_request",
    "_life_request",
    "_selfcare_request",
    "_doing_request",
    "_presence_request",
    "_recall_request",
    "_pocket_request",
    "_dial_request",
    "_pipeline_request",
    "_teach_request",
    "_samsung_request",
    "_look_request",
    "_screen_question",
    "_told_you_request",
    "_ideas_request",
    "_compound_request",
    "_bare_stop_request",
    "_clock_request",
    "_go_ahead_request",
    "_say_again_request",
    "_show_self_request",
    "_corrections_request",
    "_im_back_request",
    "_unsure_request",
    "_latency_request",
    "_ledger_request",
    "_known_issues_request",
    "_world_time_request",
    "_language_request",
    "_method_request",
    "_shortcut_request",
    "_calibration_request",
    "_decisions_request",
    "_how_good_request",
    "_selfreport_request",
    "_trigger_request",
    "_forget_span_request",
    "_humor_request",
    "_should_have_been_request",
    "_know_about_request",
    "_about_my_code_request",
    "_word_request",
    "_usage_request",
    "_read_aloud_request",
    "_working_request",
    "_dwell_request",
    "_focus_request",
    "_browsing_request",
    "_ux_request",
    "_forget_request",
    "_remember_request",
    "_role_statement",
    "_which_part_request",
    "_old_name_request",
    "_about_me_request",
    "_who_request",
    "_identity_request",
    "_tem_request",
    "_relations_request",
    "_who_is_request",
    "_skill_analogy_request",
    "_playing_request",
    "_taste_request",
    "_explain_request",
    "_task_request",
    "_watch_request",
    "_arrival_request",
    "_booth_request",
    "_pcdoctor_request",
    "_hud_request",
    "_phone_request",
    "_guard_request",
    "_tab_request",
    "_ask_gemini_request",
    "_scene_request",
    "_persona_request",
    "_ritual_request",
    "_smarthome_request",
    "_timetable_request",
    "_research_request",
    "_drafts_request",
    "_weekly_request",
    "_crash_request",
    "_define_request",
    "_facts_request",
    "_saved_request",
    "_filemake_request",
    "_builder_request",
}


def handlers():
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "daemon", "ambient.py"), encoding="utf8").read()
    i = src.index("def _rules(self, ev, now")
    j = src.index("\n    def ", i + 10)
    return list(dict.fromkeys(re.findall(r"self\.(_\w+)\(", src[i:j])))


def main():
    names = handlers()
    new = [n for n in names if n not in COVERAGE and n not in BASELINE]
    check("every handler in _rules is classified (new ones: " + ", ".join(new) + ")", not new, "add it to coverage.COVERAGE, reached by meaning, or justify it")
    stale = [n for n in BASELINE if n not in names or n in COVERAGE]
    from daemon.coverage import JUSTIFY
    conv = [n for n, how in COVERAGE.items() if how == "conversational"]
    bare = [n for n in conv if len((JUSTIFY.get(n) or "").strip()) < 20]
    check("every 'conversational' handler says why it is not reached by meaning (a hiding place otherwise)", not bare, ", ".join(bare))
    check("JUSTIFY names only conversational handlers", all(n in conv for n in JUSTIFY), ", ".join(n for n in JUSTIFY if n not in conv))
    check("BASELINE holds only handlers that are still regex-only", not stale, ", ".join(stale))
    check("COVERAGE names only handlers that exist", all(n in names for n in COVERAGE), ", ".join(n for n in COVERAGE if n not in names))
    seeds = meaning.make_seeds()
    for n, how in COVERAGE.items():
        if how.startswith("meaning:") and how != "meaning:intents":
            label = how.split(":", 1)[1]
            check(f"{n}: label {label} has seeds and a builder", len(seeds.get(label, [])) >= 4 and label in meaning.BUILD, f"{len(seeds.get(label, []))} seeds")
    for cls, ex in intents.seeds().items():
        check(f"intents class {cls} has enough seeds", len(ex) >= 8, str(len(ex)))
    print(f"regex-only handlers left: {len(BASELINE)} of {len(names)}")
    print("FAILED: " + ", ".join(failures) if failures else "all passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
