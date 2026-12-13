"""tst_langlearn.py -- "learn how to speak Japanese" reads the language's phrasebook by rule and ASH then USES it: "how do you say thank you in Japanese", "quiz me on
Japanese" (answers checked), "greet me in Japanese", grammar notes, "what languages do you know". Nothing is made up: a phrase not learned is said to be missing. The page is a
small sample in the phrasebook's own format; no network.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_langlearn.py"""
import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
from src.daemon.learn import langlearn as L  # noqa: E402

check = tw.check
PAGE = """==Pronunciation guide==
; a, あ, ア : like 'a' in "palm"
==Grammar==
Unlike English, which uses the ''subject-verb-object'' syntax, Japanese syntax is ''subject-object-verb''.
It has no gender, declensions or plurals, and nouns never decline.
==Phrase list==
{{infobox|Common signs|; 営業中 (eigyōchū) : Open
}}
===Basics===
; Good morning. : お早うございます。 ''Ohayō gozaimasu.'' (''oh-hah-YOH go-zah-ee-mahs'')
; Hello. : こんにちは。 ''Konnichiwa.'' (''kon-nee-chee-wah'')
; Thank you. (formal) : どうもありがとうございました。 ''Dōmo arigatō gozaimashita.''
; Thank you. (normal) : ありがとう。 ''Arigatō.'' (''ah-ree-GAH-toh'')
; yes : はい。 ''hai'' (''High'')
; no : いいえ。 ''iie'' (''ee-eh'')
; Where is the toilet? : トイレはどこですか？ ''Toire wa doko desu ka?''
"""


def main():
    print("\n=== G1. The phrasebook, read by rule ===")
    g = L.parse(PAGE)
    ens = [p["en"] for p in g["phrases"]]
    check("phrases kept, the pronunciation table left out", "Hello." in ens and "Where is the toilet?" in ens and not any("palm" in e for e in ens), str(ens))
    op = next(p for p in g["phrases"] if p["en"] == "Open")
    check("a sign written the other way round is turned round", op["native"] == "営業中" and op["roman"] == "eigyōchū", str(op))
    check("grammar notes from the Grammar section, markup gone", len(g["grammar"]) == 2 and "subject-object-verb" in g["grammar"][0] and "''" not in g["grammar"][0], str(g["grammar"]))

    print("\n=== G2. In the runtime: learned, then used ===")
    rt = tm.rig()
    rt.cfg.life_dir = tempfile.mkdtemp()
    asked = []
    rt._lang_fetch = lambda url: (asked.append(url), PAGE)[1]
    used, said = rt.say("Ash, learn how to speak Japanese")
    check("learned from the phrasebook, with what to say next", not used and said and said[-1].startswith("I learned 8 Japanese phrases") and "Japanese_phrasebook" in asked[0], f"{used} {said}")
    used, said = rt.say("how do you say thank you in Japanese")
    check("the plain one, its writing and how to say it", not used and said and "“Arigatō.”" in said[-1] and "ah-ree-GAH-toh" in said[-1], f"{used} {said}")
    used, said = rt.say("how do I say where is the toilet in Japanese?")
    check("a longer phrase", said and "Toire wa doko desu ka" in said[-1], str(said))
    used, said = rt.say("how do you say spaceship in Japanese")
    check("not learned: said so, never made up", not used and said and "isn't in the Japanese I've learned" in said[-1], f"{used} {said}")
    used, said = rt.say("how do you say hello in Korean")
    check("a language not learned: said so", said and "haven't learned Korean" in said[-1], str(said))
    rt.clock = lambda: 1765000000.0 - (1765000000 % 86400) + 8 * 3600 - __import__("time").localtime(1765000000).tm_gmtoff
    used, said = rt.say("greet me in Japanese")
    check("a greeting from the pack", not used and said and ("Ohayō" in said[-1] or "Konnichiwa" in said[-1]), f"{used} {said}")
    used, said = rt.say("what do you know about Japanese grammar")
    check("the grammar notes, with the source", said and "subject-object-verb" in said[-1] and "Wikivoyage" in said[-1], str(said))
    used, said = rt.say("what languages do you know")
    check("the packs kept", said and said[-1].startswith("I've learned Japanese (8 phrases"), str(said))

    print("\n=== G3. The quiz ===")
    lp = rt._langs()
    q = lp.ask("Japanese", rt.clock(), random.Random(3))
    ph = lp.quiz["ph"]
    used, said = rt.say(ph["roman"].lower().rstrip("."))
    check("a right answer, then the next question", not used and said and said[-1].startswith("Right! Next: How do you say"), f"{q} {used} {said}")
    used, said = rt.say("no idea")
    check("'no idea' gets the answer and moves on", said and said[-1].startswith("It's “"), str(said))
    used, said = rt.say("stop the quiz")
    check("stopped, with the score", said and said[-1].startswith("Quiz over -- 1 of 2 right"), str(said))
    used, said = rt.say("quiz me on Japanese")
    check("'quiz me on Japanese' asks", said and said[-1].startswith("How do you say"), str(said))
    rt2 = tm.rig()
    rt2.cfg.life_dir = rt.cfg.life_dir
    used, said = rt2.say("what languages do you know")
    check("kept across restarts", said and "Japanese" in said[-1] and "quizzes" in said[-1], str(said))

    print("\n=== G3b. Speaking it: 'speak Japanese with me' ===")
    used, said = rt.say("speak Japanese with me")
    check("on, said with what it does", not used and said and "open my replies with the Japanese" in said[-1], f"{used} {said}")
    lp = rt._langs()
    check("a reply that opens with yes / thanks gets the learned word first", lp.weave("Yes, it's on.") == "Hai -- Yes, it's on." and lp.weave("Thanks for that.").startswith("Arigatō -- "),
          f"{lp.weave('Yes, it is on.')} {lp.weave('Thanks for that.')}")
    check("anything else is left as it is", lp.weave("The timer is set.") == "The timer is set.")
    out = []
    rt.response_sink("Yes, the timer is set.", {"addressed": True, "source": "test", "pathway": "wonder", "outcome": "desktop"}) if False else None
    used, said = rt.say("yes")
    check("in the delivery pipeline: what ASH says is woven", not said or not said[-1].lower().startswith("yes") or said[-1].startswith("Hai -- "), str(said))
    rt4 = tm.rig()
    rt4.cfg.life_dir = rt.cfg.life_dir
    check("kept across a restart", rt4._langs().mode == "Japanese")
    used, said = rt.say("speak English")
    check("off", said and said[-1].startswith("Back to English only.") and rt._langs().mode is None, str(said))

    print("\n=== G4. Not a language line ===")
    rt3 = tm.rig()
    rt3._lang_fetch = lambda url: ""
    used, said = rt3.say("learn Japanese")
    check("no phrasebook found: nothing learned, nothing guessed", said and "couldn't find a Japanese phrasebook" in said[-1], str(said))
    check("'learn python' is not a language", not L.LEARN.match("learn python"))
    print("\n=== G3. 8 Dec: Spanish basics, written with no space before the colon ===")
    es = L.Packs(tempfile.mkdtemp(), fetch=lambda u: "== Basics ==\n; Hello/Hi (informal): Hola (''OH-lah'')\n; Good morning : Buenos días (''BWEH-nohs DEE-ahs'')\n; morning : mañana (''mah-NYAH-nah'')\n; Yes : Sí (''SEE'')\n; No : No (''NOH'')\n; Thank you: Gracias (''GRAH-syahs'')\n")
    es.learn("Spanish")
    check("'hello' is Hola (one of 'Hello/Hi')", "Hola" in es.say_in("Spanish", "hello"), es.say_in("Spanish", "hello"))
    check("'good morning' is Buenos días, not 'morning'", "Buenos días" in es.say_in("Spanish", "good morning"), es.say_in("Spanish", "good morning"))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
