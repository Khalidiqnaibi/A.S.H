"""
src/daemon/learn/langlearn.py

"Learn how to speak Japanese": ASH learns a language it can then USE, not a two-line summary of what Japanese is.

    learn     the language's phrasebook (Wikivoyage, "<Language> phrasebook", the raw page) is read by rule:
                ; Thank you. : ありがとう。 ''Arigatō.'' (''ah-ree-GAH-toh'')
              becomes a phrase (English, the language's own writing, its Latin spelling, how to say it, and the section it was in), and the paragraphs
              under "Grammar" become grammar notes. No language model reads or writes any of it.
    use       "how do you say thank you in Japanese"   the phrase, its spelling and how to say it
              "quiz me on Japanese"                    a phrase in English; the answer is checked against the Latin spelling
              "greet me in Japanese"                   a phrase from the pack, said
              "what do you know about Japanese grammar" the grammar notes, in order
              "what languages do you know"             the packs kept, with their sizes

Packs are JSON files, one per language, in <life_dir>/languages. Fetching is injected so the tests never touch the network.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
import unicodedata
from typing import Any, Callable, Dict, List, Optional

LANGUAGES = ("Arabic", "Bengali", "Bulgarian", "Cantonese", "Catalan", "Chinese", "Mandarin", "Croatian", "Czech", "Danish", "Dutch", "Esperanto", "Estonian", "Finnish", "French", "German",
             "Greek", "Hebrew", "Hindi", "Hungarian", "Icelandic", "Indonesian", "Irish", "Italian", "Japanese", "Korean", "Latin", "Latvian", "Lithuanian", "Malay", "Norwegian", "Persian",
             "Farsi", "Polish", "Portuguese", "Romanian", "Russian", "Serbian", "Slovak", "Slovene", "Spanish", "Swahili", "Swedish", "Tagalog", "Thai", "Turkish", "Ukrainian", "Urdu",
             "Vietnamese", "Welsh")
_ALIAS = {"mandarin": "Chinese", "farsi": "Persian", "slovenian": "Slovene"}
_LANG = r"(?P<lang>" + "|".join(LANGUAGES) + r")"
_A = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:please|ok(?:ay)?|so|and)[,\s]+)*(?:(?:can|could|will)\s+you\s+)?(?:please\s+)?"

LEARN = re.compile(_A + r"(?:go\s+)?(?:learn|study|pick\s+up|teach\s+yourself)\s+(?:how\s+to\s+(?:speak|talk|say\s+things\s+in|read|use)\s+|to\s+speak\s+|some\s+|the\s+basics\s+of\s+)?" + _LANG
                   + r"(?:\s+language)?(?:\s+(?:basics|grammar|vocab(?:ulary)?|words|phrases))?(?:\s+from\s+(?:google|the\s+(?:web|internet)|online))?\W*$", re.I)
SAY_IN = re.compile(_A + r"(?:how\s+(?:do|would|can)\s+(?:you|i|we)\s+say|what(?:'s|\s+is)|say|translate)\s+[\"“']?(?P<what>.{1,60}?)[\"”']?\s+(?:in|into)\s+" + _LANG + r"\W*$", re.I)
QUIZ = re.compile(_A + r"(?:quiz|test)\s+me\s+(?:on|in)\s+(?:my\s+|some\s+)?" + _LANG + r"(?:\s+(?:words|phrases|vocab(?:ulary)?))?\W*$", re.I)
GREET = re.compile(_A + r"(?:greet\s+me|say\s+(?:hi|hello|good\s*morning|goodbye|bye|thanks|thank\s+you)(?:\s+to\s+me)?)\s+in\s+" + _LANG + r"\W*$", re.I)
GRAMMAR = re.compile(_A + r"(?:what\s+do\s+you\s+know\s+about|tell\s+me\s+about|explain|teach\s+me)\s+(?:the\s+)?" + _LANG + r"\s+grammar\W*$", re.I)
KNOWN = re.compile(_A + r"(?:what|which)\s+languages?\s+(?:do\s+you\s+(?:know|speak)|have\s+you\s+learn(?:ed|t))\W*$", re.I)
MODE_ON = re.compile(_A + r"(?:(?:speak|use|practi[cs]e|talk)\s+(?:some\s+|a\s+(?:bit|little)\s+of\s+)?" + _LANG + r"\s+(?:with|to)\s+me|(?:speak|talk)\s+(?:to\s+me\s+)?in\s+" + _LANG.replace("lang>", "lang2>")
                     + r"(?:\s+from\s+now\s+on)?)\W*$", re.I)
MODE_OFF = re.compile(_A + r"(?:stop\s+(?:speaking|using|talking)\s+(?:in\s+)?(?:" + "|".join(LANGUAGES) + r")|(?:speak|talk)\s+(?:to\s+me\s+)?(?:in\s+)?english(?:\s+again)?|back\s+to\s+english)\W*$", re.I)
# ASH's own short openers, and the phrase each is in the learned pack (the first one found).
_OPENERS = [(r"yes|yeah|sure", ("yes",)), (r"no|nope", ("no",)), (r"thanks|thank\s+you", ("thank you", "thanks")), (r"sorry", ("sorry", "excuse me")),
            (r"good\s+morning", ("good morning",)), (r"good\s+night", ("good night",)), (r"good\s*bye|bye", ("goodbye",)), (r"hello|hi|hey", ("hello",)),
            (r"welcome\s+back", ("welcome", "hello")), (r"okay|ok|alright|all\s+right|got\s+it|done", ("okay", "ok", "i understand", "yes"))]
STOP_QUIZ = re.compile(r"^\W*(?:stop(?:\s+the)?\s+quiz|enough|i'?m\s+done|that'?s\s+enough|quit(?:\s+the\s+quiz)?)\W*$", re.I)
SKIP = re.compile(r"^\W*(?:i\s+don'?t\s+know|no\s+idea|skip|pass|tell\s+me)\W*$", re.I)


def lang_of(name: str) -> str:
    n = (name or "").strip().lower()
    return _ALIAS.get(n, n.capitalize())


def page_url(lang: str) -> str:
    return f"https://en.wikivoyage.org/w/index.php?title={lang_of(lang)}_phrasebook&action=raw"


def _plain(s: str) -> str:
    s = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", s)
    s = re.sub(r"'{2,}", "", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"\{\{[^{}]*\}\}", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _latin(s: str) -> bool:
    letters = [c for c in s if c.isalpha()]
    return bool(letters) and all("LATIN" in unicodedata.name(c, "") for c in letters)


_PHRASE = re.compile(r"^;\s*(?P<en>[^:]{1,80}?)\s*:\s+(?P<rest>.+)$")      # 8 Dec: "; Hello/Hi (informal): Hola" (no space before the colon) was skipped, so no "hello"


def parse(raw: str) -> Dict[str, Any]:
    """The phrasebook page, read by rule: {"phrases": [{en, native, roman, say, section}], "grammar": [sentences]}."""
    phrases: List[Dict[str, str]] = []
    grammar: List[str] = []
    section, top = "", ""
    for line in (raw or "").splitlines():
        line = line.strip()
        h = re.match(r"^(={2,5})\s*(.+?)\s*\1$", line)
        if h:
            if len(h.group(1)) == 2:
                top = h.group(2).strip().lower()
            section = h.group(2).strip()
            continue
        if top == "grammar" and line and not line.startswith(("{", "|", "!", ";", ":", "*", "#", "[[File", "[[Image")):
            for sent in re.split(r"(?<=[.!?])\s+", _plain(line)):
                if 25 <= len(sent) <= 260 and len(grammar) < 40:
                    grammar.append(sent)
            continue
        m = _PHRASE.match(re.sub(r"^\{\{infobox\|[^|;]*\|\s*", "", line).split("}}")[0])
        if not m or top in ("pronunciation guide", "reading and writing", "pronunciation"):
            continue
        en = _plain(m.group("en")).strip()
        rest = m.group("rest")
        if not _latin(re.sub(r"\([^)]*\)", "", en)) and _latin(_plain(rest)):
            # a sign table, written the other way round: "; 営業中 (eigyōchū) : Open"
            pr = re.search(r"\(([^)]+)\)", m.group("en"))
            rest = re.sub(r"\s*\([^)]*\)", "", m.group("en")).strip() + (f" ''{_plain(pr.group(1))}''" if pr else "")
            en = _plain(m.group("rest")).strip()
        ital = re.findall(r"''([^']+?)''", rest)
        native = _plain(re.split(r"''|\(", rest, maxsplit=1)[0]).strip(" ;,")
        roman, say = "", ""
        if native and _latin(native):
            roman, say = native, (ital[0] if ital else "")
        else:
            roman = ital[0].strip() if ital else ""
            say = ital[1].strip() if len(ital) > 1 else ""
        if not en or not (native or roman) or len(en) > 70 or "..." in en and not roman:
            continue
        phrases.append({"en": en, "native": native, "roman": _plain(roman), "say": _plain(say), "section": section})
    return {"phrases": phrases, "grammar": grammar}


def _key(s: str) -> str:
    s = re.sub(r"\([^)]*\)", "", s or "").lower()
    return re.sub(r"[^a-z0-9 ]+", "", s).strip()


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "", s)


class Packs:
    def __init__(self, folder: Optional[str], fetch: Optional[Callable[[str], str]] = None, clock: Callable[[], float] = time.time):
        self.folder, self.fetch, self.clock = folder, fetch, clock
        self.packs: Dict[str, Dict[str, Any]] = {}
        self.quiz: Optional[Dict[str, Any]] = None
        self.mode: Optional[str] = None
        if folder and os.path.isdir(folder):
            for f in os.listdir(folder):
                if f == "_mode.json":
                    try:
                        with open(os.path.join(folder, f), encoding="utf-8") as fh:
                            self.mode = json.load(fh).get("mode")
                    except Exception:
                        pass
                    continue
                if f.endswith(".json"):
                    try:
                        with open(os.path.join(folder, f), encoding="utf-8") as fh:
                            p = json.load(fh)
                        self.packs[p["lang"]] = p
                    except Exception:
                        pass

    def _save(self, p: Dict[str, Any]) -> None:
        if not self.folder:
            return
        os.makedirs(self.folder, exist_ok=True)
        with open(os.path.join(self.folder, p["lang"].lower() + ".json"), "w", encoding="utf-8") as fh:
            json.dump(p, fh, ensure_ascii=False, indent=1)

    def learn(self, lang: str) -> str:
        lang = lang_of(lang)
        if self.fetch is None:
            return f"I can't reach the web here, so I can't learn {lang} right now."
        try:
            raw = self.fetch(page_url(lang)) or ""
        except Exception:
            raw = ""
        got = parse(raw)
        if len(got["phrases"]) < 5:
            return f"I couldn't find a {lang} phrasebook I can read, so I haven't learned it. I won't guess at {lang}."
        p = {"lang": lang, "phrases": got["phrases"], "grammar": got["grammar"], "source": f"the Wikivoyage {lang} phrasebook", "at": self.clock(), "asked": 0, "right": 0}
        self.packs[lang] = p
        self._save(p)
        secs = []
        for ph in p["phrases"]:
            if ph["section"] and ph["section"] not in secs:
                secs.append(ph["section"])
        return (f"I learned {len(p['phrases'])} {lang} phrases ({', '.join(secs[:4]).lower()}{' and more' if len(secs) > 4 else ''}) and {len(p['grammar'])} grammar notes, "
                f"from {p['source']}. Now try: “how do you say thank you in {lang}”, “quiz me on {lang}” or “greet me in {lang}”.")

    def find(self, lang: str, what: str, exact_only: bool = False) -> Optional[Dict[str, str]]:
        p = self.packs.get(lang_of(lang))
        if not p:
            return None
        w = _key(re.sub(r"^(?:a|an|the)\s+", "", what.strip(), flags=re.I))
        if not w:
            return None
        exact = [ph for ph in p["phrases"] if _key(ph["en"]) == w or w in [_key(x) for x in ph["en"].split("/")]]
        if exact:                                   # several ("Thank you. (formal)", "(normal)"): the plain or normal one first
            return sorted(exact, key=lambda ph: (0 if "(" not in ph["en"] or "(normal)" in ph["en"] else 1, len(ph["roman"] or ph["native"])))[0]
        if exact_only:
            return None                             # speaking mode: the word itself or nothing (8 Dec: "Okay" became "Muy bien, la tomaré", the nearest phrase)
        best, score = None, 0.0
        wset = set(w.split())
        for ph in p["phrases"]:
            k = _key(ph["en"])
            ks = set(k.split())
            if not ks:
                continue
            s = len(wset & ks) / len(wset | ks)
            if k.startswith(w + " ") or (" " + w + " ") in (" " + k + " "):
                s = max(s, 0.6 if len(ks) <= 3 else 0.5)
            if s > score:
                best, score = ph, s
        return best if score >= 0.5 else None

    @staticmethod
    def line(ph: Dict[str, str]) -> str:
        spell = ph["roman"] or ph["native"]
        bits = f"“{spell}”" + (f" ({ph['native']})" if ph["native"] and ph["native"] != spell else "")
        return bits + (f", said {ph['say'].rstrip('.?!')}" if ph["say"] and ph["say"].lower() != spell.lower() else "")

    def say_in(self, lang: str, what: str) -> str:
        lang = lang_of(lang)
        if lang not in self.packs:
            return f"I haven't learned {lang} yet. Say “learn {lang}” and I'll read its phrasebook first."
        ph = self.find(lang, what)
        if not ph:
            return f"“{what}” isn't in the {lang} I've learned, and I won't make it up."
        return f"In {lang}, {ph['en'].rstrip('.')}: {self.line(ph)}."

    def greet(self, lang: str, hour: int) -> str:
        lang = lang_of(lang)
        if lang not in self.packs:
            return f"I haven't learned {lang} yet. Say “learn {lang}” first."
        want = ("good morning" if hour < 12 else "good afternoon" if hour < 18 else "good evening")
        ph = self.find(lang, want) or self.find(lang, "hello") or self.find(lang, "hi")
        return f"{self.line(ph)} -- that's {ph['en'].rstrip('.').lower()} in {lang}." if ph else f"The {lang} I learned has no greeting in it."

    def grammar(self, lang: str, n: int = 4) -> str:
        p = self.packs.get(lang_of(lang))
        if not p:
            return f"I haven't learned {lang_of(lang)} yet."
        g = p.get("grammar") or []
        return (" ".join(g[:n]) + f" (From {p['source']}.)") if g else f"The {p['lang']} phrasebook I read has no grammar notes."

    # ---- speaking it: ASH's own replies open with the learned word ("Hai -- yes, it's on.")
    def set_mode(self, lang: Optional[str]) -> str:
        if lang is None:
            was, self.mode = getattr(self, "mode", None), None
            self._save_mode()
            return "Back to English only." if was else "I'm already speaking English only."
        lang = lang_of(lang)
        if lang not in self.packs:
            return f"I haven't learned {lang} yet. Say \u201clearn {lang}\u201d first, then I can use it with you."
        self.mode = lang
        self._save_mode()
        return (f"{self.weave('Okay') if self.weave('Okay') != 'Okay' else 'Okay'} I'll open my replies with the {lang} I've learned -- yes, no, thanks, sorry, hello -- "
                f"with the English after it. Say \u201cspeak English\u201d to stop.")

    def _save_mode(self) -> None:
        if self.folder:
            os.makedirs(self.folder, exist_ok=True)
            with open(os.path.join(self.folder, "_mode.json"), "w", encoding="utf-8") as fh:
                json.dump({"mode": self.mode}, fh)

    def weave(self, text: str) -> str:
        """In "speak Japanese with me" mode, a reply that opens with yes / no / thanks / sorry / hello / okay opens with the learned word first ("Hai -- Yes, ...").
        Only words in the pack; anything else is left as it is. Never the whole reply: ASH only says what it has learned."""
        lang = getattr(self, "mode", None)
        p = self.packs.get(lang or "")
        if not p or not text:
            return text
        for rx, keys in _OPENERS:
            if re.match(r"^\s*(?:" + rx + r")\b", text, re.I):
                ph = next((self.find(lang, k, exact_only=True) for k in keys if self.find(lang, k, exact_only=True)), None)
                if ph:
                    w = (ph["roman"] or ph["native"]).rstrip(".!? ")
                    if w and not text.lower().startswith(w.lower()):
                        return f"{w[:1].upper() + w[1:]} -- {text}"
                return text
        return text

    def known(self) -> str:
        if not self.packs:
            return "I haven't learned any languages yet. Say “learn Japanese”, for example, and I'll read its phrasebook."
        bits = [f"{p['lang']} ({len(p['phrases'])} phrases" + (f", quizzes {p['right']}/{p['asked']} right" if p.get("asked") else "") + ")" for p in self.packs.values()]
        return "I've learned " + ", ".join(bits) + "."

    # ---- the quiz: one phrase at a time, the answer checked against its Latin spelling
    def ask(self, lang: str, now: float, rng: Optional[random.Random] = None) -> str:
        lang = lang_of(lang)
        p = self.packs.get(lang)
        if not p:
            return f"I haven't learned {lang} yet. Say “learn {lang}” first."
        pool = [ph for ph in p["phrases"] if ph["roman"] and len(ph["roman"]) <= 30 and "..." not in ph["en"]]
        if not pool:
            return f"The {lang} I learned has nothing I can check an answer for."
        ph = (rng or random).choice(pool)
        self.quiz = {"lang": lang, "ph": ph, "at": now}
        return f"How do you say “{ph['en'].rstrip('.')}” in {lang}? (Say “skip” or “stop the quiz” any time.)"

    def answer(self, text: str, now: float, rng: Optional[random.Random] = None) -> Optional[str]:
        q = self.quiz
        if not q or now - q["at"] > 120.0:
            self.quiz = None
            return None
        if STOP_QUIZ.match(text or ""):
            self.quiz = None
            p = self.packs[q["lang"]]
            return f"Quiz over -- {p['right']} of {p['asked']} right so far in {q['lang']}."
        p = self.packs[q["lang"]]
        ph = q["ph"]
        p["asked"] = p.get("asked", 0) + 1
        want = _fold(re.split(r"[/,;]", ph["roman"])[0])
        got = _fold(text)
        ok = bool(want) and not SKIP.match(text or "") and (got == want or (len(want) >= 6 and (want in got or _close(got, want))))
        if ok:
            p["right"] = p.get("right", 0) + 1
        self._save(p)
        head = "Right!" if ok else f"It's {self.line(ph)}."
        return head + " Next: " + self.ask(q["lang"], now, rng)


def _close(a: str, b: str) -> bool:
    """One letter off per six is still right: a spoken answer comes through the recogniser."""
    import difflib
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.83
