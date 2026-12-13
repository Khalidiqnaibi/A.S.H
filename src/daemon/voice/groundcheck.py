"""
src/daemon/voice/groundcheck.py

Every claim a reply makes is traced to what ASH actually holds before it is spoken. `honest.py` already stops ASH claiming actions it did not do; this checks the CONTENT of what it says, sentence by sentence:

  about the person   "you told me you work nights", "your brother's dog" -- must trace to something said (a recent line, a claim, a note, the record); else the sentence is dropped. 3 Dec: "If you called me that back in
                     December" was said to a person who had said no such thing.
  about the machine  a number with a unit next to a machine word ("memory is at 62%", "battery 40%") must be a number ASH was actually given; else dropped (a wrong figure said with confidence is worse than none)
  against what it    a sentence that goes against something ASH holds (a claim the person made, a lesson) keeps the sentence and adds one short line naming what it holds, so the disagreement is in the open
  holds
  everything else    general knowledge: kept, labelled 'general' in the trace (it comes from the model, not from anything ASH holds) -- never invented support

The result keeps a trace (kept with its label, dropped with its reason, flagged with what it went against), which is what "why did you say that" can be answered from. No model is used. Nothing is rewritten: a sentence is
kept whole, dropped whole, or followed by one line.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

from ..memory import claims

_STOP = set("this that with have from they them then than there their what when where which would could should about into your yours mine were been being will just also very some more most much many only over under again "
            "because while these those other such like even still ever never always every each both here said says told tell mean means make made know known think thought want wanted going gonna".split())
_PERSON = re.compile(r"\byou(?:'ve|\s+have|\s+had|\s+once|\s+also|\s+just)?\s+(?:told|said|mentioned|asked|were|been|like|love|loved|hate|hated|prefer|work(?:ed)?|live[ds]?|study|studied|own|owned|called|wanted|used\s+to|did|made|built|bought|met|saw|visited)\b|"
                     r"\byour\s+(?:\w+\s+){0,2}(?:project|job|wife|husband|partner|brother|sister|mother|mom|father|dad|friend|dog|cat|boss|company|school|university|favou?rite|birthday|girlfriend|boyfriend|team|manager|teacher)\b|"
                     r"\b(?:back\s+in|last)\s+(?:january|february|march|april|may|june|july|august|september|october|november|december|week|month|year|summer|winter)\b[^.?!]{0,40}\byou\b|"
                     r"\bas\s+you\s+(?:said|told\s+me|mentioned)\b", re.I)
_MACHINE_WORD = re.compile(r"\b(?:memory|ram|cpu|battery|disk|storage|temperature|uptime|processor|gpu|charge|usage|running\s+at|using)\b", re.I)
_NUMBER = re.compile(r"\b(\d[\d,.]*)\s*(?:%|°c|(?:percent|gb|mb|kb|tb|ghz|mhz|degrees|minutes?|hours?|seconds?|days?)\b)", re.I)
_QUESTIONY = re.compile(r"^\W*(?:what|who|why|how|when|where|which|do|does|did|can|could|would|should|is|are|will|shall)\b", re.I)


@dataclass
class Evidence:
    said: Sequence[str] = ()                  # what the person said recently (lines), plus their claims and notes: support for statements about them
    given: str = ""                           # text ASH was given for this turn (the briefing, tool output, sensor readings): where a number may come from
    holds: Sequence[str] = ()                 # claims and lessons ASH holds, to be checked against for a disagreement
    memory_has: Optional[Callable[[Sequence[str]], bool]] = None     # does anything kept mention these words (the record)


@dataclass
class Result:
    text: str
    kept: List[Tuple[str, str]] = field(default_factory=list)       # (sentence, "general" | "yours" | "given")
    dropped: List[Tuple[str, str]] = field(default_factory=list)    # (sentence, why)
    flagged: List[Tuple[str, str]] = field(default_factory=list)    # (sentence, what it went against)

    @property
    def changed(self) -> bool:
        return bool(self.dropped or self.flagged)

    def trace(self) -> str:
        parts = [f"said from {lab}: {s[:60]}" for s, lab in self.kept[:4]]
        parts += [f"left out ({why}): {s[:60]}" for s, why in self.dropped[:3]]
        parts += [f"went against what I hold ({held[:50]}): {s[:50]}" for s, held in self.flagged[:2]]
        return "; ".join(parts)


def _words(s: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9']{4,}", (s or "").lower()) if w not in _STOP]


def _split(text: str) -> List[str]:
    return [p for p in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if p.strip()]


def _person_clause(sentence: str) -> str:
    """Only the part of the sentence that says something about the person: from the 'you ...' to the first clause break. 4 Dec 20:13: "You mentioned earlier you're
    working on a relational database diagram in Drawio, but without seeing the actual connections ... I can't really tell" was dropped although they had said exactly
    that -- the words of ASH's own half ("seeing", "connections", "structure") were counted against it."""
    m = _PERSON.search(sentence)
    start = m.start() if m else 0
    rest = sentence[start:]
    cut = re.search(r",\s*(?:but|and\s+(?:i|it)|so|though|although|which|because)\b|;|\s+but\s+|\s+-{1,2}\s+", rest, re.I)
    return rest[:cut.start()] if cut else rest


def _supported_about_person(sentence: str, ev: Evidence) -> bool:
    sentence = _person_clause(sentence)
    ws = [w.strip("'") for w in _words(re.sub(r"\byou(?:'ve|'re|'d)?\b|\byour\b", " ", sentence, flags=re.I))]
    ws = [w for w in ws if w not in ("told", "said", "mentioned", "back", "last", "asked", "earlier", "before")]
    if not ws:
        return True
    pool = set()
    for t in ev.said:
        pool.update(_words(t))
    hit = sum(1 for w in ws if w in pool or any(w[:5] == p[:5] for p in pool if len(p) >= 5 and len(w) >= 5))
    if hit >= max(1, (len(ws) + 1) // 2):
        return True
    return bool(ev.memory_has and ev.memory_has(ws))


def _numbers(s: str) -> set:
    return {n.replace(",", "").rstrip(".") for n in re.findall(r"\d[\d,.]*", s or "")}


def is_echo(reply: str, given: str, said: str) -> bool:
    """True when a model reply is mostly a copy of what it was handed (the briefing, a capability list, a sensor line) and says nothing of what was asked: 4 Dec, 'what year is it' and 'hello' were answered with
    the reminders examples, 'how is my battery' with the CPU line. A reply that shares a content word with the line is an answer, not an echo."""
    toks = re.findall(r"[a-z0-9']+", (reply or "").lower())
    gtoks = re.findall(r"[a-z0-9']+", (given or "").lower())
    if len(toks) < 6 or len(gtoks) < 6:
        return False
    grams = {tuple(gtoks[k:k + 6]) for k in range(len(gtoks) - 5)}
    copied = sum(1 for k in range(len(toks) - 5) if tuple(toks[k:k + 6]) in grams)      # runs of six words lifted whole from what it was handed
    if copied < max(2, int((len(toks) - 5) * 0.7)):      # nearly the whole reply lifted, not a paraphrase of a true state (4 Dec 19:06: "screen capture is on and I see a person" was a right answer built from the sensor line)
        return False
    return not (set(_words(reply)) & set(_words(said)))


def check(text: str, ev: Evidence) -> Result:
    """The sentences of `text` that are kept, left out or flagged against what ASH holds, and the text rebuilt from them."""
    res = Result(text=text or "")
    out: List[str] = []
    given_nums = _numbers(ev.given)
    flagged_line = ""
    for sent in _split(text):
        s = sent.strip()
        if _QUESTIONY.match(s) or s.endswith("?") or len(s.split()) < 4:
            out.append(sent)
            continue
        if _PERSON.search(s) and not _supported_about_person(s, ev):
            res.dropped.append((s, "nothing you said backs it"))
            continue
        m = _NUMBER.search(s)
        if m and _MACHINE_WORD.search(s):
            if m.group(1).replace(",", "").rstrip(".") not in given_nums:
                res.dropped.append((s, "a figure I was not given"))
                continue
            res.kept.append((s, "given"))
            out.append(sent)
            continue
        against = next((h for h in ev.holds if h and claims.contradicts(h, s)), "")
        if against and not flagged_line:
            res.flagged.append((s, against))
            flagged_line = f"(That goes against something I hold: “{against[:90].rstrip('. ')}”.)"
        res.kept.append((s, "yours" if _PERSON.search(s) else "general"))
        out.append(sent)
    body = " ".join(out).strip()
    if flagged_line:
        body = (body + " " + flagged_line).strip()
    if not body and res.dropped:
        body = "I don't have anything on record about that."
    res.text = body
    return res
