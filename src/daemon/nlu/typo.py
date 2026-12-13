"""
src/daemon/nlu/typo.py

A word that is one slip away from an ordinary word ("exaple", "examlple", "untill", "liek") is a typing slip, not a concept ASH has to look up. 3 Dec: "give me an exaple" was sent to the web as an unknown
concept ("I don't know exaple yet -- looking it up first"), and "examlple" opened the quiz. near_word(word, words) is True when one edit (a deleted, inserted, swapped or replaced letter) makes an ordinary word.
Words under five letters are never forgiven (a short unknown word may really be a name or an acronym: iwr, arm, cbu).
"""

from __future__ import annotations

from typing import Container

_ALPHA = "abcdefghijklmnopqrstuvwxyz"


def edits1(w: str):
    splits = [(w[:i], w[i:]) for i in range(len(w) + 1)]
    for a, b in splits:
        if b:
            yield a + b[1:]                                   # a letter dropped
        if len(b) > 1:
            yield a + b[1] + b[0] + b[2:]                     # two swapped
        for c in _ALPHA:
            if b:
                yield a + c + b[1:]                           # one replaced
            yield a + c + b                                   # one inserted


def near_word(word: str, words: Container[str]) -> bool:
    w = (word or "").lower().strip(".,!?;:'\"")
    if len(w) < 5 or not w.isalpha():
        return False
    if w in words:
        return True
    return any(e in words for e in edits1(w))
