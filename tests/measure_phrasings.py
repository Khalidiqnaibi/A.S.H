"""
measure_phrasings.py -- how many natural wordings (tests/phrasings.json) reach their feature, or get asked for a missing detail.
Needs the sentence encoder. Add your own lines before changing anything, so the numbers can be compared.

Run:  PYTHONIOENCODING=utf-8 python tests/measure_phrasings.py
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from src.daemon.nlu import chooser, meaning  # noqa: E402
from tools.classification import EMBEDDING_MODEL_NAME  # noqa: E402
from tools.shared_model import load  # noqa: E402

model = load(EMBEDDING_MODEL_NAME)
if model is None:
    sys.exit("the sentence encoder could not be loaded")
ch = chooser.Chooser("meaning", lambda t: model.encode(list(t), show_progress_bar=False), meaning.make_seeds(), accept=0.5, margin=0.04)
for label, lines in json.load(open(os.path.join(HERE, "phrasings.json"), encoding="utf-8")).items():
    missed = []
    for line in lines:
        r = meaning.classify(ch, line)
        if not (r and r.label == label) and meaning.missing_detail(ch, line) != label:
            missed.append(line)
    print(f"{label}: {len(lines) - len(missed)}/{len(lines)}" + (f"  missed: {missed}" if missed else ""))
