"""
src/agent/slim.py

The agent uses a few modules from inside src.daemon and src.senses. Their package files import all of ASH (models,
microphones, cameras). In the agent's process only, those two packages are stood in for by empty ones, so single
modules load with the small set in requirements-agent.txt.
"""

import os
import sys
import types


def install() -> None:
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name in ("daemon", "senses"):
        full = f"src.{name}"
        if full not in sys.modules:
            module = types.ModuleType(full)
            module.__path__ = [os.path.join(src, name)]
            sys.modules[full] = module
