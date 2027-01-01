"""Starts the ASH agent with no console window (the installer and start-on-login use this)."""
import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
runpy.run_module("src.agent", run_name="__main__")
