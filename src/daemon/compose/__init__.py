"""Building a task out of what ASH already does, instead of handing it to the language model.

    goals.py      a request -> a goal (what to watch, until when), by rule
    registry.py   the blocks a goal is built from (sources of observations), what each needs, and why one is unavailable right now
    composer.py   goal + registry -> a plan that can be read back, with what cannot be done said plainly
    runner.py     the plan running over hours: watching, noting, reporting; kept across restarts
    ledger.py     what was observed, when, and how much of the time anything was watching -- the only thing a report or an answer about the past may rest on
"""
