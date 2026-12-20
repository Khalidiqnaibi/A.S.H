"""Building a task out of what ASH already does, instead of handing it to the language model -- for any request, not for a list of phrases.

    blocks.py     one interface for everything ASH can do: sources (things that can be watched) and steps (things that can be done or said), each described in words, with typed parameters
    builtin.py    the blocks that exist today: camera, microphone, battery, CPU, processes, folders, idle time; say, phone, the read-only routes, commands, the report
    plan.py       the plan language (when / do / finally, with a time window), the validator that decides whether a plan may run at all, and the read-back text
    planner.py    request -> plan: the model is shown only the blocks that fit the request and answers in the plan language; what it returns is checked, and repaired once if it fails
    runner.py     one interpreter that runs ANY valid plan over hours, persisted, resumable, with every observation and action written to the ledger
    ledger.py     what was observed, when, and how much of the time anything was watching -- the only thing a report or an answer about the past may rest on
    store.py      every request with its plan and what became of it (accepted, declined, stopped early) -- shown to the planner next time -- and the capabilities requests needed that do not exist
    gate.py       a cheap look at whether a line could be a task at all, before the model is asked
    times.py      the few time formats the plan language uses
"""
