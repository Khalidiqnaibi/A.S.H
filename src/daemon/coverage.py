"""coverage.py -- which way each rule-handled request is reached, so a feature cannot be added by wording alone.

Every `_xxx_request` / step handler in ambient._rules is listed here as one of:
  meaning:<label>   -- the sentence encoder reaches it (meaning.py seeds) or intents.<label> (intents.py): a new wording lands without a new regex
  conversational    -- it answers what ASH just said or asked, or is about the line's tone/state (no wording to learn)
  regex             -- reached by wording rules only: the work queue. tests/tst_coverage.py fails when this list GROWS or a handler is missing, so converting one shrinks the number and adding one by regex alone is caught.
"""
COVERAGE = {
    # reached by meaning (encoder + example sentences)
    "_kept_request": "meaning:intents", "_doctor_request": "meaning:doctor", "_selftest_request": "meaning:selftest", "_hygiene_request": "meaning:hygiene_check",
    "_listfolder_request": "meaning:listfolder", "_selfknow_request": "meaning:model", "_capability_request": "meaning:teach_how", "_selfmodel_request": "meaning:know_all",
    "_voice_command": "meaning:mic_off", "_away_request": "meaning:away", "_calendar_request": "meaning:calendar", "_notes_request": "meaning:note",
    "_search_request": "meaning:search", "_speed_request": "meaning:slow", "_digest_request": "meaning:yesterday", "_briefing_request": "meaning:plan",
    "_fun_request": "meaning:joke", "_storage_request": "meaning:downloads",
    "_reminder_request": "meaning:reminder", "_weather_request": "meaning:weather", "_clipboard_request": "meaning:clipboard", "_email_request": "meaning:email",
    "_filesearch_request": "meaning:filesearch", "_media_request": "meaning:music_pause",
    # answers to what ASH said or asked, or the tone of the line
    "_backchannel_request": "conversational", "_ask_followthrough": "conversational", "_correction_step": "conversational", "_dangling_request": "conversational",
    "_redo_request": "conversational", "_followup_request": "conversational", "_dryrun_request": "conversational", "_misheard_request": "conversational",
    "_correct_request": "conversational", "_context_step": "conversational", "_play_step": "conversational", "_wonder_hear": "conversational", "_wonder_say": "conversational",
    "_guest_action": "conversational", "_control_request": "conversational", "_user_source": "conversational", "_statement_request": "conversational",
    "_courtesy_request": "conversational", "_cheer_request": "conversational", "_honest_request": "conversational", "_dispute_request": "conversational",
    "_provenance_request": "conversational", "_user_mood_request": "conversational", "_feelings_request": "conversational", "_asks_request": "conversational",
    "_free_moment_request": "conversational", "_kids_request": "conversational", "_learn_alias": "conversational",
}
# Everything else in _rules is "regex" until it is moved above; filled in by handlers() at test time.
