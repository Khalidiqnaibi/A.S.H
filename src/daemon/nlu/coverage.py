"""coverage.py -- which way each rule-handled request is reached, so a feature cannot be added by wording alone.

Every `_xxx_request` / step handler in ambient._rules is listed here as one of:
  meaning:<label>   -- the sentence encoder reaches it (meaning.py seeds) or intents.<label> (intents.py): a new wording lands without a new regex
  conversational    -- it answers what ASH just said or asked, or is about the line's tone/state (no wording to learn)
  regex             -- reached by wording rules only: the work queue. tests/tst_coverage.py fails when this list GROWS or a handler is missing, so converting one shrinks the number and adding one by regex alone is caught.
"""
COVERAGE = {
    "_ustate_heard": "conversational", "_which_part_request": "conversational", "_role_statement": "conversational", "_remember_about_request": "conversational", "_wmem": "conversational", "_how_sure_request": "conversational", "_where_was_i_request": "conversational", "_brain_scan_request": "conversational",
    # reached by meaning (encoder + example sentences)
    "_kept_request": "meaning:intents", "_doctor_request": "meaning:doctor", "_selftest_request": "meaning:selftest", "_hygiene_request": "meaning:hygiene_check", "_proposals_request": "meaning:proposals", "_learned_request": "meaning:learned_list", "_logic_request": "meaning:logic_follows", "_study_request": "meaning:quiz", "_wish_request": "meaning:wish", "_constraints_request": "meaning:my_rules", "_lexicon_request": "meaning:lexicon_list", "_thinking_request": "meaning:think_start", "_maker_request": "meaning:maker_builds", "_videonotes_request": "meaning:video_notes", "_recommend_request": "meaning:recommend_video", "_projects_request": "meaning:project_list", "_memdesk_request": "meaning:memory_ask", "_manualdesk_request": "meaning:manual_find", "_planning_request": "meaning:plan_breakdown",
    "_listfolder_request": "meaning:listfolder", "_selfknow_request": "meaning:model", "_capability_request": "meaning:teach_how", "_selfmodel_request": "meaning:know_all",
    "_voice_command": "meaning:mic_off", "_away_request": "meaning:away", "_calendar_request": "meaning:calendar", "_notes_request": "meaning:note",
    "_search_request": "meaning:search", "_speed_request": "meaning:slow", "_digest_request": "meaning:yesterday", "_briefing_request": "meaning:plan",
    "_fun_request": "meaning:joke", "_storage_request": "meaning:downloads",
    "_control_request": "meaning:ctl_fullscreen", "_watching_request": "meaning:watch_what", "_inventory_request": "meaning:apps_list", "_sent_request": "meaning:net_sent",
    "_machine_request": "meaning:canrun", "_graph_request": "meaning:graph_path", "_desktop_request": "meaning:app_switch", "_learn_request": "meaning:learn_web",
    "_reminder_request": "meaning:reminder", "_weather_request": "meaning:weather", "_clipboard_request": "meaning:clipboard", "_email_request": "meaning:email",
    "_filesearch_request": "meaning:filesearch", "_jarvis_request": "meaning:what_did", "_media_request": "meaning:music_pause", "_ctlmore_request": "meaning:ctl_why",
    # answers to what ASH said or asked, or the tone of the line
    "_insult_request": "a bare insult is feedback about the last answer, recognised by the line being nothing but the insult: there is no feature to reach",
    "_backchannel_request": "conversational", "_ask_followthrough": "conversational", "_correction_step": "conversational", "_dangling_request": "conversational",
    "_redo_request": "conversational", "_followup_request": "conversational", "_dryrun_request": "conversational", "_misheard_request": "conversational",
    "_correct_request": "conversational", "_context_step": "conversational", "_play_step": "conversational", "_wonder_hear": "conversational", "_wonder_say": "conversational",
    "_guest_action": "conversational", "_user_source": "conversational", "_statement_request": "conversational",
    "_courtesy_request": "conversational", "_cheer_request": "conversational", "_honest_request": "conversational", "_dispute_request": "conversational",
    "_provenance_request": "conversational", "_user_mood_request": "conversational", "_feelings_request": "conversational", "_asks_request": "conversational",
    "_free_moment_request": "conversational", "_kids_request": "conversational", "_learn_alias": "conversational",
}
# Everything else in _rules is "regex" until it is moved above; filled in by handlers() at test time.

# Why each "conversational" handler is not reached by meaning. One line each; tests/tst_coverage.py fails on a missing or empty reason, so "conversational" cannot be a place to hide a handler
# that is really wording (30 Nov: _control_request was filed here and was the largest regex-only handler there is; it now has meaning labels).
JUSTIFY = {
    "_brain_scan_request": "'brain scan' reads ASH's own state (dial, modulators, working memory, episodes); it is introspection, not a feature",
    "_how_sure_request": "'how sure are you' is about the last answer's route and grounding, not a feature",
    "_where_was_i_request": "'where was I' is about the person's own last episodes before a break, not a feature",
    "_wmem": "working memory is read to resolve 'it' and 'that' in any line; it is the context of a line, not a feature reached by words",
    "_remember_about_request": "'what do you remember about X' asks across every store by the subject named; the subject is open text, not a feature",
    "_ustate_heard": "every line goes into the person's record once; 'talk more' / 'talk less' set the dial by fixed words, like the brevity switch",
    "_which_part_request": "'which part of you answered that?' is about the last turn's route, not a feature",
    "_role_statement": "'X is my <relation>' is a fixed sentence shape with a name, read like remember's; the misheard-role offer needs the exact heard word",
    "_backchannel_request": "a sound ('hmm', 'ugh') answers nothing and asks nothing: there is no feature to reach",
    "_ask_followthrough": "the answer to a question ASH just asked is read against that question, not against a feature",
    "_correction_step": "'no, I meant ...' corrects the last turn: it needs the last turn, not a wording",
    "_dangling_request": "a cut-off line is recognised by how it ends (a trailing preposition, whisper's ellipsis), which is a property of the audio and the grammar, not of a feature",
    "_redo_request": "'again' repeats the last command: it needs the last command",
    "_followup_request": "'what about now' / 'explain that' refer to the last answer",
    "_dryrun_request": "'what would you do if I said X' wraps another line and is answered from that line's own router",
    "_misheard_request": "'I said Opera, not Obra' corrects what was heard: it needs the last transcript",
    "_correct_request": "'my brother is not Omar' corrects a fact just stated: the parse is the sentence's frame (a negated relation), and the fact comes from what ASH last said",
    "_context_step": "'open it' / 'who was that' resolve pronouns against the last app or person",
    "_play_step": "the answer to a game in progress is read against the game",
    "_wonder_hear": "the answer to a question ASH asked from curiosity is read against that question",
    "_wonder_say": "speaking helper for the wondering pass, not a request",
    "_guest_action": "a guest's voice is handled by who is speaking, not by what is said",
    "_user_source": "a source check, not a request",
    "_statement_request": "a plain statement about what the user is doing is acknowledged by its shape (a first-person statement), not a feature",
    "_courtesy_request": "thanks, goodbye and good night are social acts with no feature behind them",
    "_cheer_request": "praise and encouragement are about tone, not a feature",
    "_honest_request": "corrections of a false claim ('I can't browse') are checked against what ASH can do, not worded",
    "_dispute_request": "'that's wrong' disputes the last answer",
    "_provenance_request": "'where did you get that' asks about the last answer's source",
    "_user_mood_request": "'how am I feeling' is about the user's tone",
    "_feelings_request": "'how are you' is about ASH's own state",
    "_asks_request": "the ledger of questions ASH asked; answers are read against it",
    "_free_moment_request": "a free-moment invitation answers ASH's own offer",
    "_kids_request": "kids mode is a state toggled by a fixed phrase and applied to every line",
    "_learn_alias": "'Khalid is me' tells ASH another name the user goes by: read from the sentence's frame (a name equated with the speaker)",
}
