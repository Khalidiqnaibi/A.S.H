# More ideas, 6 Dec 2026

These follow on from ideas-2026-12-06.md (items 1-142) and keep the same direction: ASH decides by rule, the language model only writes, and every part of ASH contributes. None repeats an earlier item.

Part 1 is 100 new proposals (143-242). Part 2 is 40 ways to use the predictive model (src/brain/predictive.py) to test ASH's abilities, correct its mistakes, and judge how much to correct, the way the brain does.

# Part 1: 100 new proposals

## L. Understanding without the model

143. **A routing contract.** Each rule declares the phrasings it owns. The replay checks after every change that each one still reaches that rule.
144. **Negative examples per rule.** Each rule lists lines it must never take ("open the pod bay doors"), and these are tested too.
145. **A collision report at startup.** If two rules can take the same line, ASH says which ones.
146. **A near-miss log.** Lines that almost matched a rule are kept. ASH asks about the most common one once a day.
147. **Typed slots with checks.** Before acting, app names are checked against the installed apps, times against the clock grammar, and people against the people list.
148. **Unknown words are held.** A word in no lexicon is never looked up or learned until it has been heard twice.
149. **Splitting by intent.** "Thanks, and remind me at 5" is a courtesy plus a command.
150. **Pronouns go stale.** "Close it" means the front window once the last thing mentioned is more than about 2 minutes old.
151. **The screen as the implicit subject.** "How long is this?" means the video in front.
152. **One question normaliser.** "Can you tell me..." and "do you know..." become "what is..." before routing, so every rule benefits.
153. **Domain words force a rule family.** Battery, volume, tab and words like them always reach a rule or an honest "I can't", never the model.
154. **The same line twice in 30 seconds means the first answer missed.** ASH tries the second-best route and says "Trying it another way."
155. **Answers to ASH's own questions bind.** After "X or Y?", "the second one" means Y.
156. **"And..." carries the last verb.** After "what's the time", "and in Tokyo?" keeps the time question.
157. **Ask about the uncertain word only.** Using Whisper's per-word confidence, ASH asks "Open what?" instead of repeating the whole line.

## M. World state and senses

158. **A window history.** "When did I open Word?" and "how long has Chrome been open?" are answered from a record of when windows opened and closed.
159. **An expected-effects table.** "Open X" should produce a window titled ~X within 5 s. The verify step reads this table.
160. **Every fact has an age.** A stale fact is said with it: "as of 10 minutes ago...".
161. **Sensors that disagree are noticed.** If now-playing says playing but there is no sound, ASH notes it.
162. **A summary of changes when the person comes back.** For example: the build failed, battery is down 18%, and 2 messages arrived.
163. **Sound classes feed the activity state:** typing, music, speech or silence.
164. **The timetable is a sense.** Being in a class is part of the world state, not only a reason to stay quiet.
165. **Notifications are counted per app.** The content is never read unless asked.
166. **A watcher on the project folder.** Saved files count as progress on the project.
167. **A download watcher:** "Your download finished."
168. **Device events change behaviour.** Headphones connected means a quieter, shorter voice.
169. **Being offline is a fact.** Lookups are queued, and ASH says so once.
170. **A "status report" (JARVIS).** One line per subsystem, read from the world state.
171. **Presence from the camera:** at the desk or away. It is never used to guess who someone is.
172. **Screen regions are remembered.** "The error at the bottom" refers to the last OCR region there.

## N. Acting

173. **A spoken dry run.** "What would you do if I said close everything?" shows the plan and does nothing.
174. **Action receipts.** Each action records the state before and after, and "what did you just do?" reads the receipt.
175. **Idempotency.** ASH says "It's already muted" instead of acting again.
176. **"Undo all of that."** The last plan's steps are reversed, in reverse order.
177. **A timeout on every action,** with an honest failure line.
178. **A runaway guard.** Key presses and clicks are limited per second.
179. **Never type into password fields** or elevated prompts.
180. **Recording by voice.** "Watch what I do", then "do that again".
181. **Scheduled actions** through the trigger engine: "At 6, close Discord."
182. **Conditional steps.** "Open Spotify, and if it's not logged in, tell me."
183. **Window layouts by name,** such as a "study layout".
184. **Focus mode as one action:** notifications off, distractions closed and a timer started, with everything restored afterwards.

## O. Memory and learning

185. **Facts nobody confirms fade.** Older ones are said with "I think...".
186. **Repetition raises confidence** in a fact.
187. **A fixed ranking of sources:** what the person said, then their notes, then what was learned online, then the model.
188. **Forget by topic:** "Forget everything about Omar."
189. **"What did you learn today?"** Each item comes with its source and can be deleted.
190. **Every learned how-to gets a self-quiz.** Lessons that fail it are flagged.
191. **Spaced repetition** for the person's study topics.
192. **Unused concepts are archived** after 30 days.
193. **Sessions get titles,** for example "debugging the mic, 6 Dec".
194. **"What was I doing last time I opened drawio?"**
195. **One card per person,** with everything said about them merged and duplicates removed.
196. **Preferences only with evidence:** "You skipped 4 of 5 rock songs."
197. **"What changed in what you know about me this week?"**

## P. Conversation and personality

198. **Turn-taking.** ASH does not start speaking within 1.5 s of the person's last word.
199. **Backchannels like "mm" and "yeah" get no reply.**
200. **Topic return.** "Anyway, back to the schema" resumes the earlier topic.
201. **"What have we been talking about?"** is answered from the conversation stack.
202. **A disagreement protocol (TARS).** If the person states something that contradicts what ASH holds, ASH says so once, with the source.
203. **Hedges come from measured confidence,** never from the model's tone.
204. **Running jokes are earned from real events (BMO).** They are kept in the joke ledger with their context.
205. **Real milestones are celebrated,** such as a finished project or a streak.
206. **Short, concrete empathy templates.** They are triggered by the detected mood and never sound like "as an AI".
207. **A limit on using the person's name:** at most once every N minutes.
208. **Voice style by context:** soft at night, brisk while coding.
209. **Consistent signature lines per mode,** such as "Working." and "Done."
210. **An "I'm tired, keep it simple" mode.**
211. **ASH's opinions only from data:** "Your fastest build was Tuesday."
212. **A goodbye that hands over:** "Open items: 2 reminders and the schema question."

## Q. Proactive help

213. **A check-in before deadlines.** One check-in 2 days before a deadline found on screen or in notes.
214. **A coach for repeated errors.** After the same build error 3 times, ASH offers the fix that worked last time.
215. **Break nudges** from activity time, within a budget.
216. **Reminders tied to context,** such as "when I'm in the schema file".
217. **A morning plan** built from yesterday's open items.
218. **An end-of-day wrap:** what is left.
219. **Context bookmarks.** "Remember where I was" saves windows and files; "take me back" restores them.
220. **"Where did I see that error before?"** is searched in ASH's own history.
221. **Clipboard history by voice.**
222. **"Read that for me"** reads the selected text aloud.
223. **A call mode** that keeps only the person's "note: ..." lines.
224. **An offer to automate** any 3-step sequence that happens 3 times.

## R. Self-knowledge and quality

225. **"What can you do" comes from the code graph,** so it always matches the code.
226. **Every capability claim maps to a handler.** A test fails if one does not.
227. **A console panel** showing which rules lines went to.
228. **A latency budget per route,** with breaches logged.
229. **An error budget per module.** A module over budget is named in the debrief.
230. **"Known issues" at startup,** read from the status note's "Not built" list.
231. **"Why didn't you...?"** is answered from the gate and the trace.
232. **"Show your last 5 decisions."**
233. **A ledger of model calls:** why each was made, how long it took, and whether the reply was kept or replaced.
234. **A replaced model reply is a miss** that should get a rule.
235. **Rule candidates.** The same shape of line reaching the model 3 or more times is proposed to the developer as a new rule.
236. **A config self-check at startup.** With media off, keyboard control silently did not exist (6 Dec live run); ASH should say so at startup.
237. **"What version are you?" and "what changed since yesterday?"**
238. **A nightly dry live test** with the trap on, and the results in the morning brief.
239. **Every correction in the journal becomes a test case** automatically.
240. **Dead handlers are flagged** if they have not fired in 30 days of journals.
241. **A nightly self-consistency check.** The same question asked two ways should get the same answer.
242. **A capability matrix for the person:** green, yellow or red per area, from recent success rates.

# Part 2: The predictive model as a self-monitor

src/brain/predictive.py already has the parts needed:

- a latent forward model that predicts the next state from the current state and an intent;
- success counts per intent (`expected_success`, `record_outcome`);
- normalised surprise;
- a prototype per intent;
- `rollout`;
- a replay buffer with `consolidate`.

Today it only feeds the gate. The ideas below use it to check ASH's abilities and to correct ASH, as the brain does with its own predictions.

## S. Predict before acting (like the brain's copy of its own motor command)

P1. **Every action predicts its own outcome:** the window that should appear, the kind of reply, and how the person will likely respond. Afterwards, the difference from what happened is that action's prediction error.

P2. **Predict the person's next move.** After answering, ASH predicts "thanks or silence" versus "repeat or correct". A correction when it expected thanks is a big surprise and should teach a lot; a correction it saw coming should teach little.

P3. **Below a threshold, ask instead of acting.** `expected_success(intent)` is checked before acting. The threshold depends on how costly a mistake would be.

P4. **Predict latency.** If an answer will likely take more than 10 s, ASH says so up front.

## T. Testing its own abilities

P5. **A nightly self-exam.** The day's lines are replayed through routing in a sandbox and compared with what happened and how it turned out, giving each intent's real hit rate.

P6. **A probe set per capability.** Canonical lines plus perturbations (typos, filler words, sound-alikes) give a robustness curve per capability.

P7. **Perturbations from ASH's own hearing mistakes** ("Organ" for "open", "cloud" for "Claude") are used to stress-test routing.

P8. **Capability confidence with uncertainty.** "How good are you at reminders?" is answered with something like "19 of 20 this week."

P9. **Unproven intents are listed.** Any intent with fewer than 5 observations is marked unproven.

P10. **Sense self-tests at startup:**

- the mic hears ASH's own voice played back;
- OCR reads a known test text;
- the camera names a known object.

P11. **Action self-tests in dry mode.** For example, "open notepad" resolves to an executable that exists.

P12. **Drift watch.** Rising prediction error marks the model unreliable (`reliable()` exists), and ASH then leans on its rules.

## U. Correcting itself

P13. **Fused error signals, each with a weight:**

- an explicit correction;
- a repeat;
- an undo;
- anger;
- silence after a question;
- switching away;
- being cut off mid-sentence.

P14. **Blame the stage that failed:**

- hearing, when ASR confidence was low;
- routing, when another rule fit better;
- acting, when the verify step failed;
- wording, when the person said "what?".

Fix that stage, not just the intent.

P15. **A fast fix in the moment.** ASH offers the runner-up interpretation from arbitration: "Did you mean Y?"

P16. **A slow fix overnight.** The replay buffer is consolidated, then thresholds, the lexicon and aliases are adjusted.

P17. **Counterfactual replay.** For each failed line, ASH checks what every other route would have said. Plausible winners are proposed as new aliases or rules.

## V. How much to correct (how the brain weighs its errors)

P18. **Update size depends on how reliable the evidence is.** The update is the error times its reliability. An intent that has been stable for weeks barely moves after one failure, which is probably noise; an intent that varies a lot learns fast.

P19. **Volatility tracking.** If an intent's success rate shifts suddenly (after a code change), its learning rate is raised for a while.

P20. **Surprise gating.** Only errors ASH did not expect cause big updates.

P21. **Weight by where the correction came from.** A typed correction counts more than a spoken one with low ASR confidence, which counts more than a correction inferred from silence.

P22. **Weight by cost.** Closing the wrong app weighs more than a weak chat reply.

P23. **Hysteresis.** A rule changes only after k errors within a window, not after one.

P24. **A daily cap** on how much any parameter can change, like homeostasis.

P25. **Decay toward the prior.** An adjustment that is not reinforced fades, so one bad day does not stick.

P26. **A calibration check.** ASH measures per intent how often it is right when it is sure. If it is overconfident, all confidences are scaled down.

P27. **Learning to learn.** ASH checks whether past corrections reduced errors. If they made things worse, the learning rate is lowered.

P28. **An over-correction detector.** If rules start missing lines they used to get right, ASH backs off.

P29. **Two speeds of memory.** Fast exceptions ("this phrase means this intent") sit beside slow general rules, like the brain's fast memory beside its slow, generalising one.

## W. Knowing when to doubt itself

P30. **A feeling of knowing.** Before searching memory, ASH predicts whether the answer is there, so "I don't think I have that" comes fast.

P31. **Conflict monitoring.** When two meanings score close, the conflict is flagged and ASH asks. The conflict rate is tracked per area.

P32. **A self-catch right after speaking.** If the grounding check changed things and surprise is high, ASH says "Let me correct that" before the person has to.

P33. **Hedges only when confidence is low.**

P34. **Monitor its own speech.** What was said is compared with what was meant (the frame); a mismatch is a wording error.

P35. **A daily calibration report.** For example: "sure 40 times, wrong 2; unsure 10 times, right 7." The ask threshold is adjusted from it.

P36. **"How sure are you?"** is answered from the calibration record, not from the model.

## X. Using predictions across ASH

P37. **Predict whether a remark will be welcome** in the current activity, and use that as the gate threshold.

P38. **Predict which words ASR will mishear,** and feed them to the vocabulary hints.

P39. **Predict the machine's memory trend,** and warn before the 92% hold starts.

P40. **Use `rollout` to rehearse a multi-step plan** before running it, catching the likely failing step in advance.
