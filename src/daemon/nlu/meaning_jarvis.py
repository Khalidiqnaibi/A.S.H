"""
src/daemon/nlu/meaning_jarvis.py

The JARVIS-direction features (documentation/ideas-2026-12-01c.md) reached by MEANING: the action ledger, the recommender, start of work, deadlines, research goals, watchers, scenes, the phone. meaning.py
merges this in; jarvis.py answers the labels. Each label has example sentences, a builder (the canonical phrase) and ordinary sentences about the same topics that must NOT be taken.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional


def _fixed(phrase: str) -> Callable[[str], Optional[str]]:
    return lambda text: phrase


SEEDS: Dict[str, List[str]] = {
    "what_did": ["what did you just do", "what have you done lately", "list the things you changed today", "what was the last thing you did on my computer", "tell me what you did for me just now",
                 "which actions did you take recently", "show me what you have done in the last few minutes"],
    "rec_now": ["what should I listen to right now", "suggest some music for me", "what should I watch tonight", "give me an idea of what to do now", "recommend me a song for coding", "pick something good for me to listen to",
                "I'm bored, what should I do", "what do you think I'd enjoy playing", "put together something for me to listen to while I work"],
    "rec_learn": ["what should I learn next", "what should I study now", "what topic should I work on next", "which lesson should I go over again", "what do you think I should revise", "tell me what to study next",
                  "which of my lessons needs more work"],
    "rec_why": ["why did you suggest that", "why that one", "what made you recommend that", "how did you come up with that suggestion", "why are you recommending this to me", "on what basis did you pick that"],
    "rec_less": ["less like this", "don't suggest that kind of thing again", "I don't want more of that", "stop recommending that to me", "show me fewer suggestions like that", "that's not my taste, less of it please"],
    "research_goal": ["look into FPGA projects with parts I can get here and tell me tomorrow", "research cheap 3d printers and get back to me later", "dig into how solar panels are priced and tell me tonight",
                      "investigate good laptops for programming and let me know tomorrow", "find out about learning rust from scratch and report back", "can you look into drone regulations and tell me when you are done",
                      "go and research the best books on compilers and tell me tomorrow"],
    "watch_web": ["tell me when this page changes", "let me know when that website is updated", "keep an eye on this page and tell me if it changes", "watch this site for me and notify me when something new appears",
                  "tell me when the video gets uploaded on that channel page", "notify me when this listing changes", "check this page every so often and tell me when it says available"],
    "debrief": ["wrap up my session", "give me a recap of today", "how did my study session go", "summarize what I got done today", "debrief me on this session", "what did I learn today", "sum up my day for me",
                "recap what we did today", "let's wrap up for the day"],
    "ask_other": ["ask that to Gemini", "put that question to ChatGPT", "send my last question to Claude", "see what Copilot says about that", "ask Gemini the same question",
                  "run that question by ChatGPT", "check with Claude on what I just asked", "pass that question on to Perplexity"],
    "decide": ["should I learn Rust or Go", "help me choose between an Arduino and a Raspberry Pi", "which is better for me, an FPGA or a microcontroller", "should I build the robot arm with servos or steppers",
               "I can't decide between Python and C for this project", "help me decide whether to use SQLite or Postgres", "should I buy the ESP32 or the Pico", "which should I pick, Linux or Windows for this"],
    "birthdays_soon": ["whose birthday is coming up", "any birthdays soon", "who has a birthday this week", "do I have any birthdays to remember this month", "remind me whose birthday is next",
                       "which of my friends has a birthday coming", "are there birthdays coming up"],
    "gift_idea": ["what should I get Omar for his birthday", "gift idea for my sister", "what would Omar like as a present", "help me pick a present for Sara", "what could I give my friend for his birthday",
                  "I need a birthday present for my brother", "what gift would my mother like"],
    "to_phone": ["send my last lesson to my phone", "put today's recap on my phone", "send what I learned today to my phone", "text myself the summary of this lesson", "push the debrief to my phone",
                 "send the lesson about FPGAs to my phone", "put that explanation on my phone so I can read it later"],
    "week_report": ["give me a report card on how you did this week", "how good were you this week", "where did you let me down this week", "grade yourself for the week", "rate your own performance lately",
                    "what are your weak spots", "how did you do this week compared to what I needed", "tell me where you need to improve"],
    "lecture_start": ["take notes while I listen to this lecture", "start lecture notes", "listen in on my class and note the important parts", "keep notes of this meeting", "start taking notes from the lecture",
                      "I'm in a lecture now, write down what is said", "note down what the teacher says in this class"],
    "lecture_stop": ["stop the lecture notes", "that's the end of the lecture, give me the notes", "finish taking notes", "end the meeting notes", "okay the class is over, show me what you noted",
                     "stop listening to the lecture and save the notes", "the meeting is done, summarize what you heard"],
    "video_said": ["what did he just say", "what did she just say in the video", "repeat what the speaker said a moment ago", "what was that last part", "say again what they explained there",
                   "what did he say a moment ago", "I missed what the presenter said", "what did he say at 12:30"],
    "notif_recent": ["what was the latest notification I received", "what was that notification", "did I get any messages today", "any new messages from Linda", "who messaged me", "what notification just came in",
                     "show me my last notification", "which app sent me that notification"],
    "doc_ask": ["what does the book say about making a wheel", "according to my documents how do I make paper", "look in the book for how to smelt iron", "what does it say in that book about fertilizer",
                "find where my notes explain glass", "search my documents for soap", "what did the book teach about writing", "in the pdf, how do they make a compass"],
    "code_about": ["what does youtube.py do", "what does your predictive model do", "what is the chooser module for", "what does ambient.py do", "what is your toasts file for", "what does the knowing module do",
                   "how does your chooser module work", "what does the meaning router do in your code", "explain how your code is organised", "tell me about your ambient module in your source",
                   "what is the memory module in your code base for", "how is your code base structured", "walk me through your own code", "which of your modules uses the encoder",
                   "list what your learning feature's code does", "how do you learn stuff internally using your code", "what is your level of knowledge of your own code", "how does your memory work in your code",
                   "what does the file selfknow.py do", "so your knowme code and features are useless", "your selfknow module is useless", "is the learning code in your source any good", "how is your hearing implemented in the source", "which part of your code handles typed commands"],
    "code_weak": ["what are the weak spots in your code", "what is the worst part of your code base", "which parts of your own code have no tests", "where is your code fragile",
                  "what is wrong with your code base", "what are your shortcomings as a program", "which modules of yours are too big"],
    "code_next": ["what should be improved next in your code", "what are the next steps for your code base", "what would you build next in your own code", "what is left to build in your source",
                  "what is still missing from your code", "what is next on your own to-do list as a program", "do you have any known issues", "what are your known bugs"],
    "miss_report": ["where do you miss the most", "where are you weakest when answering me", "what do you get wrong most often", "which of my requests do you fail at",
                    "what mistakes do you keep making", "how often do I have to correct you", "which kinds of questions do you get wrong", "where do you let me down the most"],
    "needs_report": ["what should you get better at", "what do you need to improve", "where do you need work", "what do you need to learn about me", "what are your weak points that you could work on",
                     "what would make you better at helping me", "which subjects should you study up on", "what are you trying to get better at"],
    "habit_patterns": ["what patterns have you noticed in what I do", "what do I usually do together", "what habits have you picked up from watching me", "which things do I always do one after the other",
                       "what do I tend to do after opening my editor", "tell me the routines you have seen in how I work", "what are my habits on this computer", "which apps do I use together"],
}

BUILD: Dict[str, Callable[[str], Optional[str]]] = {k: _fixed(v[0]) for k, v in SEEDS.items()}
EFFECT: set = set()
SIBLINGS: List[set] = [{"notif_recent", "debrief"}, {"doc_ask", "debrief"}, {"needs_report", "miss_report"}, {"needs_report", "code_next"}, {"miss_report", "week_report"}, {"miss_report", "code_weak"}, {"habit_patterns", "week_report"}, {"habit_patterns", "what_did"}, {"code_weak", "week_report"}, {"code_weak", "code_next"}, {"code_about", "code_weak"}, {"video_said", "what_did"}, {"video_said", "lecture_stop"}, {"lecture_start", "lecture_stop"}, {"lecture_start", "debrief"}, {"week_report", "debrief"}, {"week_report", "what_did"}, {"to_phone", "debrief"}, {"gift_idea", "rec_now"}, {"gift_idea", "birthdays_soon"}, {"decide", "rec_now"}, {"decide", "rec_learn"}, {"ask_other", "rec_why"}, {"debrief", "what_did"}, {"debrief", "rec_learn"}, {"research_goal", "watch_web"}, {"research_goal", "rec_learn"}, {"rec_now", "rec_learn"}, {"rec_why", "rec_less"}, {"rec_now", "what_did"}]
NONE: List[str] = [
    "turn off notifications while I study", "mute all notifications", "how do notifications work on android", "I hate notifications", "the notification sound is too loud", "send a message to Omar", "I wrote a long message yesterday",
    "the book is on the table", "I read a book yesterday", "what does the news say about the election", "what does the weather say", "search the web for glass", "I lost my notes", "my files are in a mess",
    "where do you live", "what should I get better at at chess", "how do I get better at drawing", "what do I need to learn for the exam", "where is the nearest pharmacy", "where did I put my keys", "what do you get for lunch", "I always get this wrong", "how often do I need to water the plants", "which mistakes did the team make",
    "list what you learned today", "what did you learn from the folder", "how do I learn stuff faster", "how do you learn a language", "what is your level of knowledge about cooking", "how does memory work in the human brain",
    "give me an example", "give me an exaple", "give me an examlple", "give me another example of that", "give me a hint", "give me a minute", "give me an example of how it works",
    "I have a habit of biting my nails", "what are the habits of effective people", "what design patterns are used in python", "what do you usually do on weekends", "I usually wake up at six",
    "do I always have to open the file first", "my mother always does that", "what patterns are in the stock market",
    "my code has a bug in it", "review my code please", "what is wrong with this code snippet", "write a function for me in python", "the code base at work is a mess", "how does a hash table work",
    "what are your weak spots this week", "what does the chooser at the restaurant recommend",
    "what should I cook tonight", "what should I eat for lunch", "what should I wear to the wedding", "what should I buy my mother", "what should I name the puppy", "what should I say to her",
    "what did you just say", "what did you think of the film", "what did he just do to the car", "I did a lot today", "you did great yesterday", "what have you been up to lately",
    "the music at the party was too loud", "my brother recommended a good song yesterday", "I should learn to cook", "why did the bus come late", "that suggestion box is always empty",
    "she suggested we go to the beach", "what should we have for dinner", "I will study tomorrow", "less sugar in my coffee please", "why is the sky blue",
    "I will look into it later myself", "she is researching her family tree", "my brother looked into the engine yesterday", "the page changed color when I clicked", "tell me when the download finishes",
    "let me know when chrome closes", "tell me when the battery is charged", "this website is so slow", "the page is blank", "I looked at the page yesterday and it was fine",
    "what did you just say", "what did she say to you yesterday", "he just said he is coming", "what did the teacher say about the exam", "repeat after me", "say that again louder",
    "I have a lecture tomorrow", "the lecture was boring", "stop the music", "stop talking", "the meeting is at three", "my teacher is strict", "I took notes in class yesterday", "the class starts at nine",
    "how was my week", "what did I do this week", "grade my essay", "how good is this laptop", "rate this movie for me", "my weak spot is the left knee", "where did you put my keys", "how did the team do this week",
    "send the email to the team", "put the phone on silent", "my phone is on the desk", "text Omar I am late", "find my phone", "send that file to my phone", "where is my phone",
    "happy birthday to you", "my birthday is in march", "the birthday party was great", "I forgot the cake for the party", "what is a birthday paradox", "she gave me a nice present yesterday",
    "should I wear the blue shirt or the red one", "should I go to bed or stay up", "should I eat now or later", "should I call her or text her", "should I go to the gym or rest today",
    "is it going to rain or snow", "do you want tea or coffee", "I think Python or C is fine", "should I say sorry",
    "ask Omar to call me back", "ask him that question tomorrow", "ask the teacher about it", "I asked Gemini yesterday and it was wrong", "claude is an app on my pc", "what is chatgpt",
    "switch to cloud", "the cloud was full of storms", "send my last email to the team", "put that on the table", "give that to Omar", "check with the bank on my balance",
    "what did you learn", "wrap the present in blue paper", "I wrapped the cables up", "the recap of the match was long", "my day was long",
    "summarize this article for me", "how did the football match go", "what did the teacher teach today", "today was busy at work",
    "the things she did for me were kind", "my brother did the dishes lately", "what did the teacher do in class",
]
LABELS = set(SEEDS)
