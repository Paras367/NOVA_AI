"""NOVA agent: understands a command, picks a tool, does the job, reports back.
The choosing is done by clear rules (no training). Kaam pakka, offline."""
import datetime
import json
import re
import threading

from chat import brain, cohere_link, personal, mind, storyteller, understand, web, writer
from utils.config import ROOT
from utils.device import free_disk_gb, free_ram_gb

WORKSPACE = ROOT / "workspace"          # the only folder the agent reads and writes files in
STATE = WORKSPACE / "agent_state.json"

ABILITIES = """I can do these, all offline:
  time | date | system status
  add task buy milk | show tasks | done 1
  note Call mom on Sunday | show notes
  remind me in 10 minutes to drink water   (works while this chat is open)
  list files | read file plan.txt | save it to result.txt
  learn that Python is a programming language
  online on | online off | study black holes | curious | yes
  read https://... | forget black holes
  write about water | summarise water
  memory on | memory off   (your personal lines)
  cohere on | cohere off   (needs your API key)
  story One morning,    (the writer model makes its own lines)
  compare first sentence | second sentence   (or just type two sentences)
  25 x 4  | ask about your notes and taught questions
Chain steps with 'then':  25 x 4 then save it to result.txt"""


def load_state():
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"tasks": [], "notes": []}


def save_state(state):
    WORKSPACE.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def safe_file(name):
    """Plain text files inside workspace only; no paths, so nothing else can be touched."""
    if not re.fullmatch(r"[\w\- ]+\.(txt|md)", name):
        return None
    return WORKSPACE / name


def now_time(_, __):
    return datetime.datetime.now().strftime("It is %I:%M %p.")


def today(_, __):
    return datetime.date.today().strftime("Today is %A, %d %B %Y.")


def status(_, __):
    return f"Free RAM {free_ram_gb():.1f} GB, free disk {free_disk_gb():.1f} GB."


def add_task(found, _):
    state = load_state()
    state["tasks"].append(found["text"])
    save_state(state)
    return f"Task {len(state['tasks'])} added: {found['text']}"


def show_tasks(_, __):
    tasks = load_state()["tasks"]
    return "\n".join(f"  {i}. {t}" for i, t in enumerate(tasks, 1)) or "No tasks. Chill karo."


def done_task(found, _):
    state, number = load_state(), int(found["number"])
    if not 1 <= number <= len(state["tasks"]):
        return "No task with that number."
    task = state["tasks"].pop(number - 1)
    save_state(state)
    return f"Done: {task}"


def add_note(found, _):
    state = load_state()
    state["notes"].append(found["text"])
    save_state(state)
    return "Noted."


def show_notes(_, __):
    return "\n".join(f"  - {n}" for n in load_state()["notes"]) or "No notes yet."


def remind(found, _):
    number = int(found["number"])
    seconds = number * {"s": 1, "m": 60, "h": 3600}[found["unit"][0].lower()]
    if not 0 < seconds <= 86400:
        return "I can set reminders up to 24 hours."
    timer = threading.Timer(seconds, lambda: print(f"\n\a[REMINDER] {found['text']}\nYou: ", end="", flush=True))
    timer.daemon = True
    timer.start()
    return f"Okay, I will remind you in {number} {found['unit']}."


def list_files(_, __):
    names = sorted(p.name for p in WORKSPACE.glob("*") if p.suffix in (".txt", ".md"))
    return ", ".join(names) or "The workspace is empty."


def read_file(found, _):
    path = safe_file(found["name"])
    if not path or not path.is_file():
        return "I can only read .txt or .md files that exist in the workspace folder."
    return path.read_text(encoding="utf-8", errors="replace")[:1500]


def save_last(found, session):
    path = safe_file(found["name"])
    if not path:
        return "Use a simple name like result.txt"
    if not session.get("last"):
        return "There is nothing to save yet."
    WORKSPACE.mkdir(exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:   # append, never overwrite
        f.write(session["last"] + "\n")
    return f"Saved to workspace/{path.name}"


def learn(found, _):
    """'Paras Dhiman (CyberVex), also known as X, is ...' -> saved under 'Paras Dhiman'."""
    text = found["text"].strip()
    plain = re.sub(r"\(.*?\)|,\s*also known as [^,]+,", "", text)
    parts = re.match(r"\s*(?P<subject>[^.,!?]{2,60}?)\s+(?P<verb>is|are|was|were)\s+\S", plain)
    if not parts:
        return "Say it as a fact, like: learn that Python is a programming language."
    subject, verb = parts["subject"].strip(), parts["verb"]
    brain.teach(f"What {verb} {subject}?", f"{text[0].upper()}{text[1:].rstrip(' .')}.")
    return f"Learnt. Ask me about {subject}."


def note_unknown(topic):
    state = load_state()
    waiting = state.setdefault("unknown", [])
    if topic not in waiting:
        state["unknown"] = (waiting + [topic])[-20:]
        save_state(state)


def set_online(found, session):
    session["online"] = found["mode"].lower() == "on"
    return "Online study is ON. Unknown topics are searched on Wikipedia." if session["online"] else "Offline now."


def study_topic(found, session):
    if not session["online"]:
        return "I am offline. Type 'online on' first."
    item, problem = web.study(found["topic"])
    return web.describe(item, session) if item else problem


def curious(_, session):
    """Looks back at what it could not answer, and studies up to 3 of those."""
    state = load_state()
    waiting = state.get("unknown", [])
    if not waiting:
        return "Nothing is puzzling me right now."
    if not session["online"]:
        return "I want to learn about: " + ", ".join(waiting) + ". Type 'online on', then 'curious'."
    report = []
    for topic in waiting[:3]:
        item, problem = web.study(topic)
        report.append(f"Studied {item['title']}" if item else f"{topic}: {problem}")
    state["unknown"] = waiting[3:]
    save_state(state)
    return "\n      ".join(report)


def read_page(found, session):
    if not session["online"]:
        return "I am offline. Type 'online on' first."
    item, problem = web.read_url(found["url"])
    return web.describe(item, session) if item else problem


def forget_topic(found, _):
    return f"Forgot {web.forget(found['topic'])} saved web item(s)."


def set_memory(found, _):
    personal.enabled = found["mode"].lower() == "on"
    return f"Personal memory is {'on' if personal.enabled else 'off'}."


def set_cohere(found, session):
    if found["mode"].lower() == "off":
        session["cohere"] = False
        return "Cohere is off."
    if not cohere_link.api_key():
        return "No key found. Put COHERE_API_KEY=your_key in a .env file next to main.py."
    session["cohere"] = True
    return "Cohere is ON. Unknown questions and related memory snippets are sent to Cohere."


def write_about(found, session):
    topic = found["topic"]
    if session.get("cohere"):
        answer, source = mind.blend(f"Write a short, connected paragraph about {topic}.", [])
        return answer or source
    picked = mind.related(topic, mind.memory_snippets(with_questions=False), online=False, top=4)
    if not picked:
        return "I have nothing related to that yet. Study it online or add a text file."
    return " ".join(picked) + "\n      (Related lines from memory. Turn cohere on to weave them together.)"


def tell_story(found, _):
    text = storyteller.tell(found["start"])
    return text or "Train the writer first: python train_writer.py"


def summary(found, _):
    return writer.summarise(found["topic"]) or "I have read nothing about that yet."


def judge(first, second, session):
    """Word report always; meaning verdict too when Cohere is on."""
    report = understand.compare(first, second)
    if session.get("cohere"):
        try:
            verdict = cohere_link.chat("In 2 sentences, say whether these two texts relate in meaning, and how.",
                                       [{"role": "user", "content": f"1: {first}\n2: {second}"}])
            report += f"\n      Meaning (Cohere): {verdict}"
        except (OSError, ValueError, KeyError) as error:
            report += f"\n      (Cohere unavailable: {error})"
    return report


def compare_two(found, session):
    return judge(found["first"], found["second"], session)


def can_count(_, __):
    return "Yes. Type it like 25*4 or 90/3+2. I do + - * / and brackets."


def abilities(_, __):
    return ABILITIES


TOOLS = [
    ("clock", r"(what('s| is) the )?time( now| is it)?|what time is it( now)?", now_time),
    ("calendar", r"(what('s| is) )?(the |today's )?date( today)?|what day is it( today)?", today),
    ("system", r"system status|(check )?(ram|disk)( status)?", status),
    ("add_task", r"(add task|todo)\s+(?P<text>.+)", add_task),
    ("show_tasks", r"(show|list|my) tasks", show_tasks),
    ("finish_task", r"(done|finish task)\s+(?P<number>\d+)", done_task),
    ("finish_help", r"done|finish task", lambda *_: "Which one? Type done 1 (see show tasks)."),
    ("add_note", r"(note|note down)\s+(?P<text>.+)", add_note),
    ("show_notes", r"(show|list|my) notes", show_notes),
    ("reminder", r"remind me in (?P<number>\d+) (?P<unit>seconds?|minutes?|hours?) to (?P<text>.+)", remind),
    ("list_files", r"(show|list) files", list_files),
    ("read_file", r"(read|open) file (?P<name>.+)", read_file),
    ("save_file", r"save (it|that|this) (to|in) (?P<name>.+)", save_last),
    ("learn", r"(learn|remember)\s+(?!about\b)(that\s+)?(?P<text>.+)", learn),
    ("online", r"online (?P<mode>on|off)", set_online),
    ("study", r"(study|search|learn about|google|curious)\s+(?P<topic>.+)", study_topic),
    ("curious", r"curious|what are you curious about", curious),
    ("compare", r"compare\s+(?P<first>[^|]+)\|\s*(?P<second>.+)", compare_two),
    ("read_web", r"read\s+(?P<url>https?://\S+)", read_page),
    ("forget", r"forget\s+(?P<topic>.+)", forget_topic),
    ("write", r"(write about|make sentences about|write on)\s+(?P<topic>.+)", write_about),
    ("summary", r"(summarise|summarize)\s+(?P<topic>.+)", summary),
    ("memory", r"memory (?P<mode>on|off)", set_memory),
    ("cohere", r"cohere (?P<mode>on|off)", set_cohere),
    ("story", r"(story|imagine)\s+(?P<start>.+)", tell_story),
    ("maths_help", r"can you (solve|do) (math\w*|arith\w*)", can_count),
    ("help", r"what can you do|what do you do|help me|abilities", abilities),
]


def pick_tool(step):
    text = step.strip().rstrip("?.!")
    for name, pattern, action in TOOLS:
        found = re.fullmatch(pattern, text, re.I)
        if found:
            return name, action, found
    return None


def run(message, session, answer_question):
    """Returns a list of (answer, source), one for every step."""
    two = re.fullmatch(r"(?P<first>[^.!?।]{8,}[.!?।])\s+(?P<second>[^.!?।]{8,}[.!?।])", message)
    if two and not re.match(r"(learn|remember|note|add task|todo)\b", message, re.I):
        return [(judge(two["first"], two["second"], session), "tool: compare")]
    steps = re.split(r"\s+(?:and then|then)\s+", message)
    if not any(pick_tool(step) for step in steps):
        steps = [message]               # an ordinary sentence that just contains 'then'
    results = []
    for step in steps:
        tool = pick_tool(step)
        if tool:
            name, action, found = tool
            answer, source = action(found, session), f"tool: {name}"
        else:
            answer, source = answer_question(step, session)
        if source and not source.startswith("tool:"):
            session["last"] = answer    # what 'save it' refers to
        results.append((answer, source))
    return results
