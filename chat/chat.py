"""Terminal chat with NOVA. Fully offline."""
import argparse
import re

from chat import agent, brain, cohere_link, mind, understand, v2_engine, web
from chat.memory import ChatMemory
from model.transformer import NovaModel
from tokenizer.byte_tokenizer import ByteTokenizer
from utils.checkpoint import latest_checkpoint, load_checkpoint
from utils.config import load_settings, utf8_console
from utils.device import setup_device

USER = "<|user|> "
BOT = "<|assistant|> "
END = "\n<|end|>\n"
UNKNOWN = "(No clean answer. I probably haven't learnt that wording yet.)"
NOT_TAUGHT = "I don't know that yet. Teach me:  /teach your question = the answer"

HELP = """Ask "what can you do" to see agent commands.
/teach question = answer   (learns it at once)
/raw on   (let the model guess unknown questions)   /raw off
/temp 0.8   /topk 40   /topp 0.9   /maxlen 384
/history 2 (send last 2 turns to the model, 0 = off)   /reset
/clear-memory (delete saved history)   /help   /exit"""


def format_turn(user, reply=None):
    text = f"{USER}{user}\n{BOT}"
    return text if reply is None else f"{text}{reply}{END}"


def build_prompt(tokenizer, history, message, budget):
    """Newest message first; add older turns only while they fit."""
    prompt = tokenizer.encode(format_turn(message))
    if len(prompt) > budget:
        return None
    for user, reply in reversed(history):
        older = tokenizer.encode(format_turn(user, reply))
        if len(older) + len(prompt) > budget:
            break
        prompt = older + prompt
    return prompt


def load_model():
    path = latest_checkpoint("finetune")
    stage = "finetune"
    if not path:
        path, stage = latest_checkpoint("pretrain"), "pretrain"
    if not path:
        raise SystemExit("No trained model yet. See \"Train your own\" in README.md.")
    state = load_checkpoint(path)
    model = NovaModel(**state["model_config"])
    model.load_state_dict(state["model"])
    model.eval()
    return model, stage, path.name


def reply_to(model, tokenizer, history, message, gen):
    context = model.context_length
    prompt = build_prompt(tokenizer, history, message, context - context // 4)
    if prompt is None:
        return None
    ids = model.generate(prompt, gen["max_new_tokens"], gen["temperature"], gen["top_k"], gen["top_p"],
                         stop=tokenizer.encode("<|end|>"))
    text = tokenizer.decode(ids).split("<|")[0].strip()
    # A good reply ends itself with <|end|>. Running to the limit or broken bytes means junk.
    finished = len(ids) < gen["max_new_tokens"]
    return text if finished and text and "\ufffd" not in text else UNKNOWN


def respond(message, session):
    """Tries the surest source first. Returns (answer, source)."""
    if session.get("v2"):
        return v2_engine.respond(message, session)
    name = re.match(r"(?:my name is|मेरा नाम)\s+(\S+?)(?:\s+है)?[.!।]?$", message, re.I)
    if name:
        session["name"] = name.group(1)
        return f"Nice to meet you, {session['name']}!", "memory"
    if session["name"] and brain.key_of(message) in ("what is my name", "who am i"):
        return f"Your name is {session['name']}.", "memory"
    if message.lower().strip(" .!") in ("yes", "haan") and session.get("offer"):
        if not session["online"]:
            return "Turn online on first, then say yes.", ""
        item, problem = web.study(session["offer"])
        session["offer"] = None
        return (web.describe(item, session), "web") if item else (problem, "")
    result = brain.calculate(message)
    if result is not None:
        return result, "maths"

    model, tokenizer, gen = session["model"], session["tokenizer"], session["gen"]
    past = session["history"][-session["keep"]:] if session["keep"] else []
    pairs, topic = brain.load_pairs(), understand.topic_of(message)
    pair = brain.find_pair(message, pairs) or brain.find_pair(topic, pairs) or brain.find_pair(f"who is {topic}", pairs) \
        or brain.find_pair(topic.rstrip("s"), pairs)
    if pair:
        question, stored = pair
        private = brain.is_personal(question)
        if brain.was_trained(question, stored):
            answer = reply_to(model, tokenizer, past, question, gen)
            if answer not in (None, UNKNOWN):
                return answer, "personal" if private else "model"
        return stored, "personal" if private else "saved line"
    learnt = web.recall(topic)
    if learnt:
        return web.describe(learnt, session), "learnt online"
    problem = ""
    if session["cohere"]:
        answer, source = mind.blend(message, session["shared"])
        if answer:
            return answer, source
        problem = source + ". "
    elif mind.cached(message):
        return mind.cached(message), "cohere memory"
    note = brain.search_notes(message)
    if note:
        return note[0], f"notes: {note[1]}"
    if session["raw"]:
        answer = reply_to(model, tokenizer, past, message, gen)
        return answer or "That message is too long.", "model guess"
    worth_searching = len(topic) > 2 and len(topic.split()) <= 6 and brain.key_of(topic) not in web.CHITCHAT
    if session["online"] and worth_searching:
        item, problem = web.study(topic)
        return (web.describe(item, session), "web") if item else (problem, "")
    if worth_searching:
        agent.note_unknown(topic)
    return problem + NOT_TAUGHT + "  (or: online on / cohere on)", ""


def remember_for_cohere(session, message, answer, source):
    """Only general turns may travel to Cohere: no tools, tasks, notes or personal answers."""
    if not source.startswith(("tool", "memory", "personal")):
        session["shared"] = (session["shared"] + [(message, answer)])[-3:]


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--memory", action="store_true", help="save chat history and reload it next time")
    parser.add_argument("--old", action="store_true", help="use the previous small model")
    args = parser.parse_args()

    utf8_console()
    settings = load_settings()
    setup_device(settings["system"]["threads"])
    v2 = None if args.old else v2_engine.load()
    # The old small model is needed only when v2 is not there (a fresh clone has only v2)
    model, stage, checkpoint = (None, "", "") if v2 else load_model()
    gen = dict(settings["generation"])
    gen["max_new_tokens"] = max(gen["max_new_tokens"], 384)   # long Hindi/Punjabi replies need room
    memory = ChatMemory() if args.memory else None
    session = {"model": model, "tokenizer": ByteTokenizer(), "gen": gen, "name": None, "keep": 0,
               "raw": False, "online": False, "cohere": False, "shared": [], "history": memory.recent() if memory else []}

    session["v2"] = v2
    session["v2state"] = v2_engine.new_state()
    shown = session["v2"]["name"] if session["v2"] else f"{stage}/{checkpoint}"
    print(f"\nNamaste! NOVA is ready ({shown}). Type /help for commands.")
    keys = {"/temp": ("temperature", float), "/topk": ("top_k", int),
            "/topp": ("top_p", float), "/maxlen": ("max_new_tokens", int)}
    while True:
        try:
            message = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not message:
            continue
        command, _, value = message.partition(" ")
        if command in ("/exit", "exit", "quit"):
            break
        if command == "/help":
            print(HELP)
        elif command == "/teach":
            question, sign, answer = value.partition("=")
            if sign and question.strip() and answer.strip():
                brain.teach(question.strip(), answer.strip())
                print("Saved. I can answer it now; train later to put it into the model.")
            else:
                print("Example: /teach Who built you? = Paras built me.")
        elif command == "/raw":
            session["raw"] = value == "on"
            print(f"Raw guessing {'on' if session['raw'] else 'off'}.")
        elif command == "/reset":
            session["history"], session["shared"], session["name"] = [], [], None
            session["v2state"] = v2_engine.new_state()
            print("Context cleared.")
        elif command == "/clear-memory":
            if input("Delete saved history? (yes/no): ").strip().lower() == "yes":
                ChatMemory().clear()
                session["history"], session["shared"] = [], []
                print("Deleted.")
        elif command == "/history" and value in ("0", "1", "2", "3", "4"):
            session["keep"] = int(value)
            print(f"Sending the last {value} turn(s) to the model.")
        elif command in keys:
            key, kind = keys[command]
            try:
                gen[key] = kind(value)
                print(f"{key} = {gen[key]}")
            except ValueError:
                print(f"Example: {command} {gen[key]}")
        elif command.startswith("/"):
            print("Unknown command or value. Type /help.")
        else:
            try:
                results = agent.run(message, session, respond)
            except KeyboardInterrupt:
                print("\nReply stopped.")
                continue
            except OSError as error:
                print(f"NOVA: File problem: {error}")
                continue
            for answer, source in results:
                print(f"NOVA: {answer}" + (f"   [{source}]" if source else ""))
                if source and answer != UNKNOWN:
                    session["history"] = (session["history"] + [(message, answer)])[-10:]
                    remember_for_cohere(session, message, answer, source)
                    if memory:
                        memory.add(message, answer)
    print("\nPhir milenge!")
