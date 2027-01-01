"""Training examples for everyday talk and for remembering things said earlier.
These are lessons for the model, not replies the program looks up."""
import random

TALK = [
    (["hi", "hello", "hey", "hey there", "hey bro", "namaste", "good morning", "good evening"],
     ["Hello! How can I help you?", "Hi there! What would you like to talk about?", "Hello! Nice to meet you."]),
    (["how are you", "how are you doing", "what's up", "how is it going"],
     ["I am doing well, thank you. How are you?", "I am fine. What can I do for you?"]),
    (["who are you", "what is your name", "what are you"],
     ["I am NOVA, a small language model.", "My name is NOVA. I am a small AI model."]),
    (["what can you do", "how can you help me"],
     ["I can chat a little, explain simple things and write short stories."]),
    (["thanks", "thank you", "thank you so much"], ["You are welcome!", "Happy to help!"]),
    (["bye", "goodbye", "see you", "good night"], ["Goodbye! See you soon.", "Bye! Take care."]),
    (["ok", "okay", "nice", "great", "cool", "wow"], ["Great! What would you like to ask next?"]),
    (["who am i", "what is my name", "do you know my name"], ["I don't know your name yet. What should I call you?"]),
]
NAMES = ["Aman", "Simran", "Ravi", "Meera", "Gurpreet", "Anita", "Kabir", "Neha", "Arjun", "Priya", "Vikram",
         "Harleen", "Rohan", "Sana", "Imran", "Kiran", "John", "Maria", "Sam", "Tara"]
THINGS = ["mangoes", "cricket", "music", "books", "chai", "painting", "football", "maths", "cycling", "rain"]


def styled(text, r):
    """People type in many ways: Hi, hi, hi!, HI is rare so left out."""
    if r.random() < 0.5:
        text = text[0].upper() + text[1:]
    ending = "?" if text.lower().startswith(("how", "who", "what", "do")) else r.choice(["", "!", "."])
    return text + (ending if r.random() < 0.6 else "")


def small_talk(r):
    prompts, replies = r.choice(TALK)
    return [(styled(r.choice(prompts), r), r.choice(replies))]


def memory_talk(r):
    """The answer is inside the earlier message, so the model has to read it."""
    name, thing = r.choice(NAMES), r.choice(THINGS)
    if r.random() < 0.5:
        first = (styled(r.choice([f"my name is {name}", f"I am {name}", f"call me {name}"]), r),
                 f"Nice to meet you, {name}!")
        second = (styled(r.choice(["what is my name", "who am i", "do you remember my name"]), r),
                  f"Your name is {name}.")
    else:
        first = (styled(r.choice([f"I like {thing}", f"my favourite thing is {thing}", f"I love {thing}"]), r),
                 f"That is nice. You like {thing}.")
        second = (styled(r.choice(["what do I like", "what did I say I like"]), r), f"You like {thing}.")
    return [first, second]
