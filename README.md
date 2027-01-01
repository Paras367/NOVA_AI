# NOVA AI

A small language model **built and trained from scratch** on a dual-core laptop CPU with about 8 GB RAM,
with a terminal chat, a local web page and a few offline tools. Made in India, by hand and with chai.

## What it is, honestly
- Own BPE tokenizer (4,000 tokens) and own GPT-style Transformer: 4 layers, 4 heads, 192 dimensions,
  context 192, about 2.6 million parameters. Random initial weights, no pretrained model.
- Pretrained on Simple English Wikipedia, then fine-tuned on chats, definitions and short stories.
- **Good for:** greetings, remembering your name in a conversation, simple story patterns.
- **Not good for:** facts, reasoning, code. Facts are looked up in an offline encyclopedia, maths is calculated,
  and each reply shows where it came from.
- Cohere and web search are optional and off by default. Without them NOVA runs offline.

## Set up (Windows PowerShell)
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt

## Train your own (weights and data are not in this repository)
    python tools\get_corpus.py --limit-mb 100   # asks first; downloads about 300 to 400 MB
    python tools\prepare_v2.py
    python training\pretrain_v2.py --hours 8    # add --resume to continue
    python tools\prepare_chat_v2.py
    python training\finetune_v2.py
    python tools\build_index.py                 # offline encyclopedia

The tokenizer in `tokenizer\bpe_4000.json` is included. Times depend on your CPU; keep the laptop plugged in.

## Run
    python main.py          # terminal, type: what can you do
    python nova_web.py      # http://127.0.0.1:8000

`/teach question = answer` saves to `memory\`, which is never used for training.
For Cohere, put `COHERE_API_KEY=...` in a `.env` file and type `cohere on`. Your message and related
notes are then sent to Cohere. Web study (`online on`) sends the topic you ask about.

## Test
    python -m unittest tests.test_engine tests.test_model_v2 tests.test_tokenizer -v
    python tests\evaluate_v2.py

## Older experiments
`model\transformer.py`, `train_writer.py` and `main.py --old` are the first byte-level models, kept for learning.

## Data and licence
Training text and encyclopedia: Simple English Wikipedia, CC BY-SA 4.0, downloaded from
https://dumps.wikimedia.org/simplewiki/ . Check that licence before sharing weights or text built from it.
