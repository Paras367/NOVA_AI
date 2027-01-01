# NOVA AI

### A Small Language Model. Built From Scratch. Trained on CPU.

**NOVA AI** is an experimental, ultra-small language model built and trained entirely from scratch on a modest dual-core laptop CPU with approximately 8 GB of RAM.

It includes a terminal-based conversational interface, a local web interface, an offline knowledge system, local memory, and supporting development tools.

Built in India, with curiosity, persistence, Python, and chai.

**Created and developed by Paras Dhiman (CyberVex).**

---

## Why NOVA Exists

You shouldn't need expensive GPUs, massive computing infrastructure, or enterprise-level resources to start learning how artificial intelligence works.

NOVA started with a simple idea: explore how much can be built with limited hardware and a willingness to understand the technology from the ground up.

Rather than relying on an existing pretrained language model, NOVA was developed as an independent learning and experimentation project, covering the fundamental components of language-model development.

It is not intended to compete with large commercial AI systems. Its purpose is to make AI development more approachable, transparent, and accessible to students, developers, and enthusiasts.

**If NOVA inspires even one person to start building their own AI instead of only using existing models, it has achieved something meaningful.**

---

## What It Is, Honestly

NOVA is a small GPT-style language model with its own tokenizer, neural-network architecture, training pipeline, and conversational system.

### Model Architecture

| Component | Specification |
|---|---|
| Architecture | Custom GPT-style Transformer |
| Parameters | Approximately 2.6 million |
| Transformer layers | 4 |
| Attention heads | 4 |
| Embedding dimensions | 192 |
| Context length | 192 tokens |
| Tokenizer | Custom BPE |
| Vocabulary | 4,000 tokens |
| Initial weights | Randomly initialized |
| Pretrained model dependency | None |
| Training hardware | Dual-core CPU |
| System memory | Approximately 8 GB RAM |

NOVA begins with randomly initialized weights rather than adapting an existing pretrained model.

### Training Process

The model follows a two-stage training process:

1. **Pretraining:** Trained on Simple English Wikipedia text.
2. **Fine-tuning:** Further trained on conversational examples, definitions, and short stories.

The project includes its own tokenizer, dataset preparation scripts, training loops, evaluation tools, and model implementation.

### Current Capabilities

**What NOVA is good at:**
- Basic greetings and conversational exchanges.
- Recognizing and remembering a user's name within a conversation.
- Generating simple story patterns.
- Basic conversational responses.

**Current limitations:**
- Reliable factual knowledge.
- Complex reasoning and problem-solving.
- Programming and code generation.
- Advanced mathematical reasoning.

NOVA uses additional local systems to support some of these limitations:

- Factual information can be retrieved through an offline encyclopedia.
- Mathematical expressions are handled through a calculation system.
- Responses can provide information about their sources.

These capabilities should not be confused with knowledge or reasoning learned directly by the language model.

---

## Core Features

### 1. CPU-First AI Development

Developed and trained without requiring dedicated GPU infrastructure.

### 2. Custom Neural Network

An independently implemented GPT-style Transformer with custom tokenization, attention, embeddings, and training components.

### 3. Terminal Chat

A command-line conversational interface for interacting with NOVA.

### 4. Local Web Interface

A browser-based interface accessible through a locally hosted server.

### 5. Offline Knowledge System

An offline encyclopedia index that allows NOVA's surrounding application to retrieve factual information without depending on an external AI service.

### 6. Local Memory

A teaching mechanism that allows users to save custom question-and-answer information locally.

### 7. Optional Online Integrations

Optional Cohere integration and web study functionality for additional capabilities.

Both are disabled by default.

### 8. Development and Evaluation Tools

Includes scripts for training, preparing datasets, building knowledge indexes, diagnosing the model, benchmarking, and evaluating performance.

---

## Why It Can Benefit Others

NOVA is not just an attempt to create another chatbot. It is also a practical example of how AI systems are assembled.

| Audience | Potential benefit |
|---|---|
| Students | Learn the fundamentals of language models and neural networks. |
| Beginners | Understand tokenization, attention, and Transformer architecture. |
| Developers | Explore and modify a complete small-model codebase. |
| AI enthusiasts | Experiment with training and fine-tuning. |
| Low-resource users | Explore AI development without dedicated GPU hardware. |
| Open-source contributors | Improve architecture, training, evaluation, and inference. |

The project encourages experimentation and demonstrates that learning to build AI does not have to begin with expensive hardware.

---

## Installation

### Requirements

- Windows (PowerShell instructions provided below).
- Python installed.
- Approximately 8 GB system RAM recommended for the original development configuration.
- Internet connection for installing dependencies and obtaining the training corpus.
- CPU capable of running Python and PyTorch operations.

### Setup (Windows PowerShell)

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

---

## Train Your Own NOVA Model

Model checkpoints and training datasets are not included in this repository.

The following commands prepare and train the model from scratch.

### Step 1: Obtain the Training Corpus

```powershell
python tools\get_corpus.py --limit-mb 100
```

The script asks for confirmation before downloading. Expect approximately 300–400 MB of downloaded data.

### Step 2: Prepare Training Data

```powershell
python tools\prepare_v2.py
```

### Step 3: Pretrain the Model

```powershell
python training\pretrain_v2.py --hours 8
```

To continue an existing training session:

```powershell
python training\pretrain_v2.py --hours 8 --resume
```

### Step 4: Prepare Conversational Data

```powershell
python tools\prepare_chat_v2.py
```

### Step 5: Fine-Tune the Model

```powershell
python training\finetune_v2.py
```

### Step 6: Build the Offline Knowledge Index

```powershell
python tools\build_index.py
```

The BPE tokenizer is already included:

```text
tokenizer\bpe_4000.json
```

Training duration and performance depend on your CPU, available memory, and system configuration.

Keep your laptop plugged in during longer training sessions.

---

## Running NOVA

### Terminal Interface

```powershell
python main.py
```

Once started, try:

```text
what can you do
```

### Local Web Interface

```powershell
python nova_web.py
```

Open the following address in your browser:

```text
http://127.0.0.1:8000
```

The web interface runs locally on your machine.

---

## Memory and External Integrations

### Local Teaching

NOVA supports a teaching command:

```text
/teach question = answer
```

Information is saved in the local `memory\` directory.

This memory is not used for model training.

### Optional Cohere Integration

Create a `.env` file in the project root:

```env
COHERE_API_KEY=your_api_key_here
```

Then enable the integration inside NOVA:

```text
cohere on
```

When enabled, your message and related notes are sent to Cohere. Consider the privacy implications before using this integration.

### Optional Web Study

Enable online study using:

```text
online on
```

The topic you request is sent for online research.

Without these integrations, NOVA's core local functionality can operate offline, provided its required model files, data, and dependencies are available.

---

## Testing and Evaluation

Run the unit tests:

```powershell
python -m unittest tests.test_engine tests.test_model_v2 tests.test_tokenizer -v
```

Run the model evaluation:

```powershell
python tests\evaluate_v2.py
```

These tools help assess the implementation, tokenizer, model behaviour, and evaluation performance.

---

## Project Structure

```text
NOVA_AI/
│
├── chat/               # Conversational system and integrations
├── config/             # Model and application configurations
├── model/              # Transformer architecture and components
├── tokenizer/          # Custom BPE and byte tokenizers
├── training/           # Pretraining and fine-tuning pipelines
├── tests/              # Unit tests and evaluation
├── tools/              # Preparation, diagnostics and utilities
├── ui/                 # Local web interface
├── utils/              # Shared utilities
│
├── main.py             # Terminal chat entry point
├── nova_web.py         # Local web interface entry point
├── requirements.txt    # Python dependencies
└── README.md
```

Model checkpoints, datasets, generated indexes, local memory, and other runtime files are intentionally excluded from the repository.

---

## Older Experiments

The project also preserves earlier development experiments:

- `model\transformer.py`
- `train_writer.py`
- `main.py --old`

These represent the initial byte-level model experiments and are retained for educational and development reference.

---

## Data and Licensing

The training corpus and offline encyclopedia are based on Simple English Wikipedia.

Source:

https://dumps.wikimedia.org/simplewiki/

**Dataset licence:** Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0).

Review the original licensing terms and attribution requirements before redistributing training data, model weights, or derived materials.

Third-party dependencies and optional integrations remain subject to their respective licences and terms.

---

## Development Philosophy

NOVA is built around a few simple principles:

- Learn by building, not just by using.
- Understand the architecture instead of treating AI as a black box.
- Experiment within available hardware limitations.
- Be transparent about capabilities and limitations.
- Make AI development more approachable for others.
- Improve through testing, iteration, and community contributions.

---

## Creator

**Paras Dhiman (CyberVex)**

Student Developer | AI & Software Development | Cybersecurity Enthusiast

NOVA AI is an independently developed experimental project created to explore neural networks, language modelling, and accessible AI development using limited computing resources.

GitHub: https://github.com/Paras367

---

## Final Note

NOVA is small. Its capabilities are limited. Its development is experimental.

But it represents something important: the willingness to understand how artificial intelligence works by building it from the ground up.

**You don't need a supercomputer to start building AI. You need to understand what you're building.**

---

*Built by Paras Dhiman (CyberVex), in India, with Python, persistence, and chai.*
