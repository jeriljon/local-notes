# Local Notes AI

Ask questions about your own notes and get answers with sources, using AI models that run entirely on your own computer.

This is a hands-on learning project for Python and AI engineering. 
It builds a small **Retrieval-Augmented Generation (RAG)** app from scratch, with no framework, so every step is visible. 
It runs on macOS and Windows 11. After the one-time model download, it needs no internet connection.

## How it works     

```mermaid
flowchart LR
    subgraph Indexing
        A[Notes: .txt and .md] --> B[Split into chunks]
        B --> C[Embed each chunk]
        C --> D[(index.json)]
    end
    subgraph Asking
        Q[Your question] --> E[Embed question]
        E --> F[Find closest chunks]
        D --> F
        F --> G[Prompt with chunks]
        G --> H[Answer with sources]
    end
```

| Part | Tool |
| :--- | :--- |
| Language | Python 3.10+ |
| Runs the models | [Ollama](https://ollama.com/download) |
| Turns text into vectors | `nomic-embed-text` |
| Writes the answer | `llama3.2:3b` |

## Contents

1. [Check your hardware](#1-check-your-hardware)
2. [Set up your machine](#2-set-up-your-machine)
3. [Add sample notes](#3-add-sample-notes)
4. [Build version 1](#4-build-version-1)
5. [Understand the code](#5-understand-the-code)
6. [Build version 2](#6-build-version-2)
7. [Work across two machines](#7-work-across-two-machines)
8. [Troubleshooting](#8-troubleshooting)
9. [Roadmap](#9-roadmap)

---

## 1. Check your hardware

| | Minimum | Recommended |
| :--- | :--- | :--- |
| RAM | 8 GB | 16 GB or more |
| Free disk space | 5 GB | 10 GB or more |
| Processor | Modern 4-core CPU | Apple Silicon, or an NVIDIA GPU with 4 GB+ VRAM |

It also works on a CPU alone, only slower. Intel Macs always run on the CPU.

- **macOS** (Sonoma 14 or newer): Apple menu > **About This Mac** for chip and memory. **System Settings > General > Storage** for disk space.
- **Windows 11:** `Ctrl + Shift + Esc` > **Performance** for memory and GPU. **File Explorer > This PC** for disk space.

> [!TIP]
> With 8 GB of RAM, close heavy browser tabs first. If it still struggles, run `ollama pull llama3.2:1b` and set `CHAT_MODEL = "llama3.2:1b"` in the code.

---

## 2. Set up your machine

### Install the tools

1. **Python 3.10 or newer**, from [python.org/downloads](https://www.python.org/downloads/). On Windows, tick **Add python.exe to PATH** in the installer.
2. **Git**, from [git-scm.com/downloads](https://git-scm.com/downloads).
3. **Ollama**, from [ollama.com/download](https://ollama.com/download).
   - macOS: open the `.dmg`, drag Ollama to **Applications**, then open it. A llama icon appears in the menu bar.
   - Windows: run `OllamaSetup.exe`. Ollama then runs in the system tray.

### Download the models

In Terminal (macOS) or PowerShell (Windows):

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

### Create the project

**macOS**

```bash
mkdir -p ~/projects
cd ~/projects
git clone https://github.com/jeriljon/local-notes.git
cd local-notes
mkdir -p notes

python3 -m venv .venv
source .venv/bin/activate
pip install ollama
```

**Windows (PowerShell)**

```powershell
mkdir C:\projects -Force
cd C:\projects
git clone https://github.com/jeriljon/local-notes.git
cd local-notes
mkdir notes -Force

python -m venv .venv
.venv\Scripts\Activate.ps1
pip install ollama
```

If PowerShell blocks the activation script, run this once and then activate again:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

In Command Prompt, activate with `.venv\Scripts\activate.bat` instead.

Your prompt now starts with `(.venv)`. Activate the environment again each time you open a new terminal.

### Update `.gitignore` before you add notes

> [!IMPORTANT]
> The app runs offline, but anything you push to a public repository is visible to everyone. `index.json` contains the full text of your notes, not only vectors. These lines keep both the index and your personal notes out of Git, and let only the three sample notes through.

The repository already has a `.gitignore` for Python, which covers `.venv/` and `__pycache__/`. Add these lines to the end of it:

```gitignore
# Local Notes AI
.DS_Store
index.json

# Ignore all notes except the samples
notes/*
!notes/python_basics.txt
!notes/ai_goals.txt
!notes/rag_notes.md
```

---

## 3. Add sample notes

The finished project looks like this:

```text
local-notes/
├── .gitignore
├── .venv/                  # Python packages, one per machine
├── notes/
│   ├── python_basics.txt
│   ├── ai_goals.txt
│   └── rag_notes.md
├── chat_v1.py              # Version 1
├── chat.py                 # Version 2
├── index.json              # Created by chat.py
├── LICENSE
└── README.md
```

Create these three files.

**`notes/python_basics.txt`**

```text
Virtual environments isolate project packages so dependencies do not conflict across projects.
List comprehensions provide a concise, readable way to transform lists in Python.
The pathlib module handles file paths cleanly across both macOS and Windows operating systems.
```

**`notes/ai_goals.txt`**

```text
My main goal is to become an AI engineer by building real projects every week.
RAG stands for Retrieval-Augmented Generation, which connects LLMs to private local data.
```

**`notes/rag_notes.md`**

```markdown
# RAG Architecture Notes
Embeddings convert human text into dense numerical vectors that capture semantic meaning.
Cosine similarity measures the angle between two vectors to find the most relevant notes.
Persisting embeddings to a JSON file avoids recomputing vectors every time the app starts.
```

---

## 4. Build version 1

Version 1 is the whole RAG pipeline in one short file. It reads `.txt` files only. Type it out rather than pasting it, because that is where most of the learning happens.

**`chat_v1.py`**

```python
import math
from pathlib import Path

import ollama

# 1. CONFIGURATION
NOTES_FOLDER = Path("notes")
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2:3b"


# 2. LOAD AND CHUNK FILES
def load_notes(folder: Path) -> list[dict]:
    chunks = []
    for file_path in sorted(folder.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8")
        # Each non-empty line becomes one searchable chunk
        for line in text.splitlines():
            clean_line = line.strip()
            if clean_line:
                chunks.append({"source": file_path.name, "text": clean_line})
    return chunks


# 3. CREATE EMBEDDINGS
def embed(text: str, task: str) -> list[float]:
    # nomic-embed-text expects a task prefix: search_document or search_query
    response = ollama.embed(model=EMBED_MODEL, input=f"{task}: {text}")
    return list(response["embeddings"][0])


def build_index(chunks: list[dict]) -> list[dict]:
    print("Indexing your notes locally...")
    for chunk in chunks:
        chunk["vector"] = embed(chunk["text"], "search_document")
    return chunks


# 4. COMPARE VECTORS
def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    mag_a = math.sqrt(sum(a * a for a in vec_a))
    mag_b = math.sqrt(sum(b * b for b in vec_b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot_product / (mag_a * mag_b)


# 5. RETRIEVE THE BEST MATCHES
def find_best_matches(question: str, index: list[dict], top_k: int = 2) -> list[dict]:
    q_vector = embed(question, "search_query")

    scored_chunks = []
    for item in index:
        score = cosine_similarity(q_vector, item["vector"])
        scored_chunks.append((score, item))

    # Highest score first, then keep the top_k items
    scored_chunks.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored_chunks[:top_k]]


# 6. GENERATE THE ANSWER
def ask_ai(question: str, matches: list[dict]) -> str:
    context = "\n".join(f"- [{m['source']}] {m['text']}" for m in matches)

    prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't have that in my notes."

Context:
{context}

Question: {question}
"""
    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"]


# 7. MAIN PROGRAM
if __name__ == "__main__":
    indexed_notes = build_index(load_notes(NOTES_FOLDER))
    print(f"Ready! Loaded {len(indexed_notes)} lines. Type 'quit' to exit.\n")

    while True:
        user_question = input("Ask your notes: ").strip()
        if user_question.lower() in {"quit", "exit"}:
            break
        if not user_question:
            continue

        top_notes = find_best_matches(user_question, indexed_notes)
        answer = ask_ai(user_question, top_notes)
        print(f"\nAI: {answer}\n")
```

Run it from the project folder:

```bash
python chat_v1.py
```

It should report `Loaded 5 lines`. Then try these questions, and guess the result before you press Enter:

| Question | What it tests |
| :--- | :--- |
| `What does RAG stand for?` | A direct match |
| `How do I keep packages separate?` | A match on meaning, with different words |
| `What is the capital of France?` | Not in the notes, so it should decline |

---

## 5. Understand the code

### Paths and encoding

- `Path("notes")` works on both systems. Windows writes `notes\file.txt` and macOS writes `notes/file.txt`, and `pathlib` handles the difference.
- `encoding="utf-8"` matters on Windows, where older Python versions default to a legacy encoding that can garble or fail on special characters.

### Data structures

- **List of dictionaries:** each chunk is a dictionary such as `{"source": "ai_goals.txt", "text": "...", "vector": [...]}`.
- **Tuple:** `(score, item)` pairs a score with its chunk without changing the chunk.
- **Set:** `{"quit", "exit"}` is a clean way to test whether a value is one of several options.

### Embeddings and task prefixes

An embedding is a list of numbers that represents the meaning of a text. Texts with similar meaning get similar numbers.

`nomic-embed-text` was trained with a label at the start of each text: `search_document:` for stored notes and `search_query:` for questions. Without the labels the code still runs, but the matches can be worse, and nothing warns you.

### Cosine similarity

- `zip(vec_a, vec_b)` pairs up the numbers at the same position in each vector.
- `sum(a * b for a, b in zip(vec_a, vec_b))` is the dot product. The generator expression avoids building a temporary list.
- The result ranges from -1 to 1, and higher means closer in meaning. Real text embeddings rarely score near 0 even when unrelated, so compare scores with each other rather than reading one as a percentage.

### Sorting and slicing

- `key=lambda pair: pair[0]` sorts by the first item of each tuple, the score.
- `scored_chunks[:top_k]` keeps only the best matches, so the prompt stays short and relevant.

### Grounded prompting

"Answer the question using ONLY the context below" makes the model much more likely to stick to your notes. It is a strong hint, not a guarantee: small models still make things up sometimes. That is why version 2 shows the retrieved sources.

---

## 6. Build version 2

Start this once you can explain version 1 in your own words. It adds:

1. **Markdown support.** Reads `.md` as well as `.txt`, and skips Markdown heading lines.
2. **A saved index.** Stores embeddings in `index.json` and rebuilds when you add, edit, rename or delete a note, or change the embedding model.
3. **Sources and scores.** Shows the file, line number and similarity score behind every answer.
4. **Commands.** `reindex`, `sources` and `quit`.

<details>
<summary><strong>Show <code>chat.py</code></strong></summary>

```python
import json
import math
from pathlib import Path

import ollama

# 1. CONFIGURATION
NOTES_FOLDER = Path("notes")
INDEX_FILE = Path("index.json")
SUPPORTED_EXTENSIONS = {".txt", ".md"}
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2:3b"


# 2. LOAD AND CHUNK FILES
def list_note_files(folder: Path) -> list[Path]:
    # Sorted so the order is the same on macOS and Windows
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def load_notes(folder: Path) -> list[dict]:
    chunks = []
    for file_path in list_note_files(folder):
        is_markdown = file_path.suffix.lower() == ".md"
        text = file_path.read_text(encoding="utf-8")
        for line_num, line in enumerate(text.splitlines(), start=1):
            clean_line = line.strip()
            if not clean_line:
                continue
            if is_markdown and clean_line.startswith("#"):
                continue  # Skip Markdown headings
            chunks.append(
                {"source": file_path.name, "line": line_num, "text": clean_line}
            )
    return chunks


# 3. CREATE EMBEDDINGS
def embed(text: str, task: str) -> list[float]:
    # nomic-embed-text expects a task prefix: search_document or search_query
    response = ollama.embed(model=EMBED_MODEL, input=f"{task}: {text}")
    return list(response["embeddings"][0])


def build_index(chunks: list[dict]) -> list[dict]:
    print(f"Indexing {len(chunks)} chunks locally with {EMBED_MODEL}...")
    for chunk in chunks:
        chunk["vector"] = embed(chunk["text"], "search_document")
    return chunks


# 4. SAVE AND REUSE THE INDEX
def get_signature(folder: Path) -> dict:
    # Changes when a note is added, edited, renamed or deleted,
    # or when the embedding model changes
    files = {path.name: path.stat().st_mtime_ns for path in list_note_files(folder)}
    return {"model": EMBED_MODEL, "files": files}


def get_or_build_index(
    folder: Path, index_file: Path, force_rebuild: bool = False
) -> list[dict]:
    signature = get_signature(folder)

    if index_file.exists() and not force_rebuild:
        saved = json.loads(index_file.read_text(encoding="utf-8"))
        if saved["signature"] == signature:
            print(f"Loaded saved embeddings from {index_file.name}.")
            return saved["chunks"]

    chunks = build_index(load_notes(folder))
    data = {"signature": signature, "chunks": chunks}
    index_file.write_text(json.dumps(data), encoding="utf-8")
    print(f"Saved {len(chunks)} embeddings to {index_file.name}.")
    return chunks


# 5. COMPARE VECTORS
def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    mag_a = math.sqrt(sum(a * a for a in vec_a))
    mag_b = math.sqrt(sum(b * b for b in vec_b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot_product / (mag_a * mag_b)


# 6. RETRIEVE THE BEST MATCHES WITH SCORES
def find_best_matches(
    question: str, index: list[dict], top_k: int = 3
) -> list[tuple[float, dict]]:
    q_vector = embed(question, "search_query")

    scored_chunks = []
    for item in index:
        score = cosine_similarity(q_vector, item["vector"])
        scored_chunks.append((score, item))

    scored_chunks.sort(key=lambda pair: pair[0], reverse=True)
    return scored_chunks[:top_k]


# 7. GENERATE THE ANSWER WITH CITATIONS
def ask_ai(question: str, matches: list[tuple[float, dict]]) -> str:
    context = "\n".join(
        f"- [{item['source']}] (line {item['line']}): {item['text']}"
        for _, item in matches
    )

    prompt = f"""Answer the question using ONLY the context below.
Cite the source filename in brackets like [filename.txt] when stating facts.
If the answer is not in the context, say "I don't have that in my notes."

Context:
{context}

Question: {question}
"""
    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"]


# 8. MAIN PROGRAM
if __name__ == "__main__":
    NOTES_FOLDER.mkdir(exist_ok=True)
    indexed_notes = get_or_build_index(NOTES_FOLDER, INDEX_FILE)

    print(f"\nReady! {len(indexed_notes)} chunks indexed.")
    print("Commands: 'reindex' | 'sources' | 'quit'\n")

    while True:
        user_question = input("Ask your notes: ").strip()
        command = user_question.lower()

        if command in {"quit", "exit"}:
            break
        if not user_question:
            continue
        if command == "reindex":
            indexed_notes = get_or_build_index(
                NOTES_FOLDER, INDEX_FILE, force_rebuild=True
            )
            print()
            continue
        if not indexed_notes:
            print("No notes found. Add .txt or .md files to notes/, then type 'reindex'.\n")
            continue
        if command == "sources":
            unique_files = sorted({item["source"] for item in indexed_notes})
            print("Indexed files:", ", ".join(unique_files), "\n")
            continue

        matches = find_best_matches(user_question, indexed_notes)

        print("\n--- Retrieved sources ---")
        for score, item in matches:
            print(f"[{score:.2f}] {item['source']} (line {item['line']}): {item['text']}")

        answer = ask_ai(user_question, matches)
        print(f"\nAI: {answer}\n")
```

</details>

Run it:

```bash
python chat.py
```

The first run should index 8 chunks. Quit and run it again: it should load the saved embeddings instead. Then edit a note, restart, and watch it rebuild.

If you edit a note while the app is running, type `reindex` to pick up the change.

---

## 7. Work across two machines

- **Move code with Git.** Commit and push on one machine, then pull on the other.
- **Never copy `.venv/`.** It contains files specific to one operating system. Create it separately on each machine.
- **Let each machine build its own `index.json`.** File timestamps differ between machines, so a copied index is rebuilt anyway.
- **Move personal notes another way.** The `.gitignore` above keeps them out of Git, so use a USB drive or a private synced folder.

---

## 8. Troubleshooting

| Problem | Fix |
| :--- | :--- |
| `Failed to connect to Ollama` | Open the Ollama app, then try again. |
| `model ... not found` | Run the two `ollama pull` commands in [step 2](#2-set-up-your-machine). `ollama list` shows what is installed. |
| `No module named 'ollama'` | Activate the virtual environment, then run `pip install ollama`. |
| Loads 0 lines or chunks | Run the script from the project folder, and check that `notes/` contains your files. |
| `python` not found on macOS | Use `python3`, or activate the virtual environment first. |
| `KeyError` or `JSONDecodeError` at startup | Delete `index.json` and run `chat.py` again. |

---

## 9. Roadmap

- [ ] Version 1 runs, and I can explain each function
- [ ] Version 2 runs on macOS and Windows
- [ ] **Test set:** write 10 questions with the note that should be found for each, and count how often it is. Do this first, so you can tell whether the next changes help.
- [ ] **Better chunking:** group lines into overlapping chunks (for example 400 characters with a 50-character overlap) and keep the heading with its text
- [ ] **Minimum score:** ignore weak matches. Choose the cutoff from the scores in your test set, not from a tutorial.
- [ ] **Streaming:** pass `stream=True` to `ollama.chat()` and print the answer as it is generated
