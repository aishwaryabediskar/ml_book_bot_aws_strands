# ML Book Chatbot (RAG with the AWS Strands SDK)

A chatbot that answers questions about a Machine Learning book, using **only the book's content** and showing **which pages** each answer came from.

It runs **entirely on your own computer** using local models in Ollama, so there are no API costs and the book never leaves your machine.

```
You: What is meant by supervised learning?
Bot:
Tool #1: search_book
  (searched pages: 16, 17, 22)
Supervised learning is a type of machine learning where the training data
includes both the inputs and the desired outputs, known as labels...
```

---

## How it works

The project uses **RAG (Retrieval-Augmented Generation)**: first find the relevant pages, then let the AI write an answer from them.

```
 ONE TIME  (build_index.py)
 ┌─────────────┐   ┌──────────┐   ┌──────────────────┐   ┌─────────────────┐
 │ ml_book.pdf │ → │  Chunk   │ → │      Embed       │ → │ book_index.json │
 │  279 pages  │   │ 888 parts│   │ nomic-embed-text │   │ text + vectors  │
 └─────────────┘   └──────────┘   └──────────────────┘   └────────┬────────┘
                                                                  │ read by
 EVERY QUESTION  (chatbot.py)                                     ▼
 ┌───────────────┐   ┌──────────────────┐    query     ┌─────────────────┐
 │ Your question │ → │  Strands agent   │ ───────────► │   search_book   │
 └───────────────┘   │ (llama3.1 brain) │ ◄─────────── │ embed + match   │
                     └────────┬─────────┘ top 4 chunks └─────────────────┘
                              ▼
                   Answer with page numbers
```

### Part 1: Prepare the book (run once)

1. **Read:** `pypdf` extracts the text from each page.
2. **Chunk:** Each page is cut into 800-character pieces with a 150-character overlap, and every piece remembers its page number.
3. **Embed:** `nomic-embed-text` turns each chunk into 768 numbers that capture its meaning.
4. **Save:** All chunks and their vectors are written to `book_index.json`.

### Part 2: Answer a question (every time)

1. Strands sends your question, the system prompt and the `search_book` tool description to `llama3.1`.
2. The model decides to call `search_book`.
3. The tool embeds the query, compares it with all 888 vectors, and returns the 4 closest passages.
4. Strands gives those passages back to the model.
5. The model writes the answer using only those passages.

Strands runs this **agent loop** for you: call the model, run the tool, call the model again, until the answer is ready.

---

## Tech stack

| Part | Tool | Role |
|------|------|------|
| Agent framework | [AWS Strands Agents SDK](https://strandsagents.com) | Runs the loop, connects the model to tools, keeps chat history |
| Chat model | `llama3.1` via Ollama | Understands questions, decides when to search, writes answers |
| Embedding model | `nomic-embed-text` via Ollama | Converts text into meaning vectors |
| PDF reader | `pypdf` | Extracts text from the book |
| Vector search | `numpy` + a JSON file | Stores vectors and finds the closest matches |

---

## Project structure

```
ml-book-bot/
├── ml_book.pdf           # your book (not included)
├── read_pdf.py           # check the PDF text can be read
├── chunk.py              # split the book into chunks (used by build_index.py)
├── embed_test.py         # see what an embedding looks like
├── build_index.py        # embed all chunks and save to book_index.json
├── search_test.py        # test the search without the AI
├── chatbot.py            # the Strands chatbot
├── book_index.json       # created by build_index.py
└── README.md
```

---

## Setup

### Prerequisites

- **Python 3.10+**
- **Ollama**, kept up to date (<https://ollama.com/download>), with these models:

```powershell
ollama pull llama3.1
ollama pull nomic-embed-text
```

### Install

```powershell
cd ml-book-bot
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install "strands-agents[ollama]" pypdf ollama numpy fonttools
```

If Windows says "running scripts is disabled", run this first:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`

Put your book in the folder and name it **`ml_book.pdf`**.

---

## Usage

Make sure Ollama is running, then:

```powershell
# 1. (Optional) Learning steps
python read_pdf.py      # should print 279 pages and readable text
python chunk.py         # should print ~888 chunks
python embed_test.py    # should print a vector of length 768

# 2. Build the index (once, takes a few minutes)
python build_index.py         # creates book_index.json

# 3. Test the search
python search_test.py         # should show passages from pages 16-18 and 241

# 4. Chat
python chatbot.py
```

### Example questions

- `What is overfitting and how can I fix it?`
- `Explain gradient descent in simple words`
- `Give me an example of that` (a follow-up; the bot remembers the conversation)
- `Who won the 2022 World Cup?` (it should say this isn't in the book)

Type `exit` to quit.

---

## Configuration

Settings at the top of `chatbot.py`:

| Setting | Default | Notes |
|---------|---------|-------|
| `CHAT_MODEL` | `llama3.1` | Must support tool calling. `qwen2.5:7b` is a good alternative |
| `EMBED_MODEL` | `nomic-embed-text` | If you change it, rebuild the index |
| `TOP_K` | `4` | Passages fetched per search |

Settings in `chunk.py` (rebuild the index after changing either):

| Setting | Default |
|---------|---------|
| `CHUNK_SIZE` | `800` characters |
| `OVERLAP` | `150` characters |

