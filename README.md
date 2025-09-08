# rag-swift-docs

📚 A Retrieval-Augmented Generation (RAG) system built with [LangChain](https://www.langchain.com/)  
for working with the official [Swift documentation](https://docs.swift.org/swift-book/documentation/the-swift-programming-language/).

This project creates a vector store from the **Swift Language Guide** and allows you to perform semantic search and answer questions using an LLM.

---

## 🚀 Features
- Indexes the official Swift Language Guide.
- Uses **OpenAI embeddings** (`text-embedding-3-large`) for text representation.
- Vector store powered by **Chroma**.
- **Dual query modes**:
  - **LangChain** simple vector search with similarity scores
  - **LlamaIndex RAG pipeline** for synthesized answers with source citations
- Support for multiple LLM providers (OpenAI GPT-4, Ollama local models).
- Utilities for chunk validation, vector store creation, and query testing.

---

## 📂 Project Structure

```
rag-swift-docs/
├── create_context_store.py      # build the vector store
├── test_query_store.py          # test search in the vector store
├── validation.py                # validate token size of chunks
├── context_data/
│   ├── language_guide_chapters.json  # description of the root Swift docs page
│   └── language_guide_topics.json    # pre-chunked data from the Swift Language Guide
├── .env                         # environment variables (e.g. OPENAI_API_KEY)
├── .gitignore
└── .python-version
```

---

## ⚙️ Installation

```bash
# Clone repository
git clone https://github.com/genry86/rag-swift-docs.git
cd rag-swift-docs

# Create virtual environment (pyenv, venv or poetry)
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

Create a `.env` file with your OpenAI API key:

```bash
OPENAI_API_KEY=sk-xxxxx
```

### Additional Dependencies for LlamaIndex
The project now includes LlamaIndex integration with the following packages:
- `llama-index-core`
- `llama-index-embeddings-openai`
- `llama-index-vector-stores-chroma` 
- `llama-index-llms-openai`
- `llama-index-llms-ollama` (for local model support)

### Local LLM Setup (Optional)
To use Ollama for local LLM inference:

```bash
# Install Ollama (macOS/Linux)
curl -fsSL https://ollama.ai/install.sh | sh

# Pull a model (example)
ollama pull gpt-oss:120b
```

---

## 🏗️ Build the Vector Store

```bash
python create_context_store.py
```

This script processes the data from `context_data/language_guide_topics.json`  
and stores the embeddings in **Chroma**.

---

## 🔎 Query the Store

The `test_query_store.py` script supports two query modes:

### 1. LlamaIndex RAG Mode (Default)
Returns synthesized answers with source citations using LLM:

```bash
python test_query_store.py
```

Example LlamaIndex output:
```
================================================================================
LlamaIndex answer (provider=ollama, top_k=5)
--------------------------------------------------------------------------------
Swift concurrency is a comprehensive system for writing asynchronous and parallel code. It includes several key components:

**Asynchronous Functions**: Functions marked with `async` that can be suspended during execution, allowing other code to run while waiting for operations to complete.

**Actors**: Reference types that provide safe access to their mutable state from concurrent code, ensuring data isolation and preventing data races.

**Structured Concurrency**: Using `async let` and task groups to create child tasks with automatic cleanup and cancellation propagation.

**Unstructured Concurrency**: Creating independent tasks using `Task.init` for fire-and-forget operations.

**Cooperative Cancellation**: A model where tasks check for cancellation and respond appropriately at designated points.

Sources:
01. Defining and Calling Asynchronous Functions  |  score=0.7234
    id: 33aee412-b979-5440-8243-afab44479531
02. Actors  |  score=0.7891
    id: 5c84ead0-9f47-53a3-b6d2-7cbee1805d2f
03. Unstructured Concurrency  |  score=0.8234
    id: 464e8f76-b2fe-5486-9c8c-d7d756002fe5
================================================================================
```

### 2. Simple Vector Search Mode
To use simple similarity search instead, modify the `llamaindex = False` in the script:

Example vector search output:
```
01. Isolation  —  [Concurrency]  |  score=0.8963
    id: 623894bc-e75f-5361-b781-fd0b867162f8
    Isolation The previous sections discuss approaches for splitting up concurrent work...

02. Unstructured Concurrency  —  [Concurrency]  |  score=0.9333
    id: 464e8f76-b2fe-5486-9c8c-d7d756002fe5
    Unstructured Concurrency In addition to the structured approaches to concurrency...
```

### Configuration Options
Edit the `main()` function in `test_query_store.py` to customize:
- `llm_provider`: Choose between `"openai"` (GPT-4) or `"ollama"` (local models)
- `llamaindex`: Set to `True` for synthesized answers, `False` for vector search
- `result_number`: Number of top results to retrieve (default: 5)

---

## ✅ Validate Chunks

Before building the store you can validate that text chunks do not exceed the token limits:

```bash
python validation.py
```

---

## 📌 Roadmap
- Extend support for other parts of the Swift documentation.
- Add a web UI for exploration and search.
- Integrate with IDEs as a Swift knowledge assistant.
- Support alternative embedding models.
- Add conversation memory for multi-turn Q&A sessions.
- Implement query refinement and follow-up question suggestions.

---

## 📎 Repository

👉 [github.com/genry86/rag-swift-docs](https://github.com/genry86/rag-swift-docs)
