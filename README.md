# rag-swift-docs

📚 A Retrieval-Augmented Generation (RAG) system built with [LangChain](https://www.langchain.com/)  
for working with the official [Swift documentation](https://docs.swift.org/swift-book/documentation/the-swift-programming-language/).

This project creates a vector store from the **Swift Language Guide** and allows you to perform semantic search and answer questions using an LLM.

---

## 🚀 Features
- Indexes the official Swift Language Guide.
- Uses **OpenAI embeddings** (`text-embedding-3-large`) for text representation.
- Vector store powered by **Chroma**.
- **LangChain RAG pipeline** for query answering.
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

---

## 🏗️ Build the Vector Store

```bash
python create_context_store.py
```

This script processes the data from `context_data/language_guide_topics.json`  
and stores the embeddings in **Chroma**.

---

## 🔎 Query the Store

```bash
python test_query_store.py
```

Example output:

```
/Users/genry/.pyenv/versions/3.11.12/bin/python /Users/genry/Lang/rag-swift-docs/test_query_store.py 
01. Isolation  —  [Concurrency]  |  score=0.8963
    id: 623894bc-e75f-5361-b781-fd0b867162f8
    Isolation The previous sections discuss approaches for splitting up concurrent work. That work can involve changing shared data, such as an app’s UI. If different parts of your…

02. Unstructured Concurrency  —  [Concurrency]  |  score=0.9333
    id: 464e8f76-b2fe-5486-9c8c-d7d756002fe5
    Unstructured Concurrency In addition to the structured approaches to concurrency described in the previous sections, Swift also supports unstructured concurrency. Unlike tasks…

03. Actors  —  [Concurrency]  |  score=0.9507
    id: 5c84ead0-9f47-53a3-b6d2-7cbee1805d2f
    Actors Swift provides the main actor for you — you can also define your own actors. Actors let you safely share information between concurrent code. Like classes, actors are…

04. Defining and Calling Asynchronous Functions  —  [Concurrency]  |  score=0.9727
    id: 33aee412-b979-5440-8243-afab44479531
    Defining and Calling Asynchronous Functions An or is a special kind of function or method that can be suspended while it’s partway through execution. This is in contrast to…

05. Task Cancellation  —  [Concurrency]  |  score=1.0507
    id: 0413b225-652f-51ca-9aaf-ff8d114b1ca5
    Task Cancellation Swift concurrency uses a cooperative cancellation model. Each task checks whether it has been canceled at the appropriate points in its execution, and responds…

06. Characteristics of Memory Access  —  [Memory Safety]  |  score=1.0556
    id: 7ccf67b5-c1a4-53ef-a8ec-bd6e56a98c70
    Characteristics of Memory Access There are three characteristics of memory access to consider in the context of conflicting access: whether the access is a read or a write, the…

07. Understanding Conflicting Access to Memory  —  [Memory Safety]  |  score=1.0739
    id: 3f52ff40-0988-54e0-8d61-324673a3955c
    Understanding Conflicting Access to Memory Access to memory happens in your code when you do things like set the value of a variable or pass an argument to a function. For…
```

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

---

## 📎 Repository

👉 [github.com/genry86/rag-swift-docs](https://github.com/genry86/rag-swift-docs)
