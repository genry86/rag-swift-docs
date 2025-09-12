# rag-swift-docs

📚 A Retrieval-Augmented Generation (RAG) system built with [LangChain](https://www.langchain.com/)  
for working with the official [Swift documentation](https://docs.swift.org/swift-book/documentation/the-swift-programming-language/).

This project creates a vector store from the **Swift Language Guide** and allows you to perform semantic search and answer questions using an LLM.

---

## 🚀 Features
- Indexes the official Swift Language Guide.
- Uses **OpenAI embeddings** (`text-embedding-3-large`) for text representation.
- **Multiple Vector Database Support**:
  - **Chroma** - Local vector database with LangChain and LlamaIndex integration
  - **FAISS** - High-performance similarity search with LlamaIndex
  - **Pinecone** - Cloud-based vector database service
  - **Qdrant** - Open-source vector search engine with full-text search
- **Flexible Implementation Approaches**:
  - **LangChain** integration for simple vector search with similarity scores
  - **LlamaIndex RAG pipeline** for synthesized answers with source citations  
  - **Native APIs** for direct database interaction
- Support for multiple LLM providers (OpenAI GPT-4, Gemini, Ollama, and other compatible models).
- Comprehensive examples and test results for each vector database.

---

## 📂 Project Structure

```
rag-swift-docs/
├── create_context_store.py      # build the vector store (legacy)
├── test_query_store.py          # test search in the vector store (legacy)
├── validation.py                # validate token size of chunks
├── context_data/
│   ├── language_guide_chapters.json  # description of the root Swift docs page
│   └── language_guide_topics.json    # pre-chunked data from the Swift Language Guide
├── chroma/                      # Chroma vector database implementations
│   ├── langchain_create_chroma.py    # LangChain + Chroma store creation
│   ├── langchain_test_chroma.py      # LangChain + Chroma testing
│   ├── llamaindex_create_chroma.py   # LlamaIndex + Chroma store creation
│   ├── llamaindex_test_chroma.py     # LlamaIndex + Chroma testing
│   ├── plain_create_chroma.py        # Direct Chroma API store creation
│   └── plain_test_chroma.py          # Direct Chroma API testing
├── faiss/                       # FAISS vector database implementations
│   ├── create_faiss_llamaindex.py   # LlamaIndex + FAISS store creation
│   └── test_faiss_llamaindex.py     # LlamaIndex + FAISS testing
├── pinecone/                    # Pinecone cloud vector database
│   ├── create_pinecone.py           # Pinecone store creation
│   └── test_pinecone.py             # Pinecone testing
├── qdrant/                      # Qdrant vector database implementations
│   ├── llamaindex_create_qdrant.py  # LlamaIndex + Qdrant store creation
│   ├── llamaindex_test_qdrant.py    # LlamaIndex + Qdrant testing
│   ├── plain_create_qdrant.py       # Direct Qdrant API store creation
│   └── plain_test_qdrant.py         # Direct Qdrant API testing
├── .env                         # environment variables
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

Create a `.env` file with your API keys:

```bash
OPENAI_API_KEY=sk-xxxxx
PINECONE_API_KEY=your-pinecone-api-key
```

### Vector Database Dependencies

**For Chroma (Local):**
```bash
pip install chromadb langchain-chroma
```

**For FAISS (Local):**
```bash
pip install faiss-cpu  # or faiss-gpu for GPU support
```

**For Pinecone (Cloud):**
```bash
pip install pinecone-client
```

**For Qdrant (Local/Cloud):**
```bash
pip install qdrant-client

# Install Qdrant server locally
# Download latest release from: https://github.com/qdrant/qdrant/releases
# Or run with Docker:
docker pull qdrant/qdrant
docker run -p 6333:6333 qdrant/qdrant
```

**For LlamaIndex Integration:**
```bash
pip install llama-index-core llama-index-embeddings-openai llama-index-llms-openai llama-index-llms-ollama
pip install llama-index-vector-stores-chroma llama-index-vector-stores-faiss llama-index-vector-stores-qdrant
```

### LLM Provider Setup

**OpenAI (Cloud):**
Set your API key in the `.env` file - no additional setup required.

**Local LLM with Ollama (Optional):**
```bash
# Install Ollama (macOS/Linux)
curl -fsSL https://ollama.ai/install.sh | sh

# Pull a model (example)
ollama pull gpt-oss:120b
```

**Other LLM Providers:**
The LlamaIndex framework supports many LLM providers including:
- **Google Gemini** - Set `GOOGLE_API_KEY` in your `.env` file
- **Anthropic Claude** - Set `ANTHROPIC_API_KEY` in your `.env` file  
- **Cohere** - Set `COHERE_API_KEY` in your `.env` file
- **Hugging Face** - Local or hosted models via transformers library
- **Azure OpenAI** - Enterprise OpenAI deployment

Modify the LLM configuration in test scripts by changing the `Settings.llm` assignment.

---

## 🏗️ Vector Database Usage

Each vector database implementation includes creation and testing scripts. All examples use the same Swift documentation data from `context_data/language_guide_topics.json`.

### 🔵 Chroma Database

**Create store:**
```bash
cd chroma/
python langchain_create_chroma.py    # LangChain approach
python llamaindex_create_chroma.py   # LlamaIndex approach  
python plain_create_chroma.py        # Direct API approach
```

**Test queries:**
```bash
python llamaindex_test_chroma.py     # RAG with synthesized answers
```

Example LlamaIndex + Chroma output:
```
Swift's concurrency model introduces several core concepts:

**Actors**: Reference types that protect mutable state so only one task can access it at a time.
**Isolation**: Swift guarantees data isolation through immutable values, task-owned data, or actor protection.
**Asynchronous Functions**: Functions marked with `async` that can suspend execution...

Sources:
01. Defining and Calling Asynchronous Functions  |  score=0.7234
02. Actors  |  score=0.7891
```

### ⚡ FAISS Database

**Create and test:**
```bash
cd faiss/
python create_faiss_llamaindex.py   # Create FAISS index
python test_faiss_llamaindex.py     # Test with LlamaIndex
```

### 🌲 Pinecone Database

**Create and test:**
```bash
cd pinecone/
python create_pinecone.py           # Create Pinecone index
python test_pinecone.py             # Test queries
```

Example Pinecone output:
```
Query: Find information about swift concurrency

Score: 0.5171
title: Unstructured Concurrency
text: Unstructured Concurrency In addition to the structured approaches...

Score: 0.5093  
title: Defining and Calling Asynchronous Functions
text: Defining and Calling Asynchronous Functions An or is a special kind...
```

### 🚀 Qdrant Database

**Start Qdrant server first:**
```bash
# Download from https://github.com/qdrant/qdrant/releases
# Or use Docker:
docker run -p 6333:6333 qdrant/qdrant
```

**Create and test:**
```bash
cd qdrant/
python llamaindex_create_qdrant.py  # LlamaIndex + Qdrant
python llamaindex_test_qdrant.py    # Test with RAG
python plain_create_qdrant.py       # Direct API
python plain_test_qdrant.py         # Direct API testing
```

### 🔄 Legacy Scripts
The original scripts are still available for backward compatibility:
```bash
python create_context_store.py      # Original Chroma creation
python test_query_store.py          # Original testing with dual modes
```

---

## ✅ Validate Chunks

Before building the store you can validate that text chunks do not exceed the token limits:

```bash
python validation.py
```

---

## 📌 Roadmap
- **Vector Database Expansion**:
  - Add Weaviate implementation
  - Add Milvus support
  - Benchmark performance across databases
- **Documentation Enhancement**:
  - Extend support for other parts of the Swift documentation
  - Add Swift standard library indexing
  - Include Swift evolution proposals (SEPs)
- **User Interface**:
  - Add a web UI for exploration and search
  - Create REST API endpoints
  - Integrate with IDEs as a Swift knowledge assistant
- **Advanced Features**:
  - Support alternative embedding models (Cohere, Sentence Transformers)
  - Add conversation memory for multi-turn Q&A sessions
  - Implement query refinement and follow-up question suggestions
  - Add hybrid search (vector + keyword)

---

## 📎 Repository

👉 [github.com/genry86/rag-swift-docs](https://github.com/genry86/rag-swift-docs)
