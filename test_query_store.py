#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import textwrap
from pathlib import Path

from dotenv import load_dotenv
import os
load_dotenv()

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

# --- LlamaIndex + Chroma (direct) ---
import chromadb
from chromadb.utils import embedding_functions
from llama_index.core import VectorStoreIndex, StorageContext, Settings
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.openai import OpenAI  # uses OPENAI_API_KEY
from llama_index.llms.ollama import Ollama

def open_store(persist_directory: Path, collection_name: str):
    """Open an existing Chroma store with the same parameters."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
    store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_directory),
    )
    return store


def print_result(i, doc, score=None, width=180):
    title = (doc.metadata or {}).get("title", "")
    head = (doc.metadata or {}).get("head_title", "")
    sid = (doc.metadata or {}).get("id", "")
    content = doc.page_content or ""
    snippet = content[:900].replace("\n", " ")
    snippet = textwrap.shorten(snippet, width=width, placeholder="…")

    line = f"{i:02d}. {title or '(no title)'}"
    if head:
        line += f"  —  [{head}]"
    if score is not None:
        line += f"  |  score={score:.4f}"
    print(line)
    print(f"    id: {sid}")
    print(f"    {snippet}")
    print()

def run_query(store: Chroma, query: str, k: int = 7, mmr: bool = False, fetch_k: int = 20):
    if mmr:
        # MMR (diversified) search
        docs = store.max_marginal_relevance_search(query, k=k, fetch_k=fetch_k)
        for i, doc in enumerate(docs, 1):
            print_result(i, doc)
    else:
        # Regular cosine similarity with scores
        results = store.similarity_search_with_score(query, k=k)
        for i, (doc, score) in enumerate(results, 1):
            print_result(i, doc, score=score)

# ---------------- LlamaIndex demo (answers instead of chunks) ----------------
def run_llamaindex_answer(persist_directory: Path,
                          collection_name: str,
                          query: str,
                          k: int = 5,
                          llm_provider: str = "openai"):
    """
    Demo: use LlamaIndex to connect to the Chroma and produce a synthesized answer with sources.
    Args:
        persist_directory: path to Chroma DB dir (same as used by LangChain)
        collection_name: collection to open
        query: user question
        k: how many nodes to retrieve for the answer
        llm_provider: "openai" or "ollama"
    """
    # Emb. model
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    embeddings= embedding_functions.OpenAIEmbeddingFunction(api_key=api_key, model_name="text-embedding-3-large")

    # 1) Connect to the existing Chroma collection directly
    client = chromadb.PersistentClient(path=str(persist_directory))
    collection = client.get_collection(name=collection_name, embedding_function=embeddings)

    # 2) Wrap it as a LlamaIndex Vector Store
    vector_store = ChromaVectorStore(chroma_collection=collection)

    # Ensure LlamaIndex uses the SAME embedding model/dimension as the Chroma collection
    Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-large")

    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # 3) Configure the LLM
    if llm_provider.lower() == "openai":
        try:
            Settings.llm = OpenAI(model="gpt-4.1", temperature=0)
        except Exception as e:
            raise RuntimeError(
                "Failed to init OpenAI LLM. Make sure OPENAI_API_KEY is set and "
                "llama-index-llms-openai is installed."
            ) from e
    elif llm_provider.lower() == "ollama":
        try:
            Settings.llm = Ollama(model="gpt-oss:120b",
                                  request_timeout=120.0,
                                  temperature=0)
        except Exception as e:
            raise RuntimeError(
                "Failed to init Ollama LLM. Ensure Ollama is running and "
                "llama-index-llms-ollama is installed."
            ) from e
    else:
        raise ValueError("llm_provider must be 'openai' or 'ollama'.")

    # 4) Build an index that points to the existing vectors (no re-embedding)
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=storage_context,
    )

    # 5) Query engine: retrieve top-k and generate a compact answer
    qe = index.as_query_engine(similarity_top_k=k, response_mode="compact")

    print("\n" + "=" * 80)
    print(f"LlamaIndex answer (provider={llm_provider}, top_k={k})")
    print("-" * 80)
    response = qe.query(query)
    print(str(response).strip())

    # 6) Show sources (ids/titles) for transparency
    try:
        source_nodes = getattr(response, "source_nodes", []) or []
        if source_nodes:
            print("\nSources:")
            for i, sn in enumerate(source_nodes, 1):
                meta = sn.node.metadata or {}
                title = meta.get("title") or meta.get("head_title") or "(no title)"
                sid = meta.get("id") or meta.get("source") or "(no id)"
                sim = getattr(sn, "score", None)
                line = f"{i:02d}. {title}"
                if sim is not None:
                    line += f"  |  score={sim:.4f}"
                print(f"{line}\n    id: {sid}")
    except Exception:
        # Be resilient to minor version differences
        pass
    print("=" * 80 + "\n")


def main():
    persist_directory = Path("./data/language_guide_topics")
    collection_name = "swift_language_guide_topics"
    llm_provider = "ollama" # openai or ollama
    result_number = 5
    llamaindex = True

    store = open_store(persist_directory, collection_name)

    if llamaindex:
        run_llamaindex_answer(
            persist_directory=persist_directory,
            collection_name=collection_name,
            query="Find information about swift concurrency",
            k=result_number,
            llm_provider=llm_provider,
        )
    else:
        run_query(store,
            query="Find information about swift concurrency"
        )


if __name__ == "__main__":
    main()