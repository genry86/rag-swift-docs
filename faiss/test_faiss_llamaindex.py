#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import textwrap
from pathlib import Path

from dotenv import load_dotenv
import os

# --- LlamaIndex + Chroma (direct) ---
import chromadb
from chromadb.utils import embedding_functions
from llama_index.core import VectorStoreIndex, StorageContext, Settings, load_index_from_storage
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.openai import OpenAI  # uses OPENAI_API_KEY
from llama_index.llms.ollama import Ollama

import faiss
from llama_index.vector_stores.faiss import FaissVectorStore

from llama_index.core.vector_stores import (
    MetadataFilter, MetadataFilters, FilterCondition, FilterOperator
)

persist_directory = "../data/language_guide_faiss"
collection_name = "swift_language_guide"

load_dotenv()

Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-large")
Settings.llm = Ollama(model="gpt-oss:120b", request_timeout=120.0, temperature=0)

def build_index(path: str):
    vector_store = FaissVectorStore.from_persist_dir(persist_dir=path)

    storage_context = StorageContext.from_defaults(
        vector_store=vector_store,
        persist_dir=path
    )

    index = load_index_from_storage(storage_context=storage_context)
    return index

def run_query(index: VectorStoreIndex, query: str, title: str = None):
    engine = index.as_query_engine(similarity_top_k=5, response_mode="compact")

    result = engine.query(query)
    print(result.response.strip())

    print("\nMetadata:\n")
    for _, metadata in result.metadata.items():
        print(metadata)

    print("\nSource nodes:\n")
    for i, sn in enumerate(result.source_nodes, 1):
        meta = sn.node.metadata or {}
        title = meta.get("title") or meta.get("head_title") or "(no title)"
        sid = meta.get("id") or meta.get("source") or "(no id)"
        sim = getattr(sn, "score", None)
        line = f"{i:02d}. {title}"
        if sim is not None:
            line += f"  |  score={sim:.4f}"

        text = sn.text
        snippet = text[:900].replace("\n", " ")
        snippet = textwrap.shorten(snippet, width=180, placeholder="…")

        print(f"{line}  |  id: {sid} \ntext:\n{snippet}")

if __name__ == "__main__":
    query = "Find information about swift concurrency"
    index = build_index(path=persist_directory)
    run_query(index=index, query=query)

