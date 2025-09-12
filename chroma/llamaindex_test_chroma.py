#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import textwrap
from pathlib import Path

from dotenv import load_dotenv
import os

# --- LlamaIndex + Chroma (direct) ---
import chromadb
from chromadb.utils import embedding_functions
from llama_index.core import VectorStoreIndex, StorageContext, Settings
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.openai import OpenAI  # uses OPENAI_API_KEY
from llama_index.llms.ollama import Ollama

from llama_index.core.vector_stores import (
    MetadataFilter, MetadataFilters, FilterCondition, FilterOperator
)

persist_directory = "../data/language_guide"
collection_name = "swift_language_guide"

load_dotenv()

Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-large")
Settings.llm = Ollama(model="gpt-oss:120b", request_timeout=120.0, temperature=0)

def open_collection(path: str, collection_name: str):
    client = chromadb.PersistentClient(path=path)
    ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=os.environ["OPENAI_API_KEY"],
        model_name="text-embedding-3-large",
    )

    collection = client.get_collection(
        name=collection_name,
        embedding_function=ef,
    )
    return collection

def build_index(collection):
    vector_store = ChromaVectorStore(chroma_collection=collection)
    index = VectorStoreIndex.from_vector_store(vector_store)
    return index

def run_query(index: VectorStoreIndex, query: str, title: str = None):
    filters = None
    if title:
        filters = MetadataFilters(
            filters=[
                MetadataFilter(key="title", value=title),
            ]
        )
    engine = index.as_query_engine(similarity_top_k=5, response_mode="compact", filters=filters)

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

    collection = open_collection(path=persist_directory, collection_name=collection_name)
    index = build_index(collection)

    run_query(index=index, query=query)
    # run_query(index=index, query=query, title="Unstructured Concurrency")
