#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import textwrap
from pathlib import Path
import os
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

persist_directory = "../data/language_guide"
collection_name = "swift_language_guide"

load_dotenv()

def open_store(persist_directory: str, collection_name: str):
    """Open an existing Chroma store with the same parameters."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
    store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_directory
    )
    return store

def run_query(store: Chroma, query: str, k: int = 5, mmr: bool = False):
    if mmr:
        # MMR (diversified) search - Not similar results
        docs = store.max_marginal_relevance_search(query, k=k, fetch_k=k*k)
        for i, doc in enumerate(docs, 1):
            print_result(i, doc)
    else:
        # Regular cosine similarity with scores
        results = store.similarity_search_with_score(query, k=k)
        for i, (doc, score) in enumerate(results, 1):
            print_result(i, doc, score=score)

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

if __name__ == "__main__":
    store = open_store(persist_directory, collection_name)

    run_query(
        store=store,
        query="Find information about swift concurrency",
        k=5
    )
