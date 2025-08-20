#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_query_store.py
Simple test to check search on the Chroma store,
created by create_context_store.py.

By default, searches in:
  persist_directory = ./data/language_guide_topics
  collection_name   = swift_language_guide_topics

Examples:
  python test_query_store.py "What is a protocol in Swift?" -k 5
  python test_query_store.py --interactive
  python test_query_store.py "Actors and tasks" --mmr

ENV:
  OPENAI_API_KEY must be set (or .env with it).
"""

import argparse
import textwrap
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings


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


def main():
    parser = argparse.ArgumentParser(description="Test search against Chroma vector store.")
    parser.add_argument("query", nargs="?", default=None, help="Search query (if not set — --interactive mode).")
    parser.add_argument("-k", type=int, default=5, help="Number of results.")
    parser.add_argument("--persist-directory", type=Path, default=Path("./data/language_guide_topics"))
    parser.add_argument("--collection-name", type=str, default="swift_language_guide_topics")
    parser.add_argument("--mmr", action="store_true", help="Use MMR instead of regular similarity.")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode (multiple queries).")
    args = parser.parse_args()

    store = open_store(args.persist_directory, args.collection_name)

    # if args.interactive and args.query is None:
    #     print("Interactive mode. Type your query (empty line to exit).")
    #     while True:
    #         try:
    #             q = input("\n> ").strip()
    #         except (EOFError, KeyboardInterrupt):
    #             print("\nBye.")
    #             break
    #         if not q:
    #             break
    #         run_query(store, q, k=args.k, mmr=args.mmr)
    #     return
    #
    # if not args.query:
    #     parser.error("No query provided. Pass a query string or use --interactive.")

    # Production
    # run_query(store, args.query, k=args.k, mmr=args.mmr)

    # Debug
    run_query(store,
              query="Find information about swift concurrency"
              )


if __name__ == "__main__":
    main()