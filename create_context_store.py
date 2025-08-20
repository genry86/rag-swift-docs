#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
create_context_store.py
Short description:
    Build a persistent Chroma vector store for a future RAG system from the JSON file
    ./context_data/language_guide_topics.json.
    Each JSON object is treated as a single chunk. The text for embedding is:
        f"{title}\n{content}"
Inputs:
    - ./context_data/language_guide_topics.json  (array of objects with keys: head-title, title, content)
Outputs:
    - Persistent Chroma DB at --persist-directory (default: ./data/chroma_langchain_db/language_guide_topics)
Notes:
    - No splitting: every JSON object becomes a single Document.
    - Persistence is automatic when using langchain_chroma with persist_directory (no .persist() call).
    - Requires OPENAI_API_KEY in environment or --api-key argument.
"""

import argparse
import json
import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import List, Dict

# LangChain & Chroma
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.schema import Document

from dotenv import load_dotenv
load_dotenv()

def load_topics(json_path: Path) -> List[Dict]:
    """Load array of topic dicts from JSON file."""
    if not json_path.exists():
        raise FileNotFoundError(f"JSON file not found: {json_path}")
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Expected a JSON array at the top level.")
    return data


def make_documents(items: List[Dict]) -> List[Document]:
    """Convert JSON objects to LangChain Documents (no splitting).

    Each doc:
      page_content = f"{title}\n{content}"
      metadata = {"title": title, "head_title": head-title}
      id (stable) = uuid5 based on title (if present) + first 128 chars of content
    """
    docs: List[Document] = []
    for it in items:
        title = (it.get("title") or "").strip()
        content = (it.get("content") or "").strip()
        head_title = (it.get("head-title") or "").strip()

        # enforce required fields for our pipeline
        if not title and not content:
            # skip completely empty entries
            continue

        text = f"{title}\n{content}" if title else content

        # Build a stable UUID based on title + a slice of content
        basis = f"{title}::{content[:128]}"
        doc_id = str(uuid.uuid5(uuid.NAMESPACE_URL, basis))

        docs.append(
            Document(
                page_content=text,
                metadata={
                    "title": title,
                    "head_title": head_title,
                    "source": "language_guide_topics.json",
                    "id": doc_id,
                },
            )
        )
    return docs


def build_store(
    documents: List[Document],
    persist_directory: Path,
    collection_name: str
) -> None:
    """Create (or update) a persistent Chroma store with OpenAI embeddings."""
    # Initialize embeddings
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large", chunk_size=1000)

    # Initialize / create Chroma collection
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_directory),
    )

    # Add documents (Chroma handles upserts by unique ids if provided via metadatas)
    # To enforce id-based de-dup, pass the ids list extracted from metadata.
    ids = [d.metadata.get("id") for d in documents]
    vector_store.add_documents(documents=documents, ids=ids)


def main():
    parser = argparse.ArgumentParser(description="Create Chroma vector store from JSON topics.")
    parser.add_argument(
        "--json-path",
        type=Path,
        default=Path("./context_data/language_guide_topics.json"),
        help="Path to the JSON file with topics.",
    )
    parser.add_argument(
        "--persist-directory",
        type=Path,
        default=Path("./data/language_guide_topics"),
        help="Directory for Chroma persistence.",
    )
    parser.add_argument(
        "--collection-name",
        type=str,
        default="swift_language_guide_topics",
        help="Chroma collection name.",
    )
    args = parser.parse_args()

    args.persist_directory.mkdir(parents=True, exist_ok=True)

    topics = load_topics(args.json_path)
    documents = make_documents(topics)

    if not documents:
        print("No documents to index (JSON might be empty).", file=sys.stderr)
        sys.exit(2)

    build_store(
        documents=documents,
        persist_directory=args.persist_directory,
        collection_name=args.collection_name
    )

    print(
        f"✅ Chroma store ready.\n"
        f"   collection: {args.collection_name}\n"
        f"   path:       {args.persist_directory}\n"
        f"   docs:       {len(documents)}"
    )

if __name__ == "__main__":
    main()