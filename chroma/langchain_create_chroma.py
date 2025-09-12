#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
import uuid
from typing import List, Dict

# LangChain & Chroma
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.schema import Document

from dotenv import load_dotenv

from utility import load_json

load_dotenv()

json_path = "../context_data/language_guide.json"
persist_directory = "../data/language_guide"
collection_name = "swift_language_guide"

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
            continue    # skip completely empty entries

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
    persist_directory: str,
    collection_name: str
) -> None:
    """Create (or update) a persistent Chroma store with OpenAI embeddings."""
    # Initialize embeddings
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large", chunk_size=1000)

    # Initialize / create Chroma collection
    store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_directory,
    )

    # Add documents (Chroma handles upserts by unique ids if provided via metadatas)
    ids = [d.metadata.get("id") for d in documents]
    store.add_documents(documents=documents, ids=ids)


if __name__ == "__main__":

    topics = load_json(json_path)
    documents = make_documents(topics)

    if not documents:
        print("No documents to index (JSON might be empty).", file=sys.stderr)
        sys.exit(2)

    build_store(
        documents=documents,
        persist_directory=persist_directory,
        collection_name=collection_name
    )

    print(
        f"✅ Chroma store ready.\n"
        f"   collection: {collection_name}\n"
        f"   path:       {persist_directory}\n"
        f"   docs:       {len(documents)}"
    )
