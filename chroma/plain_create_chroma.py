import chromadb
from chromadb.utils import embedding_functions
from chromadb import Collection

import os
import sys
import uuid
from typing import List, Dict
from dotenv import load_dotenv

from utility import load_json

json_path = "../context_data/language_guide.json"
persist_directory = "../data/language_guide"
collection_name = "swift_language_guide"

load_dotenv()

def make_collection(path: str, collection_name: str):
    client = chromadb.PersistentClient(path=path)
    ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=os.environ["OPENAI_API_KEY"],
        model_name="text-embedding-3-large",
    )

    collection = client.create_collection(
        name=collection_name,
        embedding_function=ef,
    )
    return collection

def build_store(collection: Collection, items: list[dict]):
    docs: List[str] = []
    metas: List[dict] = []
    ids: List[str] = []
    for it in items:
        title = it.get("title", "").strip()
        content = it.get("content", "").strip()
        head_title = it.get("head-title", "").strip()

        text = f"{title}\n{content}" if title else content

        basis = f"{title}::{content[:128]}"
        doc_id = str(uuid.uuid5(uuid.NAMESPACE_URL, basis))

        metadata = {
            "title": title,
            "head_title": head_title,
            "source": "language_guide_topics.json",
            "id": doc_id,
        }

        ids.append(doc_id)
        docs.append(text)
        metas.append(metadata)

    collection.add(documents=docs, metadatas=metas, ids=ids)


if __name__ == "__main__":
    items = load_json(json_path)
    collection = make_collection(path=persist_directory, collection_name=collection_name)

    build_store(collection=collection, items=items)