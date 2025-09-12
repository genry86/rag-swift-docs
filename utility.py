from pathlib import Path
from typing import List, Dict
from llama_index.core import VectorStoreIndex, StorageContext, Settings, Document
import json
import uuid

def load_json(json_path: str) -> List[Dict]:
    """Load array of topic dicts from JSON file."""
    json_path = Path(json_path)
    if not json_path.exists():
        raise FileNotFoundError(f"JSON file not found: {json_path}")
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Expected a JSON array at the top level.")
    return data

def make_llamaindex_documents(items: list) -> List[Document]:
    documents: List[Document] = []

    for it in items:
        title = it.get("title", "").strip()
        content = it.get("content", "").strip()
        head_title = it.get("head-title", "").strip()

        text = f"{title}\n{content}" if title else content

        basis = f"{title}::{content[:128]}"
        doc_id = str(uuid.uuid5(uuid.NAMESPACE_URL, basis))

        metadata: Dict = {
            "title": title,
            "head_title": head_title,
            "source": "language_guide_topics.json",
            "id": doc_id,
        }

        documents.append(Document(text=text, metadata=metadata, doc_id=doc_id))

    return documents