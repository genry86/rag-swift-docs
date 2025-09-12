
import uuid
from typing import List, Dict, Optional

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from qdrant_client.models import PointStruct

from openai import OpenAI
import os

from utility import load_json

# ====== CONFIG (mirror the old script names) ======
json_path = "../context_data/language_guide.json"
collection_name = "swift_language_guide"

load_dotenv()

# ====== Simple embedder wrapper ======
class Embedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.dim = 3072

    def encode(self, texts: List[str]):
        resp = self.client.embeddings.create(model=self.model_name, input=texts)
        return [d.embedding for d in resp.data]

# ====== Qdrant-compatible 'Collection' wrapper ======
class QdrantCollection:
    """
    Mimics a subset of Chroma's Collection API: .add(documents, metadatas, ids)
    Under the hood, it writes to a Qdrant collection named self.name.
    """
    def __init__(self, client: QdrantClient, name: str, embedder: Embedder):
        self.client = client
        self.name = name
        self.embedder = embedder

    def add(self, documents: List[str], metadatas: List[Dict], ids: List[str]):
        if not documents:
            return

        # 1) Embed
        vectors = self.embedder.encode(documents)

        # 2) Prepare points with payload
        points = []
        for i, vid in enumerate(ids):
            payload = dict(metadatas[i]) if metadatas and i < len(metadatas) else {}
            # Store raw text too (handy for RAG)
            payload.setdefault("text", documents[i])
            points.append(
                PointStruct(id=vid, vector=vectors[i], payload=payload)
            )

        # 3) Upsert into Qdrant
        self.client.upsert(collection_name=self.name, points=points, wait=True)

# ====== Factory: create collection (mirrors make_collection) ======
def make_collection(
    collection_name: str,
    host: str = "localhost",
    port: int = 6333,
    model_name: str = "text-embedding-3-large",
) -> QdrantCollection:
    """
    Create (or recreate) a Qdrant collection and return a wrapper with .add(...)
    """
    embedder = Embedder(model_name=model_name)
    client = QdrantClient(host=host, port=port)

    # Create collection with the embedder's dimension, cosine distance
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)

    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=embedder.dim,
            distance=models.Distance.COSINE
        ),
    )

    return QdrantCollection(client=client, name=collection_name, embedder=embedder)

# ====== Build store (mirrors build_store) ======
def build_store(collection: QdrantCollection, items: List[Dict]):
    """
    Create IDs, pack metadatas, and add to the collection.
    """
    ids: List[str] = []
    docs: List[str] = []
    metas: List[Dict] = []

    for it in items:
        title = it.get("title", "").strip()
        content = it.get("content", "").strip()
        head_title = it.get("head-title", "").strip()
        source = "language_guide_topics.json"

        text = f"{title}\n{content}" if title else content

        basis = f"{title}::{content[:128]}"
        doc_id = str(uuid.uuid5(uuid.NAMESPACE_URL, basis))

        metadata = {
            "title": title,
            "head_title": head_title,
            "source": source,
            "id": doc_id,
        }

        ids.append(doc_id)
        docs.append(text)
        metas.append(metadata)

    collection.add(documents=docs, metadatas=metas, ids=ids)

# ====== CLI entry (kept identical) ======
if __name__ == "__main__":
    items = load_json(json_path)
    collection = make_collection(collection_name=collection_name)
    build_store(collection=collection, items=items)

    # test
    client = QdrantClient(host="localhost", port=6333)
    print(client.get_collections()) # collections=[CollectionDescription(name='swift_language_guide')]

    # delete
    # curl - X DELETE "http://localhost:6333/collections/swift_language_guide
    # client.delete_collection(collection_name=collection_name)
    # print(client.get_collections())