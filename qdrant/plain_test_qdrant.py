from typing import List, Dict, Optional, Tuple
import re
import os
from openai import OpenAI
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from qdrant_client.models import Filter, FieldCondition, MatchValue

model_embedings = "text-embedding-3-large"

load_dotenv()

# ---------- Embedder  ----------
class Embedder:
    def __init__(self, model_name: str):
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self.model_name = model_name
        self.dim = 3072

    def encode(self, texts: List[str]):
        resp = self.client.embeddings.create(model=self.model_name, input=texts)
        return [d.embedding for d in resp.data]

# ---------- Lightweight wrapper to resemble a 'collection' ----------
class QdrantCollection:
    def __init__(self, client: QdrantClient, name: str, embedder: Embedder):
        self.client = client
        self.name = name
        self.embedder = embedder

    def search(self, query: str, limit: int = 5):
        qvec = self.embedder.encode([query])[0]
        res = self.client.query_points(
            collection_name=self.name,
            query=qvec,
            limit=limit,
            with_payload=True,
        )
        return res.points

    def find_by_title(self, title: Optional[str] = None, head_title: Optional[str] = None, limit: int = 10):
        must = []
        if title:
            must.append(FieldCondition(key="title", match=MatchValue(value=title)))
        if head_title:
            must.append(FieldCondition(key="head_title", match=MatchValue(value=head_title)))
        if not must:
            raise ValueError("Provide at least title or head_title")
        f = Filter(must=must)

        points, next_page = self.client.scroll(
            collection_name=self.name,
            scroll_filter=f,
            with_payload=True,
            limit=limit,
        )
        return points


# ---------- Public API ----------
def open_collection(
    collection_name: str,
    host: str = "localhost",
    port: int = 6333,
    model_name: str = model_embedings,
) -> QdrantCollection:
    """
    Open an existing Qdrant collection and return a collection-like object.
    """
    client = QdrantClient(host=host, port=port, prefer_grpc=False)
    # Optional: assert it exists (raises if not)
    if not client.collection_exists(collection_name):
        raise RuntimeError(f"Collection '{collection_name}' does not exist in Qdrant.")
    embedder = Embedder(model_name=model_name)
    return QdrantCollection(client=client, name=collection_name, embedder=embedder)

def run_query(
    collection: QdrantCollection,
    query: str,
    top_k: int = 5,
) -> None:
    """
    Run a semantic search.
    """
    result = collection.search(query=query, limit=top_k)

    for i, h in enumerate(result, 1):
        p = h.payload or {}
        title = p.get("title", "")
        head_title = p.get("head_title", "")
        source = p.get("source", "")
        text = p.get("text", "")

        snippet = text[:200].replace("\n", " ")
        print(
            f"""#{i}  score={h.score:.4f}
            title: {title}
            head_title: {head_title}
            source: {source}
            snippet: {snippet}...
            id: {p.get('id')}
            ---"""
        )

def fetch_docs(collection: QdrantCollection, title: Optional[str] = None, head_title: Optional[str] = None, limit: int = 10):
    """Simple helper to fetch documents by exact title/head_title via payload filter."""
    try:
        points = collection.find_by_title(title=title, head_title=head_title, limit=limit)
    except ValueError as e:
        print(str(e))
        return

    for i, p in enumerate(points, 1):
        payload = p.payload or {}
        text = payload.get("text", "")[:200].replace("\n", " ")
        print(
            f"""#{i}
            title: {payload.get('title')}
            head_title: {payload.get('head_title')}
            source: {payload.get('source')}
            id: {payload.get('id')}
            snippet: {text}...
            ---"""
        )


if __name__ == "__main__":
    collection = open_collection(collection_name="swift_language_guide")

    query = "Find information about swift concurrency"
    include = "concurrency"
    run_query(collection=collection, query=query, top_k=5)

    print("---------")
    fetch_docs(collection=collection, title="Unstructured Concurrency")
