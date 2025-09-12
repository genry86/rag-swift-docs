
from typing import List, Dict
import uuid
import os

from dotenv import load_dotenv

from llama_index.core import VectorStoreIndex, StorageContext, Settings, Document
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore

from qdrant_client import QdrantClient, models

from utility import load_json, make_llamaindex_documents

# ---- Config: keep paths/names the same as the Chroma script ----
json_path = "../context_data/language_guide.json"
persist_directory = "../data/language_guide"  # kept for API symmetry; Qdrant manages storage
collection_name = "swift_language_guide"

load_dotenv()
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-large")

def build_store(collection_name: str, documents: list):
    """
    Create (or recreate) QdrantVectorStore.
    """
    client = QdrantClient(url="http://localhost:6333", prefer_grpc=False)

    # Determine vector size from the embedding model once
    test_dim = len(Settings.embed_model.get_text_embedding("dimension probe"))

    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)

    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(size=test_dim, distance=models.Distance.COSINE),
    )

    store = QdrantVectorStore(client=client, collection_name=collection_name)

    storage_context = StorageContext.from_defaults(vector_store=store)
    VectorStoreIndex.from_documents(documents=documents, storage_context=storage_context)


if __name__ == "__main__":
    items = load_json(json_path)
    documents = make_llamaindex_documents(items)

    build_store(collection_name=collection_name, documents=documents)
