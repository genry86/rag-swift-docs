import chromadb
from chromadb.utils import embedding_functions
from chromadb import Collection

from llama_index.core import VectorStoreIndex, StorageContext, Settings, Document
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

import os
import sys
import uuid
from typing import List, Dict
from dotenv import load_dotenv

from utility import load_json, make_llamaindex_documents

json_path = "../context_data/language_guide.json"
persist_directory = "../data/language_guide"
collection_name = "swift_language_guide"

load_dotenv()

Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-large")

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

def build_store(collection: Collection, documents: list):
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    VectorStoreIndex.from_documents(documents=documents, storage_context=storage_context)


if __name__ == "__main__":
    items = load_json(json_path)
    documents = make_llamaindex_documents(items)

    collection = make_collection(path=persist_directory, collection_name=collection_name)
    build_store(collection=collection, documents=documents)


