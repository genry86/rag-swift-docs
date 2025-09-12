import chromadb
from chromadb.utils import embedding_functions
from chromadb import Collection

from llama_index.core import VectorStoreIndex, StorageContext, Settings, Document
from llama_index.embeddings.openai import OpenAIEmbedding

import faiss
from llama_index.vector_stores.faiss import FaissVectorStore

import os
import sys
import uuid
from typing import List, Dict
from dotenv import load_dotenv

from utility import load_json, make_llamaindex_documents

json_path = "../context_data/language_guide.json"
collection_name = "swift_language_guide"

persist_directory = "../data/language_guide_faiss"
index_directory = "../data/llama_faiss_index"

load_dotenv()

Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-large")

def build_store(documents: list):
    dim = 3072  # for text-embedding-3-large
    faiss_index = faiss.IndexFlatIP(dim)
    vector_store = FaissVectorStore(faiss_index=faiss_index)

    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_documents(documents=documents, storage_context=storage_context)

    # Save faiss data
    index.storage_context.persist(persist_dir=persist_directory)


if __name__ == "__main__":
    items = load_json(json_path)
    documents = make_llamaindex_documents(items)

    build_store(documents=documents)


