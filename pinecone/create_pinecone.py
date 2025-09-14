import os
import uuid
from typing import List, Dict

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from openai import OpenAI

from utility import load_json

json_path = "../context_data/language_guide.json"
index_name = "swift-language-guide"
namespace = "default"

CLOUD = os.getenv("PINECONE_CLOUD", "aws")
REGION = os.getenv("PINECONE_REGION", "us-east-1")

EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536

load_dotenv()

def make_documents(items: List[Dict]) -> List:
    documents: List = []

    for it in items:
        title = it.get("title", "").strip()
        content = it.get("content", "").strip()

        text = f"{title}\n{content}" if title else content

        basis = f"{title}::{content[:128]}"
        doc_id = str(uuid.uuid5(uuid.NAMESPACE_URL, basis))

        snippet = text[:200].replace("\n", " ")     # reduce size for free account limits
        metadata = {
            "title": title,
            "text": snippet,
            "id": doc_id,
        }
        document = {"id": doc_id, "text": text, "metadata": metadata}

        documents.append(document)

    return documents

def create_index(name: str, dim: int):
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

    existing = {idx["name"] for idx in pc.list_indexes()}
    if name not in existing:
        pc.create_index(
            name=name,
            dimension=dim,
            metric="cosine",
            spec=ServerlessSpec(cloud=CLOUD, region=REGION),
        )
    return pc.Index(name)

def create_vector(text: str):
    openai = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    resp = openai.embeddings.create(
        model=EMBED_MODEL,
        input=[text]
    )
    vec = resp.data[0].embedding
    return vec

def build_store(namespace: str, documents: List, index):
    vectors = []

    for doc in documents:
        id = doc.get("id", "")
        text = doc.get("text", "")
        metadata = doc.get("metadata", {})
        encoded_text = create_vector(text)

        vectors.append({"id": id, "values": encoded_text, "metadata": metadata})

    index.upsert(
        vectors=vectors,
        namespace=namespace
    )


if __name__ == "__main__":
    items = load_json(json_path)
    documents = make_documents(items)

    # Pinecone
    index = create_index(name=index_name, dim=EMBED_DIM)
    build_store(namespace=namespace, documents=documents, index=index)