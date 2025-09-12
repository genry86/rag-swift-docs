import chromadb
from chromadb.utils import embedding_functions
from chromadb import Collection

import textwrap
import os
from dotenv import load_dotenv

json_path = "../context_data/language_guide.json"
persist_directory = "../data/language_guide"
collection_name = "swift_language_guide"

load_dotenv()

def open_collection(path: str, collection_name: str):
    client = chromadb.PersistentClient(path=path)
    ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=os.environ["OPENAI_API_KEY"],
        model_name="text-embedding-3-large",
    )

    collection = client.get_collection(
        name=collection_name,
        embedding_function=ef,
    )
    return collection

def run_query(collection: Collection, query: str, include: str):
    res = collection.query(
        query_texts=[query],
        n_results=5,
        where_document={"$contains": include}
    )

    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]

    for d, m in zip(docs, metas):
        snippet = d[:900].replace("\n", " ")
        snippet = textwrap.shorten(snippet, width=180, placeholder="…")
        print(f"\nChunk:\n{snippet}\nMeta:\n{m}")

def fetch_docs(collection: Collection, title: str):
    res = collection.get(
        where={"title": {"$eq": title}},
        include=["metadatas", "documents"]
    )

    docs = res.get("documents", [[]])
    metas = res.get("metadatas", [[]])

    for d, m in zip(docs, metas):
        snippet = d[:900].replace("\n", " ")
        snippet = textwrap.shorten(snippet, width=180, placeholder="…")
        print(f"\nChunk:\n{snippet}\nMeta:\n{m}")


if __name__ == "__main__":
    collection = open_collection(path=persist_directory, collection_name=collection_name)

    query = "Find information about swift concurrency"
    include = "concurrency"
    run_query(
        collection=collection,
        query=query,
        include=include
    )

    print("---------")
    title = "Unstructured Concurrency"
    fetch_docs(collection=collection, title=title)