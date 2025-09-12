

import os
from dotenv import load_dotenv
from pinecone import Pinecone
from openai import OpenAI
import textwrap
load_dotenv()

EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536

INDEX_NAME = "swift-language-guide"
NAMESPACE = "default"
QUERY = "Find information about swift concurrency"

def create_vector(text: str):
    openai = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    resp = openai.embeddings.create(
        model=EMBED_MODEL,
        input=[text]
    )
    vec = resp.data[0].embedding
    return vec

def run_query(index, text: str):
    query_vec = create_vector(text=text)

    # query Pinecone index
    res = index.query(
        vector=query_vec,
        top_k=5,
        include_metadata=True,
        namespace=NAMESPACE
    )

    return res.get("matches", [])

if __name__ == "__main__":
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pc.Index(INDEX_NAME)

    result = run_query(index, text=QUERY)

    print(f"\nQuery: {QUERY}\n")
    for match in result:
        score = match["score"]
        meta = match.get("metadata", {})
        text = meta.get('text')

        print(f"Score: {score:.4f}")
        print(f"title: {meta.get('title')}")
        print(f"text:\n{meta.get('text')}\n")