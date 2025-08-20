#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_tokens.py
Checks the size of "content" in tokens for all JSON objects.
Uses tiktoken and the text-embedding-3-large model (8191 token limit).
"""

import json
from pathlib import Path
import tiktoken

# path to JSON
json_path = Path("./context_data/language_guide_topics.json")

# model for embeddings
MODEL = "text-embedding-3-large"
enc = tiktoken.encoding_for_model(MODEL)
MAX_TOKENS = 8191

with json_path.open("r", encoding="utf-8") as f:
    data = json.load(f)

print(f"objects in total: {len(data)}\n")

too_long = []
for i, obj in enumerate(data, start=1):
    title = obj.get("title", "").strip()
    content = obj.get("content", "").strip()
    text = f"{title}\n{content}" if title else content

    tokens = enc.encode(text)
    n_tokens = len(tokens)

    status = "✅ ok"
    if n_tokens > MAX_TOKENS:
        status = f"⚠️ {n_tokens} > {MAX_TOKENS}"
        too_long.append((i, title, n_tokens))

    print(f"{i:04d}: {title[:50]}...  -> {n_tokens} tokens  {status}")

print("\n---")
if too_long:
    print(f"Found {len(too_long)} too long records:")
    for i, title, n_tokens in too_long:
        print(f"  #{i} {title[:60]}... ({n_tokens} tokens)")
else:
    print("All objects fit within the limit.")