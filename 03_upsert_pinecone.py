# ============================================================
# 03_upsert_pinecone.py
# RAG Series - Chapter 6 | Step 3: Upsert to Pinecone
# Creates a Pinecone index (if not exists) and uploads
# all chunk embeddings with their text as metadata
# ============================================================

from pinecone import Pinecone, ServerlessSpec
import json
import numpy as np
import time

# ── CONFIG 
PINECONE_API_KEY = ""
INDEX_NAME       = "ml-docs-index"
DIMENSION        = 384      # must match all-MiniLM-L6-v2
METRIC           = "cosine"
BATCH_SIZE       = 100

print("=" * 55)
print("  RAG Pipeline | Step 3: Upsert to Pinecone")
print("=" * 55)

# ── 1. Connect to Pinecone 
print("\n🔗 Connecting to Pinecone...")
pc = Pinecone(api_key=PINECONE_API_KEY)
print("✅ Connected!")

# ── 2. Create Index (if not exists) 
existing = [idx.name for idx in pc.list_indexes()]

if INDEX_NAME not in existing:
    print(f"\n🆕 Creating index '{INDEX_NAME}'...")
    pc.create_index(
        name    = INDEX_NAME,
        dimension = DIMENSION,
        metric  = METRIC,
        spec    = ServerlessSpec(cloud="aws", region="us-east-1")
    )
    print("⏳ Waiting for index to be ready...")
    while not pc.describe_index(INDEX_NAME).status["ready"]:
        time.sleep(2)
    print(f"✅ Index '{INDEX_NAME}' is ready!")
else:
    print(f"\n✅ Index '{INDEX_NAME}' already exists — skipping creation.")

# Connect to the index
index = pc.Index(INDEX_NAME)

# ── 3. Load Chunks + Embeddings 
print("\n📂 Loading chunks and embeddings...")

with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

embeddings = np.load("embeddings.npy")

print(f"✅ Loaded {len(chunks)} chunks  |  {len(embeddings)} embeddings")

# ── 4. Prepare Vectors 
print("\n📦 Preparing vectors for upsert...")
vectors = []
for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
    vectors.append({
        "id"     : f"chunk-{i}",
        "values" : embedding.tolist(),
        "metadata": {"text": chunk}   # stored alongside the vector
    })

print(f"✅ {len(vectors)} vectors ready")

# ── 5. Upsert in Batches ──────────────────────────────────────
total_batches = (len(vectors) - 1) // BATCH_SIZE + 1
print(f"\n⬆️  Upserting {len(vectors)} vectors in {total_batches} batches...")

for i in range(0, len(vectors), BATCH_SIZE):
    batch       = vectors[i : i + BATCH_SIZE]
    batch_num   = i // BATCH_SIZE + 1
    index.upsert(vectors=batch)
    print(f"   ✅ Batch {batch_num}/{total_batches} upserted ({len(batch)} vectors)")

# ── 6. Verify 
stats = index.describe_index_stats()
print(f"\n📊 Pinecone Index Stats:")
print(f"   Index name     : {INDEX_NAME}")
print(f"   Total vectors  : {stats.total_vector_count}")
print(f"   Dimension      : {DIMENSION}")
print(f"   Metric         : {METRIC}")

print("\n🎉 All vectors stored in Pinecone successfully!")
print("\n✅ Step 3 Done! Run 04_query_gradio.py next.\n")
