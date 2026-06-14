# ============================================================
# 02_create_embeddings.py
# RAG Series - Chapter 6 | Step 2: Create Embeddings
# Loads chunks.json and converts each chunk into a
# numerical vector using sentence-transformers
# ============================================================

from sentence_transformers import SentenceTransformer
import json
import numpy as np

# ── 1. Load Chunks ────────────────────────────────────────────
print("=" * 55)
print("  RAG Pipeline | Step 2: Create Embeddings")
print("=" * 55)

print("\n📂 Loading chunks from chunks.json...")
with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"✅ Loaded {len(chunks)} chunks")

# ── 2. Load Embedding Model ───────────────────────────────────
print("\n🤖 Loading embedding model...")
print("   Model : all-MiniLM-L6-v2  (free, local, 384-dim)")

model = SentenceTransformer("all-MiniLM-L6-v2")
print("✅ Model loaded!")

# ── 3. Create Embeddings ──────────────────────────────────────
print(f"\n🔄 Creating embeddings for {len(chunks)} chunks...")
print("   (This may take a moment...)\n")

embeddings = model.encode(
    chunks,
    show_progress_bar = True,
    batch_size        = 32
)

# ── 4. Show Info ──────────────────────────────────────────────
print(f"\n✅ Embeddings created!")
print(f"   Total vectors  : {embeddings.shape[0]}")
print(f"   Each dimension : {embeddings.shape[1]}")
print(f"   Shape          : {embeddings.shape}")

print("\n" + "─" * 55)
print("📌 Sample — Embedding of Chunk #1 (first 8 values):")
print("─" * 55)
print(embeddings[0][:8])
print("─" * 55)

# ── 5. Save Embeddings ────────────────────────────────────────
output_file = "embeddings.npy"
np.save(output_file, embeddings)

print(f"\n💾 Embeddings saved → {output_file}")
print("\n✅ Step 2 Done! Run 03_upsert_pinecone.py next.\n")
