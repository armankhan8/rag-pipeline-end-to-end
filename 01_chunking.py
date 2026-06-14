# ============================================================
# 01_chunking.py
# RAG Series - Chapter 6 | Step 1: Chunking
# Loads MLDOCS.txt and splits into chunks using
# RecursiveCharacterTextSplitter
# ============================================================

from langchain_text_splitters import RecursiveCharacterTextSplitter
import json

# ── 1. Load Document ─────────────────────────────────────────
print("=" * 55)
print("  RAG Pipeline | Step 1: Chunking")
print("=" * 55)

print("\n📄 Loading MLDOCS.txt...")
with open("MLDOC.txt", "r", encoding="utf-8") as f:
    text = f.read()

print(f"✅ Document loaded!")
print(f"   Total characters : {len(text)}")
print(f"   Total words      : {len(text.split())}")

# ── 2. Create Text Splitter ───────────────────────────────────
print("\n🔪 Setting up RecursiveCharacterTextSplitter...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size    = 500,   # max characters per chunk
    chunk_overlap = 50,    # overlap to keep context between chunks
    length_function = len,
    separators = ["\n\n", "\n", " ", ""]  # tries these in order
)

# ── 3. Split into Chunks ──────────────────────────────────────
print("🔄 Splitting text into chunks...")
chunks = splitter.split_text(text)

print(f"\n✅ Chunking complete!")
print(f"   Total chunks created : {len(chunks)}")
print(f"   Avg chunk size       : {sum(len(c) for c in chunks) // len(chunks)} chars")

# ── 4. Preview Chunks ─────────────────────────────────────────
print("\n" + "─" * 55)
print("📌 Sample — Chunk #1:")
print("─" * 55)
print(chunks[0])

print("\n" + "─" * 55)
print("📌 Sample — Chunk #2:")
print("─" * 55)
print(chunks[1])
print("─" * 55)

# ── 5. Save Chunks ────────────────────────────────────────────
output_file = "chunks.json"
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=2)

print(f"\n💾 All {len(chunks)} chunks saved → {output_file}")
print("\n✅ Step 1 Done! Run 02_create_embeddings.py next.\n")
