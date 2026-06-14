# ============================================================
# 04_query_gradio.py
# RAG Series - Chapter 6 | Step 4: Query via Gradio
# Gradio chatbot that takes a user question, converts it
# to an embedding, searches Pinecone, refines with GPT-4.1 mini,
# and shows the final answer
# ============================================================

import os

import gradio as gr
from openai import OpenAI
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

# ── CONFIG — Replace with your values 
PINECONE_API_KEY = ""   # 🔑 paste your key here
OPENAI_API_KEY   = ""   # 🔑 paste your key here or set env var
INDEX_NAME       = "ml-docs-index"
TOP_K            = 3    # how many results to return
LLM_MODEL        = "gpt-4.1-mini"

# ── Load Model + Connect to Pinecone 
print("=" * 55)
print("  RAG Pipeline | Step 4: Query via Gradio")
print("=" * 55)

print("\n🤖 Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")
print("✅ Model loaded!")

print("\n🔗 Connecting to Pinecone...")
pc    = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(INDEX_NAME)
print("✅ Pinecone connected!")

print("\n🧠 Initializing OpenAI client...")
openai_client = OpenAI(api_key=OPENAI_API_KEY)
print(f"✅ OpenAI ready! Model: {LLM_MODEL}")
print("\n🚀 Launching Gradio app...\n")


def refine_with_llm(query: str, matches) -> str:
    """Pass retrieved chunks + user query to GPT-4.1 mini for a refined answer."""
    context = "\n\n".join(
        f"[Source {i} | score: {match.score:.4f}]\n{match.metadata.get('text', '').strip()}"
        for i, match in enumerate(matches, start=1)
    )

    response = openai_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful machine learning tutor. "
                    "Answer the user's question using only the provided context. "
                    "If the context does not contain enough information, say so clearly. "
                    "Write a clear, concise, well-structured answer in plain language if there is no context provided."
                    "If the context is provided, use it to answer the question."
                    "If the context is not provided, say that you don't know the answer."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{query}\n\n"
                    f"Retrieved context:\n{context}\n\n"
                    "Provide a refined answer based on the context above."
                ),
            },
        ],
        temperature=0.3,
    )

    return response.choices[0].message.content.strip()


# ── Search Function 
def search_pinecone(query: str) -> str:
    """
    1. Convert user query → embedding
    2. Search Pinecone with that embedding
    3. Refine the retrieved context with GPT-4.1 mini
    4. Return the refined answer to the UI
    """
    if not query.strip():
        return "⚠️ Please enter a question."

    if OPENAI_API_KEY == "YOUR_OPENAI_API_KEY":
        return "⚠️ Please set your OPENAI_API_KEY in the script or as an environment variable."

    # Step A — embed the query
    query_vector = model.encode(query).tolist()

    # Step B — search Pinecone
    results = index.query(
        vector = query_vector,
        top_k = TOP_K,
        include_metadata = True
    )

    if not results.matches:
        return "❌ No results found. Make sure you have upserted data first."

    # Step C — refine with LLM before showing in UI
    try:
        refined_answer = refine_with_llm(query, results.matches)
    except Exception as e:
        return f"❌ OpenAI request failed: {e}"

    output = f"🔍  Query: {query}\n"
    output += "=" * 50 + "\n\n"
    output += f"🤖  Refined Answer ({LLM_MODEL}):\n\n"
    output += refined_answer

    return output


# ── Gradio Interface 
with gr.Blocks(title="RAG Search — ML Docs") as demo:

    gr.Markdown("""
    # 🤖 RAG Search — Machine Learning Docs
    **Chapter 6 of RAG Series** | Pinecone retrieval + GPT-4.1 mini refinement
    
    Type any Machine Learning question below. The app retrieves relevant chunks from Pinecone,
    then GPT-4.1 mini refines them into a clear answer.
    """)

    with gr.Row():
        with gr.Column():
            query_input = gr.Textbox(
                placeholder = "e.g. What is gradient descent?",
                label       = "🔎 Your Question",
                lines       = 2
            )
            search_btn = gr.Button("Ask RAG Assistant 🚀", variant="primary")

        with gr.Column():
            result_output = gr.Textbox(
                label = "🤖 Refined Answer",
                lines = 18
            )

    # Example queries
    gr.Examples(
        examples = [
            ["What is supervised learning?"],
            ["How does gradient descent work?"],
            ["What is overfitting in machine learning?"],
            ["Explain decision trees"],
            ["What is cross validation?"],
        ],
        inputs = query_input
    )

    # Button click → search
    search_btn.click(
        fn      = search_pinecone,
        inputs  = query_input,
        outputs = result_output
    )

    # Also trigger on Enter key
    query_input.submit(
        fn      = search_pinecone,
        inputs  = query_input,
        outputs = result_output
    )

demo.launch(share=True)
