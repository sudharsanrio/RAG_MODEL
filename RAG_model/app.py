from ingestion.loader import load_pdf
from ingestion.chunker import chunk_text
from ingestion.embedder import create_embeddings, model
from vector_store.vectordb import create_faiss_index
from retriever.retriever import retrieve
from generator.generator import generate_answer
from config import DATA_PATH

print("Loading document...")

text = load_pdf(DATA_PATH)

print("Chunking...")
chunks = chunk_text(text)

print("Creating embeddings...")
embeddings = create_embeddings(chunks)

print("Building vector database...")
index = create_faiss_index(embeddings)

print("✅ RAG System Ready!\n")

while True:
    query = input("Ask a question (type 'exit' to quit): ")

    if query.lower() == "exit":
        break

    retrieved_chunks = retrieve(query, model, index, chunks)
    context = "\n".join(retrieved_chunks)

    answer = generate_answer(query, context)

    print("\n💡 Answer:\n", answer)