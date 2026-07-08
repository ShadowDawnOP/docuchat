import logging
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "docuchat_chunks"


def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def get_chroma_collection(persist_directory: Path):
    client = chromadb.PersistentClient(path=str(persist_directory))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks_to_collection(
    chunks: list[dict],
    source_filename: str,
    collection,
    model: SentenceTransformer,
) -> int:

    if not chunks:
        logger.warning("No chunks provided for %s — nothing to store.", source_filename)
        return 0

    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(texts).tolist()

    ids = [f"{source_filename}::{chunk['chunk_id']}" for chunk in chunks]
    metadatas = [
        {"source": source_filename, "page_number": chunk["page_number"]}
        for chunk in chunks
    ]

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=texts,
        metadatas=metadatas,
    )

    logger.info("Stored %d chunks from %s.", len(chunks), source_filename)
    return len(chunks)

def retrieve_relevant_chunks(
    query: str,
    collection,
    model: SentenceTransformer,
    top_k: int = 4,
) -> list[dict]:
    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for doc, meta, distance in zip(documents, metadatas, distances):
        similarity_score = 1 - distance
        retrieved.append({
            "text": doc,
            "source": meta["source"],
            "page_number": meta["page_number"],
            "similarity_score": similarity_score,
        })

    return retrieved


if __name__ == "__main__":
    import sys
    sys.path.append(str(Path(__file__).resolve().parent))
    from ingest import extract_text_by_page, chunk_text_by_page

    if len(sys.argv) < 2:
        print("Usage: python backend/retrieve.py <path-to-pdf> [query]")
        sys.exit(1)

    pdf_path = Path(sys.argv[1])
    project_root = Path(__file__).resolve().parent.parent
    chroma_dir = project_root / "chroma_db"

    print("Loading embedding model...")
    model = get_embedding_model()

    print("Opening ChromaDB collection...")
    collection = get_chroma_collection(chroma_dir)

    print(f"Extracting and chunking {pdf_path.name}...")
    pages = extract_text_by_page(pdf_path)
    chunks = chunk_text_by_page(pages, chunk_size=500, chunk_overlap=50)

    print(f"Embedding and storing {len(chunks)} chunks...")
    add_chunks_to_collection(chunks, pdf_path.name, collection, model)
    print(f"Collection now contains {collection.count()} total chunks.\n")

    query = sys.argv[2] if len(sys.argv) > 2 else "What does the document say about chunking?"
    print(f"--- Query: {query!r} ---")
    results = retrieve_relevant_chunks(query, collection, model, top_k=3)

    for i, result in enumerate(results, start=1):
        print(f"\n[{i}] score={result['similarity_score']:.3f}  "
              f"source={result['source']}  page={result['page_number']}")
        print(f"    {result['text'][:100]}")