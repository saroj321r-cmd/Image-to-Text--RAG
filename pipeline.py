from collections import Counter
from config import PDF_PATH, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K
from load_extract import extract_pdf
from clean import clean_pages
from chunk import make_chunks
from embed import get_model, embed_texts
from retrieve import HybridRetriever
from generate import answer_question

def build_pipeline(verbose=True):
    print("=" * 72)
    print("IMAGE-TO-TEXT RAG | COMPLETE PIPELINE")
    print("=" * 72)
    print("\nSTEP 0 | RUN INFO")
    print(f"PDF file       : {PDF_PATH}")
    print(f"Chunk size     : {CHUNK_SIZE} words")
    print(f"Chunk overlap  : {CHUNK_OVERLAP} words")
    print(f"Top K          : {TOP_K}")
    print("\nSTEP 1 | LOAD & EXTRACT (IMAGE TO TEXT)")
    pages = extract_pdf()
    print(f"Extracted pages: {len(pages)}")
    print("\nSTEP 2 | CLEAN")
    before = sum(len(p["text"]) for p in pages)
    cleaned = clean_pages(pages)
    after = sum(len(p["text"]) for p in cleaned)
    print(f"Characters before cleaning: {before}")
    print(f"Characters after cleaning : {after}")
    print(f"Cleaned pages             : {len(cleaned)}")
    if cleaned:
        print("Sample cleaned text:")
        print(cleaned[0]["text"][:350] + ("..." if len(cleaned[0]["text"]) > 350 else ""))
    print("\nSTEP 3 | CHUNK")
    chunks = make_chunks(cleaned)
    print(f"Chunking strategy: fixed word windows (overlap)")
    print(f"Chunk size       : {CHUNK_SIZE} | overlap: {CHUNK_OVERLAP}")
    print(f"Total chunks     : {len(chunks)}")
    for c in chunks[:3]:
        print(f"  {c['id']} | page {c['page']} | {len(c['text'].split())} words")
        print(f"    {c['text'][:180]}...")
    if not chunks:
        raise ValueError("No text was extracted. Check the PDF and Tesseract OCR installation.")
    print("\nSTEP 4 | EMBED")
    model = get_model()
    sample_vec = embed_texts([chunks[0]["text"]])[0]
    print(f"Embedding model : {model.__class__.__name__}")
    print(f"Embedding dim   : {len(sample_vec)}")
    print(f"Vectors created : {len(chunks)}")
    print("\nSTEP 5 | VECTOR STORE")
    retriever = HybridRetriever(chunks)
    print(f"Vector DB       : ChromaDB")
    print(f"Collection      : image_rag_handbook")
    print(f"Stored chunks   : {len(chunks)}")
    print("\nSTEP 6 | RETRIEVAL")
    print("Retrieval       : BM25 + Dense + Reciprocal Rank Fusion (RRF)")
    return {"pages": cleaned, "chunks": chunks, "retriever": retriever}

def ask_with_pipeline(question, pipeline):
    results = pipeline["retriever"].hybrid_search(question, TOP_K)
    print("\nSTEP 7 | ANSWER")
    print(f"Question: {question}")
    print("\nRetrieved context:")
    for c in results:
        print(f"  - Page {c['page']} | {c['id']} | {c['text'][:160]}...")
    answer = answer_question(question, results)
    print("\nAnswer:")
    print(answer)
    return answer, results
