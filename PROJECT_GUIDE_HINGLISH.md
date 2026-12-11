# Project Guide (Hinglish)

## RAG ka simple meaning
RAG = Retrieval-Augmented Generation. Pehle system PDF se relevant information dhoondta hai (Retrieval), phir optional LLM us information ke basis par answer banata hai (Generation).

## Files ka kaam
- `load_extract.py`: PDF pages read karta hai. Scanned/image page ho to Tesseract OCR se image ko text me badalta hai.
- `clean.py`: OCR ke extra spaces, broken lines aur unwanted characters clean karta hai.
- `chunk.py`: bade text ko chhote overlapping parts me todta hai.
- `embed.py`: har chunk ko numbers ki vector list me convert karta hai (embedding).
- `retrieve.py`: BM25 keyword search aur dense vector search chalata hai; RRF dono rankings combine karta hai.
- `generate.py`: Gemini key ho to retrieved context se answer generate karta hai. Key na ho to context dikhata hai.
- `pipeline.py`: saare steps ko sequence me chalata hai.
- `evaluate.py`: expected page ke against retrieval Hit Rate@K aur MRR calculate karta hai.
- `main.py`: project ke commands ka entry point hai.

## Important terms
- OCR: image ke andar likhe text ko machine-readable text banana.
- Chunk: document ka chhota text section.
- Embedding: text ka numerical representation.
- Vector database: embeddings ko store aur similarity search karne ki jagah.
- BM25: keyword matching based retrieval.
- Dense retrieval: meaning/similarity based vector retrieval.
- RRF: multiple rankings ko combine karne ka method.
- Hit Rate@K: relevant page top K results me aaya ya nahi.
- MRR: relevant result kitni jaldi ranking me aaya.

## Commands
```bash
python main.py index
python main.py ask "your question"
python main.py evaluate
```
