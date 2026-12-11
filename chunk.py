from config import CHUNK_SIZE, CHUNK_OVERLAP

def make_chunks(pages, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    for page in pages:
        words = page["text"].split()
        if not words:
            continue
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            text = " ".join(words[start:end]).strip()
            if text:
                chunks.append({
                    "id": f"p{page['page']}_c{len(chunks)+1}",
                    "text": text,
                    "page": page["page"],
                    "source": "PDF"
                })
            if end == len(words):
                break
            start = max(end - overlap, start + 1)
    return chunks
