from config import GEMINI_API_KEY, GEMINI_MODEL

def answer_question(question, retrieved_chunks):
    context = "\n\n".join(
        f"[Page {c['page']} | Chunk {c['id']}]\n{c['text']}"
        for c in retrieved_chunks
    )
    if not GEMINI_API_KEY:
        return (
            "Gemini API key is not configured. Retrieved context is shown below; "
            "set GEMINI_API_KEY in .env to enable a generated answer.\n\n" + context
        )
    try:
        from google import genai
        client = genai.Client(api_key=GEMINI_API_KEY)
        prompt = f"""You are a careful document question-answering assistant.
Answer only from the supplied context. If the answer is not present, say:
"I could not find this information in the provided PDF."
Do not use outside knowledge. Cite every factual claim with [Page N].

CONTEXT:
{context}

QUESTION: {question}
ANSWER:"""
        response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        return response.text or "The model returned an empty answer."
    except Exception as exc:
        return f"Gemini request failed ({type(exc).__name__}: {exc}). Retrieved context:\n{context}"
