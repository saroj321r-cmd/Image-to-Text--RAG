import re

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\x0c", " ").replace("ﬁ", "fi").replace("ﬂ", "fl")
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[\x00-\x08\x0b\x0e-\x1f]", "", text)
    return text.strip()

def clean_pages(pages):
    result = []
    for page in pages:
        item = dict(page)
        item["text"] = clean_text(item.get("text", ""))
        result.append(item)
    return result
