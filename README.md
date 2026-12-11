# Image-to-Text RAG Project

A beginner-friendly Retrieval-Augmented Generation (RAG) project for scanned/image-based PDFs.

## What it does
1. Opens a PDF using PyMuPDF.
2. Uses OCR (Tesseract) on image/scanned pages; uses embedded text when available.
3. Cleans extracted text.
4. Splits text into overlapping chunks.
5. Creates sentence-transformer embeddings.
6. Stores vectors in ChromaDB.
7. Retrieves relevant chunks with BM25 + dense search + Reciprocal Rank Fusion.
8. Optionally asks Gemini to answer only from retrieved PDF context and cite page numbers.
9. Evaluates retrieval with Hit Rate@K and MRR.

> Evaluation measures retrieval only. It does not claim to measure answer correctness or faithfulness.

## 1. Requirements
- Python 3.10+
- Tesseract OCR installed on your computer
- Internet connection for first-time model download
- Gemini API key is optional

### macOS
```bash
brew install tesseract
```
Check:
```bash
tesseract --version
```

### Windows
Install Tesseract OCR and add its installation folder to PATH. Then check `tesseract --version`.

### Ubuntu/Debian
```bash
sudo apt update
sudo apt install tesseract-ocr
```

## 2. Setup
Open terminal in this project folder:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Windows activation:
```powershell
.venv\Scripts\activate
```

## 3. Add your PDF
Put your scanned/image PDF in `data/`. Default filename:
`data/sample_image_only_handbook.pdf`

Or copy `.env.example` to `.env` and set:
```env
PDF_PATH=data/your_file.pdf
```
The PDF can contain scanned pages, photos, or normal text pages.

## 4. Optional Gemini setup
Copy `.env.example` to `.env` and add your Gemini API key:
```env
GEMINI_API_KEY=your_key_here
```
Without a key, retrieval still works and the app prints retrieved context instead of generating an LLM answer.

## 5. Run
Build the index and see the detailed 8-step pipeline:
```bash
python main.py index
```
Ask a question:
```bash
python main.py ask "What is the leave policy?"
```
Run retrieval evaluation:
```bash
python main.py evaluate
```

## 6. Important notes
- The first run downloads the embedding model and can take time.
- OCR quality depends on PDF resolution, scan quality, language and page layout.
- Default OCR language is English. For Hindi OCR, install Tesseract Hindi language data and adapt `pytesseract.image_to_string(..., lang="eng+hin")`.
- `chroma_db/` is recreated when indexing, so it stores the latest run.
- Edit `data/golden_test_set.csv` to match your own PDF. `expected_page` must be the page where the answer is found.
- Keep `.env` private; never upload API keys to GitHub.
# Image-to-Text--RAG
