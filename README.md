# DocuChat

A retrieval-augmented question-answering tool. Upload PDFs, ask questions in
plain language, get answers grounded in the document with source citations —
not a hallucinated guess.

## Status

In active development. See `eval/` for accuracy results once available.

## Setup

​```bash
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt

copy .env.example .env
# then edit .env and add your real GEMINI_API_KEY
​```

## Project layout

- `backend/ingest.py` — PDF parsing and text chunking
- `backend/retrieve.py` — embeddings and vector similarity search
- `backend/generate.py` — grounded prompt construction and LLM calls
- `backend/app.py` — FastAPI endpoints (`/upload`, `/query`)
- `frontend/streamlit_app.py` — chat UI
- `eval/` — hand-built test set and accuracy measurement
- `config.py` — all tunable values (chunk size, top-k, model names)