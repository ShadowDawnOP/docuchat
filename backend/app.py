import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import asyncio
from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

sys.path.append(str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parent.parent))

import config
from ingest import extract_text_by_page, chunk_text_by_page, PDFExtractionError
from retrieve import (
    get_embedding_model,
    get_chroma_collection,
    add_chunks_to_collection,
    retrieve_relevant_chunks,
)
from generate import generate_answer_with_citations, LLMGenerationError

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

_resources = {}

MAX_UPLOAD_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading embedding model...")
    _resources["model"] = get_embedding_model()
    logger.info("Opening ChromaDB collection...")
    _resources["collection"] = get_chroma_collection(config.CHROMA_DB_DIR)
    yield
    _resources.clear()


app = FastAPI(title="DocuChat API", lifespan=lifespan)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception on %s %s", request.method, request.url)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred. Please try again."},
    )

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "documents_indexed": _resources["collection"].count(),
    }


class QueryRequest(BaseModel):
    question: str


class Citation(BaseModel):
    source: str
    page_number: int


class QueryResponse(BaseModel):
    answer: str
    answer_found: bool
    citations: list[Citation]


class UploadResponse(BaseModel):
    filename: str
    chunks_stored: int


@app.post("/upload", response_model=UploadResponse)
def upload_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_bytes = file.file.read()

    if len(file_bytes) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"File exceeds the {MAX_UPLOAD_SIZE_BYTES // (1024*1024)}MB upload limit.",
        )

    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    save_path = config.UPLOAD_DIR / file.filename
    with open(save_path, "wb") as f:
        f.write(file_bytes)

    try:
        pages = extract_text_by_page(save_path)
    except PDFExtractionError as e:
        raise HTTPException(status_code=422, detail=str(e))

    chunks = chunk_text_by_page(
        pages, chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    stored = add_chunks_to_collection(
        chunks, file.filename, _resources["collection"], _resources["model"]
    )

    return UploadResponse(filename=file.filename, chunks_stored=stored)


@app.post("/query", response_model=QueryResponse)
async def query_document(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    if _resources["collection"].count() == 0:
        return QueryResponse(
            answer="No documents have been uploaded yet. Please upload a PDF first.",
            answer_found=False,
            citations=[],
        )

    retrieved_chunks = retrieve_relevant_chunks(
        request.question,
        _resources["collection"],
        _resources["model"],
        top_k=config.TOP_K_RESULTS,
    )

    try:
        result = await asyncio.to_thread(
            generate_answer_with_citations,
            request.question,
            retrieved_chunks,
            config.GEMINI_API_KEY,
            config.LLM_MODEL_NAME,
            config.MAX_ANSWER_TOKENS,
        )
    except LLMGenerationError as e:
        raise HTTPException(status_code=502, detail=str(e))

    return QueryResponse(**result)