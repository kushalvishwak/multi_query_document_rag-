"""
policy_api.py — FastAPI service for the Policy-Aware Agentic RAG Pipeline.

Endpoints
---------
POST /ingest                  — Upload a policy PDF and index it into ChromaDB
POST /query                   — Ask a question against the indexed policy documents
GET  /v1/models               — OpenAI-compatible model list (for Open WebUI)
POST /v1/chat/completions     — OpenAI-compatible chat endpoint (for Open WebUI)

Run
---
    .venv\\Scripts\\uvicorn.exe policy_api:app --reload --port 8000

Docs
----
    http://localhost:8000/docs      (Swagger UI)
    http://localhost:8000/redoc     (ReDoc)

Open WebUI setup
----------------
    Settings → Admin Panel → Connections → OpenAI API
    URL     : http://localhost:8000/v1
    API Key : none
"""

import os
import sys
import shutil
import time
import uuid
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.agents.policy_graph import PolicyRAGPipeline
from src.config.settings import settings
from src.utils.file_utils import ensure_directory

# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Agentic Multi-Document Policy Engine",
    description=(
        "LangGraph-powered multi-agent RAG pipeline for policy documents. "
        "Upload policy PDFs and query them with structured, citation-backed answers."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ensure_directory(settings.upload_directory)

# ── Shared pipeline instance (loaded once on startup) ─────────────────────────
# The pipeline holds the embedding model and ChromaDB connection in memory.
# Re-initialising per request would cost ~5-10 sec per call.

_pipeline: Optional[PolicyRAGPipeline] = None


def get_pipeline() -> PolicyRAGPipeline:
    global _pipeline
    if _pipeline is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="GROQ_API_KEY environment variable is not set.",
            )
        _pipeline = PolicyRAGPipeline(
            groq_api_key=api_key,
            model_name=settings.groq_model,
            top_k=5,
            min_score=0.1,
        )
    return _pipeline


# ── Response models ───────────────────────────────────────────────────────────

class IngestedFile(BaseModel):
    filename: str = Field(..., description="Name of the uploaded file")
    chunks: int   = Field(..., description="Number of chunks indexed from this file")


class IngestResponse(BaseModel):
    status:         str                = Field(..., description="'success' or 'partial'")
    indexed:        List[IngestedFile] = Field(..., description="Successfully indexed files")
    failed:         List[str]          = Field(..., description="Filenames that failed to index")
    total_files:    int                = Field(..., description="Total files received")
    total_chunks:   int                = Field(..., description="Total chunks indexed this call")


class QueryResponse(BaseModel):
    answer:           str        = Field(..., description="Structured policy answer")
    policy_citations: List[str]  = Field(..., description="Extracted Section/Clause references")
    sources:          List[str]  = Field(..., description="Source filenames used in the answer")
    chunk_count:      int        = Field(..., description="Number of relevant chunks used")
    is_hallucinated:  bool       = Field(..., description="True if hallucination was detected")
    logs:             List[str]  = Field(..., description="Full agent execution trace")


# ── Endpoint 1: POST /ingest ──────────────────────────────────────────────────

@app.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload and index a policy PDF",
    description=(
        "Upload a single policy PDF and index it into ChromaDB.\n\n"
        "- **First document**: set `reset=true` (default) to start with a clean collection.\n"
        "- **Additional documents**: call this endpoint again with `reset=false` to append "
        "to the existing collection without losing previously indexed files."
    ),
    tags=["Ingestion"],
)
async def ingest(
    file:        Annotated[UploadFile, File(description="A policy PDF file to upload and index")],
    policy_type: Annotated[str,  Form(description="HR Policy | IT / Cybersecurity | Finance | Legal / Compliance | General")] = "General",
    reset:       Annotated[bool, Form(description="True = wipe existing collection first (use for first doc); False = append to existing")] = True,
):
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No file provided.")

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"'{file.filename}' is not a PDF. Only .pdf files are accepted.",
        )

    pipeline = get_pipeline()

    save_path = Path(settings.upload_directory) / file.filename
    try:
        with open(save_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save file: {exc}",
        )

    try:
        result = pipeline.run(
            query="__index_only__",
            pdf_path=str(save_path),
            policy_type=policy_type,
            reset_collection=reset,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Pipeline error: {exc}",
        )

    if not result.get("ingest_done"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Indexing '{file.filename}' produced 0 chunks. Check the PDF has readable text.",
        )

    chunks = result.get("chunk_count", 0)
    return IngestResponse(
        status="success",
        indexed=[IngestedFile(filename=file.filename, chunks=chunks)],
        failed=[],
        total_files=1,
        total_chunks=chunks,
    )


# ── Endpoint 2: POST /query ───────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question:    str  = Field(..., min_length=3, description="The policy question to answer")
    policy_type: str  = Field("General", description="HR Policy | IT / Cybersecurity | Finance | Legal / Compliance | General")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "question": "Can employees work from home permanently?",
                    "policy_type": "HR Policy",
                }
            ]
        }
    }


@app.post(
    "/query",
    response_model=QueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Ask a question about indexed policy documents",
    description=(
        "Run the full agentic RAG pipeline: query expansion → retrieval → "
        "LLM grading → structured answer generation → hallucination check. "
        "Returns a structured policy answer with citations and source attribution."
    ),
    tags=["Query"],
)
async def query(request: QueryRequest):
    pipeline = get_pipeline()

    # Check there is something indexed
    try:
        doc_count = pipeline.index_builder.vector_store.collection.count()
    except Exception:
        doc_count = 0

    if doc_count == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No documents are indexed. Call POST /ingest first.",
        )

    try:
        result = pipeline.run(
            query=request.question,
            pdf_path=None,
            policy_type=request.policy_type,
            reset_collection=False,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Pipeline error: {exc}",
        )

    # Extract unique source filenames from graded docs
    graded_docs = result.get("graded_docs", [])
    sources = list(
        dict.fromkeys(
            d["metadata"].get("source_file") or Path(d["metadata"].get("source", "")).name
            for d in graded_docs
            if d.get("metadata")
        )
    )

    return QueryResponse(
        answer=result.get("answer", ""),
        policy_citations=result.get("policy_citations", []),
        sources=sources,
        chunk_count=len(graded_docs),
        is_hallucinated=result.get("is_hallucinated", False),
        logs=result.get("logs", []),
    )


# ── Health check ──────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"], summary="Health check")
def health():
    doc_count = 0
    try:
        p = get_pipeline()
        doc_count = p.index_builder.vector_store.collection.count()
    except Exception:
        pass
    return {"status": "ok", "indexed_chunks": doc_count}


# ── OpenAI-compatible endpoints (for Open WebUI) ───────────────────────────────

@app.get(
    "/v1/models",
    tags=["Open WebUI"],
    summary="List available models (OpenAI-compatible)",
    description="Returns a fake model list so Open WebUI can discover the policy engine as a model.",
)
def list_models():
    """Open WebUI calls this on startup to populate the model selector."""
    return {
        "object": "list",
        "data": [
            {
                "id":         "policy-engine",
                "object":     "model",
                "created":    int(time.time()),
                "owned_by":   "local",
                "permission": [],
                "root":       "policy-engine",
                "parent":     None,
            }
        ],
    }


# ── Pydantic models for OpenAI chat format ─────────────────────────────────────

class ChatMessage(BaseModel):
    role:    str  = Field(..., description="'user', 'assistant', or 'system'")
    content: str  = Field(..., description="Message text")


class ChatCompletionRequest(BaseModel):
    model:    str             = Field("policy-engine")
    messages: List[ChatMessage] = Field(..., description="Conversation history")
    stream:   bool            = Field(False, description="Streaming not supported — always returns full response")

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "model": "policy-engine",
                "messages": [{"role": "user", "content": "Can employees work from home permanently?"}],
                "stream": False,
            }]
        }
    }


@app.post(
    "/v1/chat/completions",
    tags=["Open WebUI"],
    summary="Chat with the policy engine (OpenAI-compatible)",
    description=(
        "OpenAI-compatible chat endpoint consumed by Open WebUI. "
        "Extract the last user message, run the full agentic RAG pipeline, "
        "and return the answer wrapped in OpenAI chat.completion format."
    ),
)
async def chat_completions(request: ChatCompletionRequest) -> Dict[str, Any]:
    # ── Extract the latest user message ────────────────────────────────────
    user_messages = [m for m in request.messages if m.role == "user"]
    if not user_messages:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No user message found in the conversation.",
        )
    question = user_messages[-1].content.strip()

    # ── Check documents are indexed ─────────────────────────────────────────
    pipeline = get_pipeline()
    try:
        doc_count = pipeline.index_builder.vector_store.collection.count()
    except Exception:
        doc_count = 0

    if doc_count == 0:
        answer_text = (
            "No policy documents are indexed yet.\n\n"
            "Please upload a PDF first using the **POST /ingest** endpoint "
            "(available at http://localhost:8000/docs), then come back here to ask questions."
        )
        return _build_chat_response(answer_text, request.model)

    # ── Run the full agentic RAG pipeline ───────────────────────────────────
    try:
        result = pipeline.run(
            query=question,
            pdf_path=None,
            policy_type="General",   # Open WebUI doesn't pass policy_type; default to General
            reset_collection=False,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Pipeline error: {exc}",
        )

    answer = result.get("answer", "I could not generate an answer from the indexed documents.")

    # Append source citations as a footer if available
    citations = result.get("policy_citations", [])
    graded    = result.get("graded_docs", [])
    sources   = list(dict.fromkeys(
        d["metadata"].get("source_file") or Path(d["metadata"].get("source", "")).name
        for d in graded if d.get("metadata")
    ))

    if sources:
        answer += "\n\n---\n**Sources:** " + " · ".join(f"`{s}`" for s in sources)
    if citations:
        answer += "\n**References:** " + " · ".join(citations[:5])

    return _build_chat_response(answer, request.model)


def _build_chat_response(content: str, model: str) -> Dict[str, Any]:
    """Wrap a plain-text answer in the OpenAI chat.completion envelope."""
    return {
        "id":      f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object":  "chat.completion",
        "created": int(time.time()),
        "model":   model,
        "choices": [
            {
                "index":         0,
                "message":       {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens":     0,
            "completion_tokens": 0,
            "total_tokens":      0,
        },
    }
