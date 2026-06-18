from fastapi import FastAPI, UploadFile, File, HTTPException, status
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from typing import List, Dict, Any
import logging

from app.config import settings
from app.pdf_processor import extract_and_chunk_pdf
from app.vector_store import get_vector_store
from app.rag_service import generate_answer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan manager to pre-load embedding model and initialize ChromaDB."""
    logger.info("Starting Research Paper RAG Service...")
    
    # Pre-initialize vector store so embedding model download begins immediately on startup
    try:
        get_vector_store()
        logger.info("Embedding model pre-loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to initialize vector store / load embedding model: {e}")
        logger.warning("The application will initialize the model lazily upon the first request.")
        
    yield
    logger.info("Shutting down Research Paper RAG Service...")

from fastapi.openapi.utils import get_openapi

app = FastAPI(
    title="Research Paper RAG API",
    description="A simple backend-only API for uploading research papers and querying them with citations.",
    version="1.0.0",
    lifespan=lifespan
)

def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    openapi_schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    
    # Fix Swagger UI rendering file upload fields as plain text inputs in OpenAPI 3.1.0
    schemas = openapi_schema.get("components", {}).get("schemas", {})
    for schema in schemas.values():
        properties = schema.get("properties", {})
        for prop in properties.values():
            if prop.get("contentMediaType") == "application/octet-stream":
                prop["format"] = "binary"
                del prop["contentMediaType"]
            elif prop.get("type") == "array" and isinstance(prop.get("items"), dict):
                item = prop["items"]
                if item.get("contentMediaType") == "application/octet-stream":
                    item["format"] = "binary"
                    del item["contentMediaType"]
                    
    app.openapi_schema = openapi_schema
    return app.openapi_schema

app.openapi = custom_openapi

# Request and Response schemas
class QueryRequest(BaseModel):
    query: str = Field(..., description="The question to ask about the uploaded research papers.")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of source chunks to retrieve for context.")

class SourceMetadata(BaseModel):
    source: str
    page: int
    text: str
    distance: float

class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceMetadata]

@app.get("/", tags=["General"])
async def root():
    """Welcome and status endpoint."""
    has_key = bool(settings.openai_api_key) and not settings.openai_api_key.startswith("your_")
    return {
        "message": "Welcome to the Research Paper RAG API!",
        "status": "ready" if has_key else "OpenAI Key Missing",
        "docs_url": "/docs",
        "openai_configured": has_key,
        "embedding_model": settings.embedding_model,
        "chroma_db_dir": settings.chroma_db_dir
    }

@app.post(
    "/upload", 
    status_code=status.HTTP_201_CREATED,
    tags=["Ingestion"],
    summary="Upload research papers (PDFs)"
)
async def upload_papers(files: list[UploadFile] = File(..., description="PDF files to process and index.")):
    """
    Upload one or more PDF files. The API extracts text, chunks it, 
    generates embeddings, and indexes them in ChromaDB.
    """
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, 
            detail="No files uploaded."
        )
        
    results = []
    db = get_vector_store()
    
    for file in files:
        if not file.filename.lower().endswith(".pdf"):
            logger.warning(f"Skipping file {file.filename}: Not a PDF.")
            results.append({
                "filename": file.filename,
                "status": "skipped",
                "reason": "File must be a PDF."
            })
            continue
            
        try:
            logger.info(f"Processing uploaded file: {file.filename}")
            file_bytes = await file.read()
            
            # Process & chunk PDF
            chunks = extract_and_chunk_pdf(file_bytes, file.filename)
            
            if not chunks:
                results.append({
                    "filename": file.filename,
                    "status": "skipped",
                    "reason": "No readable text extracted from PDF."
                })
                continue
                
            # Add to Vector store
            db.add_documents(chunks)
            
            results.append({
                "filename": file.filename,
                "status": "success",
                "chunks_count": len(chunks)
            })
            
        except Exception as e:
            logger.error(f"Error processing file {file.filename}: {e}")
            results.append({
                "filename": file.filename,
                "status": "error",
                "reason": str(e)
            })
            
    return {
        "message": "Upload processing completed.",
        "results": results
    }

@app.post(
    "/query", 
    response_model=QueryResponse,
    tags=["Query"],
    summary="Ask a question about uploaded papers"
)
async def query_rag(payload: QueryRequest):
    """
    Takes a query string, retrieves the top_k most similar chunks, 
    and uses OpenAI GPT-4o-mini to synthesize a response with page citations.
    """
    try:
        result = generate_answer(payload.query, top_k=payload.top_k)
        return result
    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred during query generation: {str(e)}"
        )

@app.get("/papers", tags=["Management"], summary="List all indexed papers")
async def list_papers():
    """Returns a list of unique names of all research papers indexed in the database."""
    try:
        db = get_vector_store()
        papers = db.list_uploaded_papers()
        return {"papers": papers}
    except Exception as e:
        logger.error(f"Error listing papers: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve paper list: {str(e)}"
        )

@app.delete("/reset", tags=["Management"], summary="Clear all papers from database")
async def reset_database():
    """Wipes the ChromaDB collections. All indexes and files are cleared."""
    try:
        db = get_vector_store()
        db.clear_database()
        return {"message": "Database collection has been wiped and reset successfully."}
    except Exception as e:
        logger.error(f"Error resetting database: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to reset database: {str(e)}"
        )
