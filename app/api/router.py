# API Router - to be implemented
import os
import shutil
import tempfile
import structlog
from fastapi import APIRouter, UploadFile, File, HTTPException

from app.api.schemas import QueryRequest, QueryResponse, IngestResponse
from app.graph.workflow import graph
from app.services.ingest import ingest_file

logger = structlog.get_logger()

# 1. Initialize the API Router
router = APIRouter()

@router.post("/query", response_model=QueryResponse)
def query_knowledge_base(request: QueryRequest) -> QueryResponse:
    """
    Query the Document Q&A system.
    Runs the query through the LangGraph workflow to retrieve context and generate a response.
    """
    logger.info("Received query request", query=request.query)
    
    try:
        # Run the compiled LangGraph workflow
        # The input matches our GraphState schema's initial fields
        result = graph.invoke({
            "query": request.query,
            "documents": [],
            "answer": "",
            "sufficient": False,
            "steps": []
        })
        
        # Build the structured API response
        return QueryResponse(
            answer=result["answer"],
            steps=result["steps"],
            documents=result["documents"]
        )
    except Exception as e:
        logger.error("Error executing query workflow", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to execute Q&A workflow.")


@router.post("/ingest", response_model=IngestResponse)
async def ingest_uploaded_document(file: UploadFile = File(...)) -> IngestResponse:
    """
    Upload a document (.txt, .md, .pdf) to ingest it into the LanceDB vector store.
    """
    logger.info("Received file upload request", filename=file.filename)

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".txt", ".md", ".pdf"]:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file format: {ext}. Only .txt, .md, and .pdf are allowed."
        )

    # Create a temporary file on disk to write the upload stream
    temp_dir = tempfile.gettempdir()
    temp_path = os.path.join(temp_dir, file.filename)
    
    try:
        # Stream the uploaded bytes into the local temporary file
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Call our ingestion service
        ingest_result = ingest_file(temp_path)
        
        return IngestResponse(
            filename=ingest_result["filename"],
            chunks_ingested=ingest_result["chunks_ingested"],
            status=ingest_result["status"]
        )
        
    except Exception as e:
        logger.error("Failed to ingest document", filename=file.filename, error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to ingest document: {str(e)}")
        
    finally:
        # Clean up: delete the temporary file from the operating system's temp folder
        if os.path.exists(temp_path):
            os.remove(temp_path)
            logger.info("Temporary ingestion file cleaned up", path=temp_path)
