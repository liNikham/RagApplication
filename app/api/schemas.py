# API Schemas - to be implemented
from pydantic import BaseModel, Field
from typing import List, Dict, Any

class QueryRequest(BaseModel):
    """
    Schema for incoming Q&A search queries.
    """
    query: str = Field(
        ..., 
        description="The question to ask the knowledge base.",
        min_length=3 # Prevents empty or too-short searches
    )

class QueryResponse(BaseModel):
    """
    Schema for the final answer response.
    """
    answer: str = Field(..., description="The generated response from the assistant.")
    steps: List[str] = Field(..., description="The sequence of agent nodes executed.")
    documents: List[Dict[str, Any]] = Field(
        ..., 
        description="The list of document chunks used as context."
    )

class IngestResponse(BaseModel):
    """
    Schema for the response after document ingestion.
    """
    filename: str = Field(..., description="The name of the ingested file.")
    chunks_ingested: int = Field(..., description="The number of parsed text chunks.")
    status: str = Field(..., description="The outcome status of the ingestion operation.")
