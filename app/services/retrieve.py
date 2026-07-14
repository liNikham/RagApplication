# Retrieval service - to be implemented
import structlog
from sentence_transformers import CrossEncoder

from app.config import settings
from app.database import get_db
# Import our already loaded embedding model to vectorize the search query
from app.services.ingest import embed_model

logger = structlog.get_logger()

# Load the local Cross-Encoder reranking model globally
# This model scores query-document pairs on how relevant the document is to the query
rerank_model = CrossEncoder(settings.rerank_model_name)

def retrieve_and_rerank(query: str, limit: int = 10, top_k: int = 4) -> list[dict]:
    """
    Retrieves candidate documents from LanceDB and reranks them using a Cross-Encoder.
    Returns the top_k most relevant documents.
    """
    logger.info("Starting retrieval and reranking", query=query)
    
    db = get_db()
    table_name = "documents"

    # If no files have been ingested yet, return an empty list
    if table_name not in db.table_names():
        logger.warning("Search table does not exist yet. No documents ingested.")
        return []

    # 1. Vectorize the user's query
    query_vector = embed_model.encode(query, show_progress_bar=False).tolist()

    # 2. Retrieve top 'limit' candidates from LanceDB using vector search
    table = db.open_table(table_name)
    # .search() compares query_vector to the stored 'vector' fields
    raw_results = table.search(query_vector).limit(limit).to_list()

    if not raw_results:
        logger.info("No documents found in vector search.")
        return []

    logger.info("Retrieved candidates from LanceDB", count=len(raw_results))

    # 3. Create pairs of [query, document_text] for the Cross-Encoder
    # The CrossEncoder expects inputs like: [["What is capital of France?", "Paris is capital of France"]]
    pairs = [[query, doc["text"]] for doc in raw_results]

    # 4. Predict relevance scores (returns list of floats)
    scores = rerank_model.predict(pairs)

    # 5. Attach scores to documents
    for doc, score in zip(raw_results, scores):
        doc["rerank_score"] = float(score)

    # 6. Sort documents by score in descending order (highest score first)
    reranked_results = sorted(raw_results, key=lambda x: x["rerank_score"], reverse=True)

    # 7. Select top_k results
    final_results = reranked_results[:top_k]
    
    logger.info(
        "Reranking completed",
        top_score=final_results[0]["rerank_score"] if final_results else None,
        returned_count=len(final_results)
    )

    return final_results
