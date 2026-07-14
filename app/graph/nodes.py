# Graph Nodes - to be implemented
import structlog
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

from app.config import settings
from app.graph.state import GraphState
from app.services.retrieve import retrieve_and_rerank

logger = structlog.get_logger()

# 1. Initialize our LLM (Gemini 1.5 Flash) using the Google API Key
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=settings.google_api_key,
    temperature=0.0 # Temperature 0 ensures the output is deterministic and factual
)

# 2. Define the Pydantic schema for the Document Relevance Evaluator
class GradeDocuments(BaseModel):
    """Binary score to check if documents are sufficient to answer the question."""
    binary_score: str = Field(
        description="Are the documents sufficient to fully answer the question? Answer 'yes' or 'no'"
    )

# Create a structured LLM by binding our schema
structured_llm_grader = llm.with_structured_output(GradeDocuments)


# ------------------- NODES -------------------

def retrieve_node(state: GraphState) -> dict:
    """
    Node to retrieve documents from LanceDB based on the query.
    """
    query = state["query"]
    logger.info("Executing Retrieve Node", query=query)
    
    # Fetch and rerank documents
    documents = retrieve_and_rerank(query, limit=10, top_k=4)
    
    # Appends "retrieve" to the list of steps executed
    steps = state.get("steps", []) + ["retrieve"]
    
    # Return updates to the state
    return {"documents": documents, "steps": steps}


def grade_documents_node(state: GraphState) -> dict:
    """
    Node to evaluate if the retrieved documents are sufficient to answer the query.
    """
    query = state["query"]
    documents = state["documents"]
    logger.info("Executing Grade Documents Node", document_count=len(documents))
    
    steps = state.get("steps", []) + ["grade_documents"]

    if not documents:
        logger.info("No documents to grade. Marking as insufficient.")
        return {"sufficient": False, "steps": steps}

    # Concatenate all retrieved document texts into a single context string
    context = "\n\n".join([doc["text"] for doc in documents])

    # System instruction prompting the model to perform a binary relevance assessment
    grader_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an objective auditor assessing if a set of retrieved documents contains "
                   "the necessary information to answer a user's question.\n"
                   "You must answer strictly 'yes' if the documents contain the facts needed to answer the question, "
                   "or 'no' if they do not contain the answer."),
        ("human", "Retrieved Documents:\n{context}\n\nUser Question: {query}")
    ])

    # Format prompt and invoke the structured LLM
    prompt_value = grader_prompt.format_prompt(context=context, query=query)
    grade = structured_llm_grader.invoke(prompt_value)
    
    # Strip whitespace and convert response to lowercase for robust evaluation
    score = grade.binary_score.strip().lower()
    
    logger.info("Document grading result", score=score)
    sufficient = (score == "yes")

    return {"sufficient": sufficient, "steps": steps}


def generate_answer_node(state: GraphState) -> dict:
    """
    Node to generate a factual answer using Gemini, or return a refusal if context is insufficient.
    """
    query = state["query"]
    documents = state["documents"]
    sufficient = state["sufficient"]
    logger.info("Executing Generate Answer Node", sufficient=sufficient)

    steps = state.get("steps", []) + ["generate_answer"]

    # If the evaluator decided the context was insufficient, do not call the LLM generator
    if not sufficient:
        logger.info("Context was marked insufficient. Returning standard refusal.")
        answer = "I am sorry, but I do not have enough information in the database to answer your question."
        return {"answer": answer, "steps": steps}

    # Build the context string
    context = "\n\n".join([doc["text"] for doc in documents])

    # Prompt for grounded question answering
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful Q&A assistant. You must answer the user's question using ONLY the provided "
                   "retrieved documents context. If the answer is not in the context, do not make anything up.\n"
                   "Context:\n{context}"),
        ("human", "Question: {query}")
    ])

    prompt_value = qa_prompt.format_prompt(context=context, query=query)
    response = llm.invoke(prompt_value)
    
    return {"answer": response.content, "steps": steps}
