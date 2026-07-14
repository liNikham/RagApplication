import os
import structlog
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.database import get_db

logger = structlog.get_logger()

# Load the local embedding model globally
# This model converts text into 384-dimensional vector embeddings
embed_model = SentenceTransformer(settings.embed_model_name)

def load_file(file_path: str) -> str:
    """
    Reads a file and returns its clean text content.
    Supports .txt, .md, and .pdf formats.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        logger.info("Parsing PDF file", file_path=file_path)
        reader = PdfReader(file_path)
        pages_text = [page.extract_text() for page in reader.pages if page.extract_text()]
        return "\n".join(pages_text)
    
    elif ext in [".txt", ".md"]:
        logger.info("Reading text file", file_path=file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    
    else:
        raise ValueError(f"Unsupported file format: {ext}")

def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> list[str]:
    """
    Splits text into smaller overlapping chunks using LangChain's splitter.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len
    )
    return splitter.split_text(text)

def ingest_file(file_path: str) -> dict:
    """
    Loads, chunks, embeds, and saves a file's content into LanceDB.
    """
    filename = os.path.basename(file_path)
    logger.info("Starting file ingestion", filename=filename)

    # 1. Load the raw text
    text_content = load_file(file_path)
    if not text_content.strip():
        raise ValueError("File is empty or contains no extractable text.")

    # 2. Split text into chunks
    chunks = chunk_text(text_content)
    logger.info("Text successfully chunked", filename=filename, total_chunks=len(chunks))

    # 3. Generate embeddings for all chunks in a batch (much faster than one-by-one)
    embeddings = embed_model.encode(chunks, show_progress_bar=False)

    # 4. Prepare data for LanceDB
    db_records = []
    for i, (chunk, vector) in enumerate(zip(chunks, embeddings)):
        db_records.append({
            "vector": vector.tolist(), # Convert numpy array to standard list
            "text": chunk,
            "source": filename,
            "chunk_id": f"{filename}_{i}"
        })

    # 5. Save to LanceDB
    db = get_db()
    table_name = "documents"
    
    if table_name in db.table_names():
        # Table exists, append the new records
        table = db.open_table(table_name)
        table.add(db_records)
        logger.info("Appended records to existing table", table=table_name, filename=filename)
    else:
        # Table doesn't exist, create it and write initial records
        db.create_table(table_name, data=db_records)
        logger.info("Created new table and stored records", table=table_name, filename=filename)

    return {
        "filename": filename,
        "chunks_ingested": len(chunks),
        "status": "success"
    }
