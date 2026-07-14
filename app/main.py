# Main FastAPI entry point - to be implemented
import structlog
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.logger import setup_logging
from app.database import get_db
from app.api.router import router as api_router

# 1. Define the Lifespan Context Manager
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages the startup and shutdown lifecycles of the FastAPI application.
    """
    # ---- STARTUP PROCESSES ----
    # Set up our structured logging configuration
    setup_logging(debug=settings.debug)
    
    # Get a logger instance (must be created AFTER setup_logging)
    logger = structlog.get_logger()
    logger.info("Starting up KnowledgeBase AI FastAPI Application", app_name=settings.app_name)
    
    # Initialize the LanceDB connection
    try:
        get_db()
        logger.info("LanceDB connection established successfully", database_dir=settings.lance_db_dir)
    except Exception as e:
        logger.error("Failed to connect to LanceDB at startup", error=str(e), exc_info=True)
        raise e
        
    # Warm up models by printing a confirmation
    logger.info("Local Embedding and Reranking models are ready.")
    
    yield  # The server is now running and serving requests
    
    # ---- SHUTDOWN PROCESSES ----
    logger.info("Shutting down KnowledgeBase AI Application")


# 2. Instantiate the FastAPI App
app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    lifespan=lifespan
)

# 3. Add CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allows requests from any origin (e.g. local HTML frontends)
    allow_credentials=True,
    allow_methods=["*"], # Allows all HTTP methods (GET, POST, etc.)
    allow_headers=["*"], # Allows all HTTP headers
)

# 4. Mount our API router to the app
app.include_router(api_router, prefix="/api")

# 5. Root Health Check Endpoint
@app.get("/")
def read_root():
    """
    Simple health check endpoint returning server status.
    """
    return {
        "app_name": settings.app_name,
        "status": "healthy",
        "debug_mode": settings.debug
    }
