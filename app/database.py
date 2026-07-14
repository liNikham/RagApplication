# Database module - to be implemented
import lancedb
from app.config import settings

# Global variable to hold our single database connection
_db_conn = None

def get_db() -> lancedb.DBConnection:
    """
    Returns a singleton LanceDB database connection.
    Initializes the connection if it doesn't exist yet.
    """
    global _db_conn
    if _db_conn is None:
        # Connects to the local directory (will create it if it doesn't exist)
        _db_conn = lancedb.connect(settings.lance_db_dir)
    return _db_conn
