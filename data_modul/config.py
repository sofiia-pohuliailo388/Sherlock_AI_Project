import os
from dotenv import load_dotenv

load_dotenv() 

class Config: 
    CHUNK_SIZE = 800
    CHUNK_OVERLAP = 100

    DATA_PATH = "data"
    OUTPUT_JSON = "chunks.json"

    QDRANT_URL = os.getenv("QDRANT_URL")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    COLLECTION_NAME = "sherlock_collection"
    
    EMBEDDING_MODEL = "text-embedding-3-small"