import os 
from dotenv import load_dotenv

load_dotenv()

class BotConfig: 
    QDRANT_URL = os.getenv("QDRANT_URL")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    COLLECTION_NAME = "sherlock_collection"

    GENERATIVE_MODEL = "models/gemini-2.5-flash"
    EMBEDDING_MODEL = "models/text-embedding-004"