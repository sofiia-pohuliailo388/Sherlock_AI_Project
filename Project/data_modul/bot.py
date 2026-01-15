from qdrant_client import QdrantClient
import google.generativeai as genai
import os
from dotenv import load_dotenv
from config import Config 

load_dotenv()
client = QdrantClient(
    url=Config.QDRANT_URL, 
    api_key=Config.QDRANT_API_KEY
)
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

def ask_sherlock(query):
    result = genai.embed_content(
        model="models/embedding-001",
        content=query,
        task_type="retrieval_query"
    )
    query_vector = result['embedding']

    search_result = client.search(
        collection_name="sherlock_collection",
        query_vector=query_vector,
        limit=3  
    )
    
    return search_result