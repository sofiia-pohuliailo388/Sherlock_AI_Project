from qdrant_client import QdrantClient
from google import genai
from config import BotConfig

q_client = QdrantClient(url=BotConfig.QDRANT_URL, api_key=BotConfig.QDRANT_API_KEY)
g_client = genai.Client(api_key=BotConfig.GOOGLE_API_KEY)

def search_sherlock(query):
    emb_result = g_client.models.embed_content(
        model=BotConfig.EMBEDDING_MODEL,
        content=query  
    )
    
    query_vector = emb_result.embeddings[0].values

   
    hits = q_client.search(
        collection_name=BotConfig.COLLECTION_NAME,
        query_vector=query_vector,
        limit=3
    )

    print(f"\n Результати пошуку для: '{query}'")
    for hit in hits:
        print(f"\n[Схожість: {hit.score:.2f}]")
        if 'text' in hit.payload:
            print(hit.payload['text'][:200] + "...")
        else:
            print("Текст не знайдено в payload, перевірте ключі:", hit.payload.keys())

if __name__ == "__main__":
    search_sherlock("Хто такий доктор Ватсон?")