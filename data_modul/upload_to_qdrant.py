import json
import time
import os
import uuid  # Додаємо для генерації ID
from google import genai
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from config import Config
from dotenv import load_dotenv

load_dotenv()

client_google = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
client_qdrant = QdrantClient(url=Config.QDRANT_URL, api_key=Config.QDRANT_API_KEY)

def upload():
    with open(Config.OUTPUT_JSON, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if not client_qdrant.collection_exists(Config.COLLECTION_NAME):
        client_qdrant.create_collection(
            collection_name=Config.COLLECTION_NAME,
            vectors_config=VectorParams(size=768, distance=Distance.COSINE),
        )
        print(f"Колекція {Config.COLLECTION_NAME} створена.")

    print(f"Починаємо завантаження {len(data)} чанків...")

    uploaded_count = 0
    for i, item in enumerate(data):
        chunk_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"chunk_{i}"))

        try:
            existing = client_qdrant.retrieve(collection_name=Config.COLLECTION_NAME, ids=[chunk_id])
            if existing:
                continue


            result = client_google.models.embed_content(
                model="text-embedding-004",
                contents=item['chunk']
            )
            vector = result.embeddings[0].values

          
            client_qdrant.upsert(
                collection_name=Config.COLLECTION_NAME,
                points=[PointStruct(
                    id=chunk_id,
                    vector=vector,
                    payload={
                        "text": item['chunk'], 
                        "metadata": item.get('metadata', {}),
                        "original_index": i
                    }
                )]
            )
            
            uploaded_count += 1
            print(f"✅ [{i+1}/{len(data)}] Завантажено успішно")
            time.sleep(4) 

        except Exception as e:
            if "429" in str(e) or "quota" in str(e).lower():
                print(f"Квота. Спимо 75 сек (на чанку {i})...")
                time.sleep(75)
            else:
                print(f"Помилка на чанку {i}: {e}")
                time.sleep(10)

    print(f"\nГОТОВО! Завантажено нових чанків: {uploaded_count}")

if __name__ == "__main__":
    upload()