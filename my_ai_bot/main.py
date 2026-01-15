import os
from qdrant_client import QdrantClient
from google import genai
from config import BotConfig


q_client = QdrantClient(url=BotConfig.QDRANT_URL, api_key=BotConfig.QDRANT_API_KEY)
g_client = genai.Client(api_key=BotConfig.GOOGLE_API_KEY)

def get_context(query):
    """Шукає найважливіші уривки в книзі"""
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
    
    context = "\n\n".join([hit.payload['text'] for hit in hits])
    return context

def ask_sherlock(question):
    """Отримує контекст та генерує відповідь від імені Шерлока"""
    context = get_context(question)
    
    prompt = f"""
    Ти — Шерлок Холмс, геніальний детектив. 
    Твоє завдання: відповідати на питання користувача, використовуючи наданий КОНТЕКСТ з твоєї книги.
    
    КОНТЕКСТ:
    {context}
    
    ПРАВИЛА:
    1. Використовуй тільки інформацію з КОНТЕКСТУ. 
    2. Якщо в контексті немає відповіді, скажи: "На жаль, мої дедуктивні методи не знаходять підтвердження цьому в моїх записах".
    3. Відповідай у стилі Шерлока: ввічливо, інтелектуально, трохи зверхньо, але професійно.
    
    ПИТАННЯ: {question}
    """

    response = g_client.models.generate_content(
        model=BotConfig.GENERATIVE_MODEL,
        contents=prompt,
        config={'temperature': 0.3}
    )
    
    return response.text

if __name__ == "__main__":
    print("Яке ваше питання, Ватсоне?")
    while True:
        user_input = input("\nВи: ")
        if user_input.lower() in ['exit', 'quit', 'бувай']:
            break
        
        try:
            answer = ask_sherlock(user_input)
            print(f"\nШерлок: {answer}")
        except Exception as e:
            print(f"Виникла помилка дедукції: {e}")