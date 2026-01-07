from fastapi import FastAPI
from sentence_transformers import SentenceTransformer, util
from datetime import datetime
from fastapi.responses import FileResponse
import torch
import json 


app = FastAPI()

model = SentenceTransformer('all-MiniLM-L6-v2')

try:
    with open("user.json", "r", encoding="utf-8") as f: 
        knowledge_base = json.load(f)

    faq_questions = [item['question'] for item in knowledge_base] 
    faq_vectors = model.encode(faq_questions)
    print("База знань успішно завантажена!")

except FileNotFoundError:
    print("ПОМИЛКА: Файл user.json не знайдено!")
    knowledge_base = []

def log_event(query, score, answer): 
    with open("chat_history.txt", "a", encoding = "utf-8") as f: 

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"[{timestamp}], Q: {query} | Score: {score} | A: {answer}\n") 
                                            

@app.get("/")
def read_index(): 
    return FileResponse("index.html") 


@app.get("/ask")
def ask_bot(query: str):
    if not knowledge_base:
        return {"error": "База знань порожня або не знайдена"}

    clean_query = query.strip().lower() 
    user_vector = model.encode(clean_query) 
    similarities = util.cos_sim(user_vector, faq_vectors)[0]
    
    best_idx = torch.argmax(similarities).item()
    best_score = similarities[best_idx].item()
 
    if best_score > 0.4:
        answer = knowledge_base[best_idx]['answer']
    else:
        answer = "Вибачте, я не знайшов точної відповіді у базі."

    log_event(query, round(best_score, 2), answer)

    return {
        "score": round(best_score, 2),
        "answer": answer
    }
