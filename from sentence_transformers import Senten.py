from sentence_transformers import SentenceTransformer, util
import torch 

model_name= 'all-MiniLM-L6-v2'
model = SentenceTransformer(model_name) 

faq_database = {
    "Як ви працюєте?": "Ми працюємо щодня з 9:00 до 21:00.",
    "Де ви знаходитесь?": "Наш головний офіс у Києві, вул. Хрещатик 1.",
    "Яка вартість доставки?": "Доставка безкоштовна при замовленні від 1000 грн.",
    "Як повернути товар?": "Ви можете повернути товар протягом 14 днів за наявності чеку."
}

questions = list(faq_database.keys()) 
question_vectors = model.encode(questions) 

def ask_bot(user_input): 

    user_vector = model.encode(user_input) 

    similarities = util.cos_sim(user_vector, question_vectors)[0]

    best_idx = torch.argmax(similarities).item()
    best_score = similarities[best_idx].item()

    if best_score > 0.8:
        found_question = questions[best_idx]
        answer = faq_database[found_question]
        return f"Знайдено відповідь (Впевненість: {best_score:.2f}):\n{answer}"
    else:
        return "Вибачте, я не знайшов точної відповіді. Будь ласка, зверніться до оператора."

# Тестуємо
print(ask_bot("Коли ви відкриті?"))
print("-" * 20)
print(ask_bot("Скільки коштує привезти замовлення?"))
print("-" * 20)
print(ask_bot("Яка сьогодні погода?")) # Це питання не "в тему"