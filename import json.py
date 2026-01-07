import json


data = [
    {
        "id": 1,
        "question": "Яка вартість доставки?",
        "answer": "Доставка безкоштовна при замовленні від 1000 грн."
    },
    {
        "id": 2,
        "question": "Де ви знаходитесь?",
        "answer": "Наш офіс у Києві, вул. Хрещатик 1."
    },
    {
        "id": 3,
        "question": "Який графік роботи?",
        "answer": "Працюємо щодня з 09:00 до 21:00."
    }
]
with open('user.json', 'w', encoding='utf-8') as f:
    json.dump(data, f, indent=4, ensure_ascii=False)

with open('user.json', 'r', encoding = 'utf-8') as f: 
    print(f.read()) 