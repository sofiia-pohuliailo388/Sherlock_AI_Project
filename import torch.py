import torch
import torch.nn as nn
import torch.optim as optim

# 1. Дані для навчання (Сон, Навчання)
# Наприклад: [8 год сну, 2 год навчання], [4 год сну, 10 год навчання] і т.д.
X = torch.tensor([[8, 2], [4, 10], [7, 5], [2, 1]], dtype=torch.float32)
# Результати: 0 - не здав, 1 - здав
y = torch.tensor([[0], [1], [1], [0]], dtype=torch.float32)

# 2. Архітектура нейромережі
class Brain(nn.Module):
    def __init__(self):
        super(Brain, self).__init__()
        self.layer1 = nn.Linear(2, 4) # 2 входи, 4 нейрони всередині
        self.layer2 = nn.Linear(4, 1) # 4 нейрони, 1 вихід (результат)
        self.sigmoid = nn.Sigmoid()   # Робить результат у межах від 0 до 1

    def forward(self, x):
        x = torch.relu(self.layer1(x))
        x = self.sigmoid(self.layer2(x))
        return x

model = Brain()

# 3. Налаштування "вчителя"
criterion = nn.MSELoss() # Як ми рахуємо помилку
optimizer = optim.SGD(model.parameters(), lr=0.1) # Метод оптимізації

# 4. Процес навчання
print("Починаю навчання...")
for epoch in range(1000):
    optimizer.zero_grad()
    outputs = model(X)
    loss = criterion(outputs, y)
    loss.backward()
    optimizer.step()

print("Навчання завершено!")

# 5. Перевірка
test_student = torch.tensor([5, 8], dtype=torch.float32) # 5 год сну, 8 год навчання
prediction = model(test_student)
print(f"Ймовірність успіху для студента (5г сну, 8г навчання): {prediction.item():.2f}")