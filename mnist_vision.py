import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

# 1. Підготовка картинок (Трансформація)
# Ми перетворюємо картинки в тензори (числа) та нормалізуємо їх
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])

# 2. Завантаження датасету MNIST (60,000 картинок цифр)
print("Завантаження даних... зачекайте хвилинку.")
trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)

# 3. Архітектура "Зорового мозку"
class VisionNet(nn.Module):
    def __init__(self):
        super(VisionNet, self).__init__()
        # Вхід: картинка 28x28 пікселів = 784 входи
        self.flatten = nn.Flatten()
        self.layer1 = nn.Linear(784, 128) # Прихований шар (128 нейронів)
        self.layer2 = nn.Linear(128, 64)  # Ще один шар (64 нейрони)
        self.output = nn.Linear(64, 10)   # Вихід: 10 класів (цифри 0-9)

    def forward(self, x):
        x = self.flatten(x)
        x = torch.relu(self.layer1(x))
        x = torch.relu(self.layer2(x))
        return self.output(x)

model = VisionNet()

# 4. Налаштування навчання
criterion = nn.CrossEntropyLoss() # Спеціальна функція втрат для класифікації
optimizer = optim.Adam(model.parameters(), lr=0.001) # Розумний оптимізатор

# 5. Цикл навчання (пройдемося по всіх картинках 2 рази)
print("Починаю навчання нейромережі...")
for epoch in range(2): 
    running_loss = 0.0
    for i, data in enumerate(trainloader, 0):
        inputs, labels = data
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        if i % 300 == 299: # Виводимо статус кожні 300 пачок картинок
            print(f'Епоха {epoch + 1}, Крок {i + 1}: помилка {running_loss / 300:.3f}')
            running_loss = 0.0

print("Навчання завершено!")

# 6. Збереження моделі
torch.save(model.state_dict(), "mnist_model.pth")
print("Модель збережена як mnist_model.pth")