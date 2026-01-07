import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt # Бібліотека для малювання графіків і фото
from mnist_vision import VisionNet # Імпортуємо архітектуру твого мозку

# 1. Завантажуємо тестові дані (ті, на яких AI НЕ вчився)
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
testset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)
testloader = torch.utils.data.DataLoader(testset, batch_size=1, shuffle=True)

# 2. Оживляємо модель
model = VisionNet()
model.load_state_dict(torch.load("mnist_model.pth"))
model.eval() # Перемикаємо в режим передбачення

# 3. Беремо одну випадкову картинку
dataiter = iter(testloader)
image, label = next(dataiter)

# 4. Просимо AI вгадати
with torch.no_grad():
    output = model(image)
    prediction = torch.argmax(output, dim=1).item()

# 5. Виводимо результат
print(f"Результат AI: {prediction}")
print(f"Правильна відповідь: {label.item()}")

# Показуємо картинку тобі
plt.imshow(image.squeeze(), cmap='gray')
plt.title(f"AI каже: {prediction}")
plt.show()