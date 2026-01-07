import torch
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
from mnist_vision import VisionNet

# 1. Завантажуємо навчену модель
model = VisionNet()
model.load_state_dict(torch.load("mnist_model.pth"))
model.eval()

# 2. Функція для підготовки твоєї картинки
def predict_custom_image(image_path):
    # Відкриваємо, переводимо в ч/б (L) і змінюємо розмір до 28x28
    img = Image.open(image_path).convert('L')
    img = img.resize((28, 28))
    
    # Інверсія кольорів: MNIST — це білі цифри на чорному фоні.
    # Якщо ти малювала чорним на білому, нам треба поміняти їх місцями.
    img = torch.ops.image.invert(transforms.ToTensor()(img).to(torch.uint8)).to(torch.float32) / 255.0
    
    # Нормалізація (як під час навчання)
    transform = transforms.Normalize((0.5,), (0.5,))
    img = transform(img).unsqueeze(0) # Додаємо розмір пачки (batch dimension)

    # Передбачення
    with torch.no_grad():
        output = model(img)
        prediction = torch.argmax(output, dim=1).item()
    
    return prediction, img

# 3. Запуск
image_path = "my_digit.png"
result, processed_img = predict_custom_image(image_path)

print(f"Твій AI каже, що ти намалювала: {result}")

# Показуємо, що саме побачив AI (після обробки)
plt.imshow(processed_img.squeeze(), cmap='gray')
plt.title(f"Прогноз: {result}")
plt.show()