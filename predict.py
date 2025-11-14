import os
import torch
import torch.nn as nn
from torchvision import transforms, datasets, models
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image
import matplotlib.pyplot as plt

#Configs
model_path = "modelo_ecopontos_final.pth"
data_dir = "dataset_waste_container"

dataset = datasets.ImageFolder(data_dir)
classes = dataset.classes
print(f"Classes carregadas: {classes}")

model = resnet18(weights=ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    img_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(img_tensor)
        _, pred = torch.max(outputs, 1)
        predicted_class = classes[pred.item()]

    print(f"\nA imagem '{os.path.basename(image_path)}' pertence ao contentor: {predicted_class}")

    plt.imshow(image)
    plt.title(f"Predição: {predicted_class}")
    plt.axis("off")
    plt.show()

    return predicted_class

if __name__ == "__main__":
    img_path = input("Introduza o caminho da imagem: ").strip()
    if os.path.exists(img_path):
        predict_image(img_path)
    else:
        print("Caminho inválido, verifica se a imagem existe no caminho introduzido.")
