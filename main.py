import os
import random
from PIL import Image
from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import shutil

# CONFIGURAÇÕES

data_dir = 'dataset_waste_container'
balanced_dir = 'dataset_balanceado'
output_dir = 'dataset_output'
img_size = 224
target_images_per_class = 1000
batch_size = 16
num_epochs = 25
learning_rate = 0.001
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
val_images = 200
test_images = 200

# FUNÇÃO: Padding quadrado

def pad_to_square(img, fill_color=(0,0,0)):
    w, h = img.size
    if w == h:
        return img
    max_side = max(w, h)
    new_img = Image.new("RGB", (max_side, max_side), fill_color)
    paste_x = (max_side - w) // 2
    paste_y = (max_side - h) // 2
    new_img.paste(img, (paste_x, paste_y))
    return new_img

# DATA AUGMENTATION E BALANCEAMENTO

augment_transforms = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(40),
    transforms.ColorJitter(brightness=0.8, contrast=0.8, saturation=0.8),
    transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0))
])

os.makedirs(balanced_dir, exist_ok=True)
classes = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]

for c in classes:
    os.makedirs(os.path.join(balanced_dir, c), exist_ok=True)
    images = [f for f in os.listdir(os.path.join(data_dir, c)) if f.lower().endswith((".jpg",".jpeg",".png"))]

    if len(images) >= target_images_per_class:
        selected_images = random.sample(images, target_images_per_class)
        for img_file in selected_images:
            src = os.path.join(data_dir, c, img_file)
            dst = os.path.join(balanced_dir, c, img_file)
            img = Image.open(src).convert("RGB")
            img = pad_to_square(img)
            img = img.resize((img_size, img_size))
            img.save(dst)
    else:
        for img_file in images:
            src = os.path.join(data_dir, c, img_file)
            dst = os.path.join(balanced_dir, c, img_file)
            img = Image.open(src).convert("RGB")
            img = pad_to_square(img)
            img = img.resize((img_size, img_size))
            img.save(dst)

        n_to_generate = target_images_per_class - len(images)
        for i in range(n_to_generate):
            img_file = random.choice(images)
            img_path = os.path.join(data_dir, c, img_file)
            img = Image.open(img_path).convert("RGB")
            img = pad_to_square(img)
            img_aug = augment_transforms(img)
            img_aug.save(os.path.join(balanced_dir, c, f"aug_{i}_{img_file}.jpg"))

    total_final = len(os.listdir(os.path.join(balanced_dir, c)))
    print(f"Classe {c}: {total_final} imagens (deveriam ser {target_images_per_class})")

print("Padding, Data Augmentation e balanceamento concluídos!")

# DIVISÃO TREINO / VAL / TESTE

os.makedirs(output_dir, exist_ok=True)
for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(output_dir, split), exist_ok=True)

for c in classes:
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(output_dir, split, c), exist_ok=True)

    images = [f for f in os.listdir(os.path.join(balanced_dir, c)) if f.lower().endswith((".jpg",".jpeg",".png"))]
    random.shuffle(images)

    train_imgs = images[:target_images_per_class - val_images - test_images]
    val_imgs = images[target_images_per_class - val_images - test_images:target_images_per_class - test_images]
    test_imgs = images[target_images_per_class - test_images:]

    for img_file in train_imgs:
        shutil.copy(os.path.join(balanced_dir, c, img_file), os.path.join(output_dir, "train", c, img_file))
    for img_file in val_imgs:
        shutil.copy(os.path.join(balanced_dir, c, img_file), os.path.join(output_dir, "val", c, img_file))
    for img_file in test_imgs:
        shutil.copy(os.path.join(balanced_dir, c, img_file), os.path.join(output_dir, "test", c, img_file))

    print(f"Classe {c}: {len(train_imgs)} treino, {len(val_imgs)} val, {len(test_imgs)} teste")

print("Divisão treino/val/test concluída!")

# DATASETS E DATALOADERS

train_transforms = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor()
])

val_transforms = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor()
])

train_dataset = datasets.ImageFolder(os.path.join(output_dir, "train"), transform=train_transforms)
val_dataset = datasets.ImageFolder(os.path.join(output_dir, "val"), transform=val_transforms)
test_dataset = datasets.ImageFolder(os.path.join(output_dir, "test"), transform=val_transforms)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

classes = train_dataset.classes
num_classes = len(classes)
print("Classes:", classes)

# MODELO RESNET18

from torchvision.models import resnet18, ResNet18_Weights
model = resnet18(weights=ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# TREINO E VALIDAÇÃO COM HISTÓRICO

train_losses, val_losses = [], []
train_accuracies, val_accuracies = [], []

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    running_corrects = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        running_corrects += torch.sum(preds == labels.data)

    epoch_loss = running_loss / len(train_dataset)
    epoch_acc = running_corrects.double() / len(train_dataset)

    # --- Validação ---
    model.eval()
    val_running_loss = 0.0
    val_corrects = 0

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            val_running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            val_corrects += torch.sum(preds == labels.data)

    val_loss = val_running_loss / len(val_dataset)
    val_acc = val_corrects.double() / len(val_dataset)

    train_losses.append(epoch_loss)
    val_losses.append(val_loss)
    train_accuracies.append(epoch_acc.item())
    val_accuracies.append(val_acc.item())

    print(f"Epoch {epoch+1}/{num_epochs} "
          f"- Train Loss: {epoch_loss:.4f} - Val Loss: {val_loss:.4f} "
          f"- Train Acc: {epoch_acc:.4f} - Val Acc: {val_acc:.4f}")

# GUARDAR O MELHOR MODELO

torch.save(model.state_dict(), "modelo_ecopontos_final.pth")
print("Modelo guardado em 'modelo_ecopontos_final.pth'")


# GRÁFICOS DE LOSS E ACCURACY

plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.xlabel("Épocas")
plt.ylabel("Loss")
plt.title("Evolução da Loss")
plt.legend()

plt.subplot(1,2,2)
plt.plot(train_accuracies, label="Train Accuracy")
plt.plot(val_accuracies, label="Val Accuracy")
plt.xlabel("Épocas")
plt.ylabel("Accuracy")
plt.title("Evolução da Accuracy")
plt.legend()
plt.show()

# AVALIAÇÃO FINAL NO TESTE

model.eval()
all_preds = []
all_labels = []
all_images = []

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_images.extend(inputs.cpu())

accuracy = accuracy_score(all_labels, all_preds)
print(f"\n Accuracy geral no teste: {accuracy:.4f}\n")

print(" Classification Report:")
print(classification_report(all_labels, all_preds, target_names=classes, digits=4))

# MATRIZ DE CONFUSÃO

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=classes, yticklabels=classes, cmap="Blues")
plt.xlabel("Previsto")
plt.ylabel("Real")
plt.title("Matriz de Confusão - Teste")
plt.savefig('matriz de confusão.png')
plt.show()

# IMAGENS CORRETAS E INCORRETAS

import random

correct_idx = [i for i in range(len(all_preds)) if all_preds[i] == all_labels[i]]
wrong_idx = [i for i in range(len(all_preds)) if all_preds[i] != all_labels[i]]

random.shuffle(correct_idx)
random.shuffle(wrong_idx)

plt.figure(figsize=(12,6))
for i, idx in enumerate(correct_idx[:5]):
    img = all_images[idx].permute(1,2,0).numpy()
    plt.subplot(2,5,i+1)
    plt.imshow(img)
    plt.title(f" {classes[all_labels[idx]]}")
    plt.axis("off")

for i, idx in enumerate(wrong_idx[:5]):
    img = all_images[idx].permute(1,2,0).numpy()
    plt.subplot(2,5,5+i+1)
    plt.imshow(img)
    plt.title(f"Real: {classes[all_labels[idx]]}\nPred: {classes[all_preds[idx]]}")
    plt.axis("off")

plt.suptitle("Exemplos de classificações corretas e incorretas")
plt.tight_layout()
plt.show()
