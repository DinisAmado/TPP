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

#Configs
data_dir = 'dataset_waste_container'
balanced_dir = 'dataset_equilibrado'
output_dir = 'dataset_final'
img_size = 224
target_images_per_class = 1000
batch_size = 16
num_epochs = 25
learning_rate = 0.001
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
val_images = 200
test_images = 200

#Padding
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

#Data augmentation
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
    images = [f for f in os.listdir(os.path.join(data_dir, c)) if f.lower().endswith((".jpg"))]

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

print("Etapa do padding e equilibrio concluida")

#Split
os.makedirs(output_dir, exist_ok=True)
for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(output_dir, split), exist_ok=True)

for c in classes:
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(output_dir, split, c), exist_ok=True)

    images = [f for f in os.listdir(os.path.join(balanced_dir, c)) if f.lower().endswith((".jpg"))]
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

print("Split concluido")

#Carregamentos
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

#Arquitetura usada (Resnet 18)
from torchvision.models import resnet18, ResNet18_Weights
model = resnet18(weights=ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

#Treino com Early Stopping(Treino e Val)
train_losses, val_losses = [], []
train_accuracies, val_accuracies = [], []

patience = 3
best_val_loss = float('inf')
epochs_no_improve = 0
best_model_wts = None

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

    #Validação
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

    #Early Stopping
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_no_improve = 0
        best_model_wts = model.state_dict()
    else:
        epochs_no_improve += 1
        print(f"Sem melhora na val_loss por {epochs_no_improve} época(s).")
        if epochs_no_improve >= patience:
            print(f"\nEarly stopping ativado na época {epoch+1}")
            break

#Restaurar o melhor modelo
if best_model_wts is not None:
    model.load_state_dict(best_model_wts)

#Guardar o melhor modelo
torch.save(model.state_dict(), "modelo_ecopontos_final.pth")
print("Melhor modelo guardado em 'modelo_ecopontos_final.pth'")

#Gráficos da Loss e Accuracy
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

#Avaliação do teste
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

#Matriz de confusão
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=classes, yticklabels=classes, cmap="Blues")
plt.xlabel("Previsto")
plt.ylabel("Real")
plt.title("Matriz de Confusão - Teste")
plt.savefig('matriz_de_confusao.png')
plt.show()

#Exemplos de imagens em que a previsão foi correta e errada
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

#Grad-cam (1 imagem por classe)
import torch.nn.functional as F
import numpy as np
import cv2

model.eval()

gradcam_dir = "output_gradcam"
os.makedirs(gradcam_dir, exist_ok=True)

#Camada alvo (última conv da ResNet18)
target_layer = model.layer4

feature_maps = []
gradients = []

def fwd_hook(module, inp, out):
    feature_maps.append(out.detach())

def bwd_hook(module, grad_in, grad_out):
    gradients.append(grad_out[0].detach())

fwd_handle = target_layer.register_forward_hook(fwd_hook)
bwd_handle = target_layer.register_full_backward_hook(bwd_hook)

def to_numpy_img(t):
    img = t.detach().cpu().permute(1,2,0).numpy()
    img = np.clip(img, 0, 1)
    return (img * 255).astype(np.uint8)

def overlay_cam_on_image(img_rgb, cam, alpha=0.4):
    heatmap = cv2.applyColorMap((cam*255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    over = (heatmap * alpha + img_rgb * (1 - alpha)).astype(np.uint8)
    return over

def compute_gradcam_one(model, input_tensor, class_idx=None):
    feature_maps.clear()
    gradients.clear()

    input_tensor = input_tensor.to(device)
    input_tensor.requires_grad_(True)

    logits = model(input_tensor)
    if class_idx is None:
        class_idx = logits.argmax(dim=1).item()

    score = logits[:, class_idx].sum()
    model.zero_grad()
    score.backward(retain_graph=True)

    fmap = feature_maps[-1]
    grad = gradients[-1]

    weights = grad.mean(dim=(2,3), keepdim=True)
    cam = (weights * fmap).sum(dim=1, keepdim=True)
    cam = F.relu(cam)

    cam = cam[0,0]
    cam -= cam.min()
    if cam.max() > 0:
        cam /= cam.max()

    H, W = input_tensor.shape[2], input_tensor.shape[3]
    cam = F.interpolate(cam.unsqueeze(0).unsqueeze(0), size=(H, W), mode='bilinear', align_corners=False)
    cam = cam[0,0].detach().cpu().numpy().astype(np.float32)
    cam = np.clip(cam, 0, 1)
    return cam, class_idx

#Seleciona 1 exemplo de teste por classe
examples_by_class = {k: None for k in range(num_classes)}
with torch.no_grad():
    for inputs, labels in test_loader:
        for i in range(inputs.size(0)):
            y = labels[i].item()
            if examples_by_class[y] is None:
                examples_by_class[y] = inputs[i].unsqueeze(0)
        if all(v is not None for v in examples_by_class.values()):
            break

#Gera Grad-CAM para cada classe
for cls_idx, tensor_1x in examples_by_class.items():
    if tensor_1x is None:
        print(f"Aviso: não foi encontrado exemplo para a classe {classes[cls_idx]}.")
        continue

    cam, _ = compute_gradcam_one(model, tensor_1x, class_idx=cls_idx)
    img_uint8 = to_numpy_img(tensor_1x[0].cpu())
    overlay = overlay_cam_on_image(img_uint8, cam, alpha=0.4)

    out_path = os.path.join(gradcam_dir, f"gradcam_{classes[cls_idx]}.png")
    cv2.imwrite(out_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print(f"Grad-CAM salvo: {out_path}")

fwd_handle.remove()
bwd_handle.remove()

#Mostra as 7 imagens Grad-CAM numa figura
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, num_classes, figsize=(4*num_classes, 4))
if num_classes == 1:
    axes = [axes]

for i, cls_idx in enumerate(range(num_classes)):
    ax = axes[i]
    if examples_by_class.get(cls_idx) is None:
        ax.axis('off')
        ax.set_title(f"{classes[cls_idx]} (sem exemplo)")
        continue
    out_path = os.path.join(gradcam_dir, f"gradcam_{classes[cls_idx]}.png")
    img = plt.imread(out_path)
    ax.imshow(img)
    ax.set_title(classes[cls_idx])
    ax.axis('off')

plt.suptitle("Grad-CAM (1 imagem por classe)")
plt.tight_layout()
plt.show()
