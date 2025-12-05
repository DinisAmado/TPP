import numpy as np
import pandas as pd
import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

BASE_DIR = 'dataset_final/test'
OUTPUT_CSV = 'resultados_inferencia.csv'
MODEL_PATH = 'modelo_ecopontos_final.pth'

IMG_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

classes = sorted([d for d in os.listdir(BASE_DIR) if os.path.isdir(os.path.join(BASE_DIR, d))])
NUM_CLASSES = len(classes)
class_to_idx = {cls: i for i, cls in enumerate(classes)}
idx_to_class = {i: cls for i, cls in enumerate(classes)}

print(f"Classes detetadas: {classes}")
print(f"Número de classes: {NUM_CLASSES}")


def load_model(num_classes):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Erro: Ficheiro do modelo não encontrado em '{MODEL_PATH}'")

    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    print(f"Modelo ResNet18 carregado com sucesso de '{MODEL_PATH}'.")
    return model


def pad_to_square(img, fill_color=(0, 0, 0)):
    w, h = img.size
    if w == h:
        return img
    max_side = max(w, h)
    new_img = Image.new("RGB", (max_side, max_side), fill_color)
    paste_x = (max_side - w) // 2
    paste_y = (max_side - h) // 2
    new_img.paste(img, (paste_x, paste_y))
    return new_img


def get_inference_transforms():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor()
    ])


def get_classifier_score(model, image_path, image_transforms):
    try:
        image = Image.open(image_path).convert('RGB')

        image = pad_to_square(image)

        input_tensor = image_transforms(image).unsqueeze(0)

        input_tensor = input_tensor.to(DEVICE)

        with torch.no_grad():
            output = model(input_tensor)

        probabilities = torch.softmax(output, dim=1).squeeze(0)

        return probabilities.cpu().numpy()

    except Exception as e:
        print(f"Erro ao processar imagem {image_path}: {e}")
        return np.ones(NUM_CLASSES) / NUM_CLASSES



def run_inference():
    model = load_model(NUM_CLASSES)
    inference_transforms = get_inference_transforms()

    all_paths = []

    for root, _, files in os.walk(BASE_DIR):
        for filename in files:
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                all_paths.append(os.path.join(root, filename))

    if not all_paths:
        print(f"Nenhuma imagem encontrada em '{BASE_DIR}'. Verifique o path e as classes.")
        return

    print(f"Total de {len(all_paths)} imagens encontradas para inferência.")

    results_list = []

    for i, path in enumerate(all_paths):
        scores = get_classifier_score(model, path, inference_transforms)

        nome_imagem = os.path.basename(path)

        predicted_idx = np.argmax(scores)
        predicted_class = idx_to_class[predicted_idx]

        real_class = os.path.basename(os.path.dirname(path))


        row = {
            'Imagem': nome_imagem,
            'Pasta_Real': real_class,
            'Previsão_Classe': predicted_class,
            'Probabilidade_Máxima': scores[predicted_idx],
            'Acerto': real_class == predicted_class
        }


        results_list.append(row)

        if (i + 1) % 100 == 0:
            print(f"Processadas {i + 1}/{len(all_paths)} imagens.")

    df_results = pd.DataFrame(results_list)

    df_results.to_csv(OUTPUT_CSV, index=False)

    print(f"\nResultados da Inferência exportados para: **{OUTPUT_CSV}**")
    print("Amostra dos resultados:")
    print(df_results.head())


if __name__ == '__main__':

    if not os.path.exists(BASE_DIR):
        print(
            f"Aviso: O diretório BASE_DIR ('{BASE_DIR}') não foi encontrado. Certifique-se de que o treino foi executado e que a pasta 'dataset_final/test' existe.")
        exit()

    run_inference()