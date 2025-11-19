# Projeto de Classificação de Imagens de Contentores (Ecopontos)

Projeto em PyTorch para classificação automática de imagens de contentores (ecopontos), incluindo balanceamento do dataset com padding e data augmentation, treino com validação, avaliação completa e geração de Grad-CAM por classe.

---
## Funcionalidades Principais
- **Criação automática de um dataset balanceado** com:
  - Padding para formato quadrado.
  - Redimensionamento para 224×224.
  - *Data augmentation* até atingir um número alvo de imagens por classe.

- **Divisão explícita e reprodutível** em `train/`, `val/` e `test/`, com DataLoaders dedicados.

- **Treino de uma ResNet18 pré‑treinada**, substituindo a *fully‑connected* para o número correto de classes.
  - Early stopping baseado na perda de validação.

- **Avaliação no conjunto de teste**, incluindo:
  - Accuracy geral.
  - *Classification report* por classe.
  - Matriz de confusão guardada em PNG.

- **Visualizações**:
  - Exemplos de acertos e erros.
  - Geração automática de **Grad‑CAM** (uma imagem por classe), guardadas em `output_gradcam/`.

---
## Estrutura de Pastas
### Entrada esperada
```
dataset_waste_container/
    container_battery/
    container_biodegradable/
    container_blue/
    container_default/
    container_green/
    container_oil/
    container_yellow/
```
(Imagens .jpg dentro de cada pasta)

### Saída gerada
- `dataset_equilibrado/` — imagens com padding/resize + augmentadas.
- `dataset_final/`
  - `train/`
  - `val/`
  - `test/`
- `output_gradcam/` com `gradcam_<classe>.png`.
- `matriz_de_confusao.png` na raiz do projeto.

---
## Requisitos
Instalar dependências:
```
torch
torchvision
pillow
scikit-learn
matplotlib
seaborn
opencv-python
```
Exemplo com pip:
```
pip install torch torchvision pillow scikit-learn matplotlib seaborn opencv-python
```

---
## Parâmetros Principais (`main.py`)
- `data_dir = 'dataset_waste_container'`
- `balanced_dir = 'dataset_equilibrado'`
- `output_dir = 'dataset_final'`
- `img_size = 224`
- `target_images_per_class = 1000`
- `batch_size = 16`
- `num_epochs = 25`
- `learning_rate = 0.001`
- `patience = 3` (early stopping)
- `val_images = 200`, `test_images = 200` por classe

---
## Como Executar Treino e Avaliação
1. Organizar o dataset como descrito em `dataset_waste_container/`.
2. Ajustar parâmetros no topo de `main.py` se necessário.
3. Executar:
```
python main.py
```
### Outputs esperados
- Modelo guardado em `modelo_ecopontos_final.pth`.
- Gráficos de *loss* e *accuracy* via matplotlib.
- Métricas no terminal e `matriz_de_confusao.png`.
- Imagens Grad‑CAM no diretório `output_gradcam/`.

---
## Previsão numa Imagem (Inferência)
**Script:** `predict.py`

- Carrega `modelo_ecopontos_final.pth`.
- Deteta as classes lendo as pastas do dataset original.
- Pede ao utilizador o caminho de uma imagem e devolve a classe prevista.

Executar:
```
python predict.py
```
Depois introduzir o caminho da imagem quando solicitado.

**Nota:**  
O script reconstrói a camada final da ResNet18 com base em `len(classes)` lido das pastas originais.  
Por isso, **não alterar os nomes das pastas de classes** após o treino.

---
## Detalhes de Implementação
### Processamento e Data Augmentation
- Padding para quadrado (bordas pretas), seguido de resize para 224×224.
- Augmentation:
  - Flip horizontal e vertical.
  - Rotações até 40º.
  - *Color jitter*.
  - `RandomResizedCrop`.
- Expansão até atingir `target_images_per_class` por classe.

### Split do Dataset
- Feito por cópia de ficheiros:
  - `train/`
  - `val/`
  - `test/`
- Quantidades definidas pelos parâmetros.

### Treino
- Otimizador **Adam**.
- Perda **CrossEntropyLoss**.
- Early stopping baseado na perda de validação.
- Melhor estado do modelo guardado em `.pth`.

### Avaliação
- Accuracy geral.
- `classification_report` (scikit‑learn).
- Matriz de confusão com seaborn.

### Visualização
- 5 acertos e 5 erros aleatórios com rótulos reais e previstos.

### Grad‑CAM
- Hooks na `layer4`.
- Gradientes médios usados como pesos.
- ReLU + interpolação bilinear para mapear ao tamanho da imagem.
- Sobreposição com colormap **JET**.

---
## Ficheiros no Repositório
- `main.py` — pipeline completo.
- `predict.py` — inferência.
- `count.py` — utilitário opcional.
- `matriz_de_confusao.png` — exemplo gerado.
- `modelo_ecopontos_final.pth` — modelo treinado.

---
## Créditos
**Autor:** Dinis Amado — UBI, Processamento de Dados Audiovisuais 2025/26.

