# Classificação Automática de Ecopontos — Processamento de Dados Audiovisuais

**Trabalho prático da unidade curricular:** Processamento de Dados Audiovisuais  
**Universidade da Beira Interior — 2025/26**  
**Autor:** Dinis Amado  
**Docente:** João C. Neves

---

## Objetivo

Desenvolver um classificador de imagens de contentores de lixo (ecopontos) para várias categorias, tratando o problema de **dados desbalanceados** através de padding, data augmentation e criação de um dataset balanceado antes do treino. O pipeline neste repositório usa **PyTorch** e uma arquitetura pré-treinada **ResNet18** adaptada ao número de classes do dataset.

---

## O que este repositório realmente faz (resumo do `main.py`)

- Lê imagens a partir de `dataset_waste_container/` (cada subpasta é uma classe).  
- Aplica **padding** para tornar as imagens quadradas, dimensiona para 224×224 e grava num diretório balanceado (`dataset_balanceado/`).  
- Se uma classe tiver menos que `target_images_per_class`, gera novas imagens usando *data augmentation* e as grava no dataset balanceado.  
- Faz uma **divisão explícita** em `dataset_output/train/`, `dataset_output/val/` e `dataset_output/test/` (copiando ficheiros).  
- Cria **DataLoaders** PyTorch para treino, validação e teste.  
- Usa uma rede **ResNet18** pré-treinada (`torchvision.models.resnet18`) com a camada final substituída para o número de classes do dataset.  
- Treina o modelo por `num_epochs` épocas, registando *loss* e *accuracy* de treino e validação.  
- Gera gráficos de evolução de *loss* e *accuracy*.  
- Avalia no conjunto de teste: imprime *accuracy* geral, relatório de classificação e mostra a matriz de confusão.  
- Mostra 5 exemplos de imagens **corretamente** classificadas e 5 **incorretamente** classificadas (com labels e predições).

---

## Estrutura esperada dos dados

```
dataset_waste_container/
 ├── container_battery/
 ├── container_biodegradable
 ├── container_blue/
 ├── container_default/
 ├── container_green/
 ├── container_oil/
 ├── container_yellow/
```
Cada subpasta  contém imagens (`.jpg`).

Os diretórios gerados automaticamente pelo script serão:
```
dataset_balanceado/        # imagens processadas e geradas (balanceadas)
dataset_output/
 ├── train/
 ├── val/
 └── test/
```
Cada uma com subpastas por classe.

---

## Dependências

As bibliotecas principais usadas pelo script são:

```bash
pip install torch torchvision pillow scikit-learn matplotlib seaborn
```

## Como executar

1. Ajusta os caminhos e parâmetros no topo do ficheiro `main.py` (variáveis `data_dir`, `balanced_dir`, `output_dir`, `target_images_per_class`, etc.).  
2. Executa:

```bash
python main.py
```

3. Durante a execução, o script imprimirá progressos do balanceamento e das épocas de treino, e no final mostrará gráficos e métricas no ecrã.

---

## Sugestões rápidas (melhorias fáceis)

- **Early stopping**: interromper treino quando `val_loss` não melhorar por N épocas.  
- **Weight decay**: usar `optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)` para regularização.  
- **Aumentar diversidade de augmentation**: considerar `RandomErasing` e `RandomAffine`.  
- **Log e checkpoints**: usar `tensorboard` ou `wandb` para monitorização e guardar checkpoints.

---

**© 2025 — Dinis Amado**
Processamento de Dados Audiovisuais · Universidade da Beira Interior

