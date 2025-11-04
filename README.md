# Classificação Automática de Ecopontos — Processamento de Dados Audiovisuais

Trabalho prático da unidade curricular: **Processamento de Dados Audiovisuais**
Universidade da Beira Interior — 2025/26  
Autor: Dinis Amado 
Docente: João C. Neves  

---

## Descrição do Projeto

O objetivo deste trabalho é desenvolver um sistema capaz de **classificar automaticamente imagens de contentores de lixo** (ecopontos) em **7 categorias distintas**:  
> Indiferenciado, Papel, Plástico, Vidro, Orgânico, Pilhas e Óleo.

O modelo final baseia-se numa **rede neuronal convolucional (CNN)** construída a partir da arquitetura **MobileNetV2** pré-treinada no *ImageNet*, adaptada para o domínio específico do problema.  
O sistema aplica técnicas de **pré-processamento**, **data augmentation** e **balanceamento de classes** para melhorar a robustez e a generalização do classificador.

---

## Estrutura do Projeto

```
TPP/
│
├── main.py                     # Script principal de treino e avaliação
├── count.py                    # Script auxiliar para contagem de imagens por classe
├── dataset_augmented/          # Dataset preparado (com subpastas por classe)
├── modelo_ecopontos_final.h5   # Modelo treinado final
├── README.md                   # Este ficheiro
```

---

## Metodologia

### 1. **Análise do Problema**
- Dataset desbalanceado e com imagens ruidosas ou incorretamente rotuladas.  
- Edição manual de algumas imagens e adição de amostras nas classes minoritárias.

### 2. **Pré-processamento**
- Aplicação de *padding* para preservar proporções originais das imagens.  
- Normalização dos valores de pixel (`rescale=1./255`).  
- *Data augmentation* com rotações, zoom, variações de brilho e flips horizontais.  
- Cálculo de *class weights* para compensar desbalanceamento.

### 3. **Modelo**
- **Base:** `MobileNetV2` pré-treinada no *ImageNet*.  
- **Cabeça personalizada:**  
  - `GlobalAveragePooling2D`  
  - `Dense(128, ReLU, kernel_regularizer=L2)`  
  - `Dropout(0.4)`  
  - `Dense(num_classes, softmax)`  
- Treino em **duas fases**:
  1. Base congelada (*learning rate* `1e-4`);
  2. *Fine-tuning* das últimas 80 camadas (*learning rate* `1e-5`).

### 4. **Avaliação**
- *Accuracy* e *loss* em treino e validação;
- Relatório de classificação (*precision*, *recall*, *F1-score*);
- Matriz de confusão com `seaborn`;
- Visualização de previsões incorretas.

---

## Resultados Esperados

O modelo atinge uma boa generalização sobre o conjunto de validação, com tendência reduzida a *overfitting*, beneficiando do *fine-tuning* e do uso de *data augmentation*.  
Classes visualmente semelhantes podem originar confusões pontuais, mas o desempenho global é satisfatório.

---

## 🚀 Como Executar

### 1️⃣ Instalar dependências
```bash
pip install tensorflow scikit-learn matplotlib seaborn
```

### 2️⃣ Organizar o dataset
Estrutura esperada:
```
dataset_augmented/
 ├── container_battery/
 ├── container_biodegradable/
 ├── container_blue/
 ├── container_default/
 ├── container_green/
 ├── container_oil/
 └── container_yellow/
```

### 3️⃣ Executar o treino
```bash
python main.py
```

O modelo final será guardado como:
```
modelo_ecopontos_final.h5
```

---

## 🧠 Possíveis Melhorias Futuras
- Testar arquiteturas mais recentes (EfficientNet, Vision Transformer);  
- Aumentar o dataset com recolha adicional de imagens reais;  
- Aplicar técnicas de *transfer learning* com *fine-tuning* mais granular;  
- Implementar uma interface web para demonstração interativa.

---

## 📜 Licença
Este projeto foi desenvolvido no âmbito académico da **Universidade da Beira Interior**.  
Uso livre para fins educativos, com devida atribuição ao autor.

---

**© 2025 — [teu nome]**  
Processamento de Dados Audiovisuais · Universidade da Beira Interior
