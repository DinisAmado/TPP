from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models, optimizers
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# =====================================================
# Função para aplicar padding mantendo proporção
# =====================================================
def pad_image(img):
    desired_size = 256
    old_height, old_width = tf.shape(img)[0], tf.shape(img)[1]

    # Calcula escala para manter proporção
    scale = tf.cast(desired_size, tf.float32) / tf.cast(tf.maximum(old_height, old_width), tf.float32)
    new_height = tf.cast(tf.cast(old_height, tf.float32) * scale, tf.int32)
    new_width = tf.cast(tf.cast(old_width, tf.float32) * scale, tf.int32)

    # Redimensiona mantendo proporção
    img = tf.image.resize(img, (new_height, new_width))

    # Calcula padding necessário
    delta_h = desired_size - new_height
    delta_w = desired_size - new_width
    top = delta_h // 2
    bottom = delta_h - top
    left = delta_w // 2
    right = delta_w - left

    # Aplica padding
    img = tf.image.pad_to_bounding_box(img, top, left, desired_size, desired_size)

    return img

# =====================================================
# Configurações principais
# =====================================================
IMG_SIZE = (256, 256)
BATCH_SIZE = 32

# =====================================================
# Geradores com data augmentation + padding
# =====================================================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    preprocessing_function=pad_image,
    rotation_range=25,
    width_shift_range=0.25,
    height_shift_range=0.25,
    shear_range=0.25,
    zoom_range=0.25,
    brightness_range=[0.7, 1.3],
    horizontal_flip=True,
    validation_split=0.2
)

train_gen = train_datagen.flow_from_directory(
    "dataset_augmented",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

val_gen = train_datagen.flow_from_directory(
    "dataset_augmented",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)

# =====================================================
# Mostra algumas imagens depois do padding e augmentation
# =====================================================
x_batch, y_batch = next(train_gen)

plt.figure(figsize=(12, 8))
for i in range(6):
    ax = plt.subplot(2, 3, i + 1)
    plt.imshow(x_batch[i])
    plt.axis("off")
    label = list(train_gen.class_indices.keys())[np.argmax(y_batch[i])]
    plt.title(f"Classe: {label}")
plt.suptitle("Pré-visualização das imagens após padding e augmentation", fontsize=14)
plt.show()


# =====================================================
# Calcular class weights
# =====================================================
classes = np.unique(train_gen.classes)
class_weights = compute_class_weight(class_weight='balanced', classes=classes, y=train_gen.classes)
class_weights = dict(enumerate(class_weights))
print("Class Weights:", class_weights)

# =====================================================
# Modelo base (MobileNetV2)
# =====================================================
base_model = MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
base_model.trainable = False  # congela base

# Cabeça personalizada
x = layers.GlobalAveragePooling2D()(base_model.output)
x = layers.Dropout(0.4)(x)
x = layers.Dense(128, activation="relu", kernel_regularizer='l2')(x)
x = layers.Dropout(0.4)(x)
output = layers.Dense(train_gen.num_classes, activation="softmax")(x)

model = models.Model(inputs=base_model.input, outputs=output)

# Compilação inicial
model.compile(optimizer=optimizers.Adam(learning_rate=1e-4),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

# =====================================================
# Treino inicial
# =====================================================
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10,
    class_weight=class_weights
)

# =====================================================
# Fine-tuning (descongela últimas 80 camadas)
# =====================================================
for layer in base_model.layers[-80:]:
    layer.trainable = True

model.compile(optimizer=optimizers.Adam(learning_rate=1e-5),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

fine_history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10,
    class_weight=class_weights
)

# =====================================================
# Guardar modelo
# =====================================================
model.save("modelo_ecopontos_final.h5")

# =====================================================
# Avaliação final
# =====================================================
val_gen.reset()
Y_pred = model.predict(val_gen)
y_pred = np.argmax(Y_pred, axis=1)
y_true = val_gen.classes
labels = list(val_gen.class_indices.keys())

print("\nRelatório de classificação:\n")
print(classification_report(y_true, y_pred, target_names=labels))

# Matriz de confusão
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
plt.xlabel("Previsto")
plt.ylabel("Real")
plt.title("Matriz de Confusão")
plt.show()

# Mostra previsões erradas
errors_idx = np.where(y_pred != y_true)[0]
if len(errors_idx) > 0:
    print(f"\nMostrando {min(5, len(errors_idx))} previsões erradas:")
    for i in errors_idx[:5]:
        img_path = val_gen.filepaths[i]
        img = plt.imread(img_path)
        plt.imshow(img)
        plt.axis("off")
        plt.title(f"Real: {labels[y_true[i]]} | Previsto: {labels[y_pred[i]]}")
        plt.show()

