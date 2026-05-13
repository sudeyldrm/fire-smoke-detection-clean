"""
12_basit_cnn_egitim.py
----------------------

Amaç:
- Yangın / duman / normal görüntülerini sınıflandırmak için basit bir CNN modeli eğitmek.
- Bu model, geliştirilmiş SE-CNN modeliyle karşılaştırmak için temel model olarak kullanılacaktır.

Sınıflar:
- fire
- natural
- smoke

Çıktılar:
- models/simple_cnn_fire_smoke_natural.keras
- outputs/simple_cnn_egitim_grafikleri.png
- outputs/simple_cnn_karisiklik_matrisi.png
- outputs/simple_cnn_classification_report.txt
- outputs/simple_cnn_metrics.json
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight


# -------------------------------------------------
# 1) Yol ve sabitler
# -------------------------------------------------
PROJE_DIZINI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIZINI = os.path.join(PROJE_DIZINI, "data", "merged")
OUTPUTS_DIZINI = os.path.join(PROJE_DIZINI, "outputs")
MODELS_DIZINI = os.path.join(PROJE_DIZINI, "models")

os.makedirs(OUTPUTS_DIZINI, exist_ok=True)
os.makedirs(MODELS_DIZINI, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
EPOCHS = 20

# Sınıf sırası sabit tutuluyor.
# Dikkat: "natural" ortada. Eski dosyalardaki sıra ile uyumlu.
CLASS_NAMES = ["fire", "natural", "smoke"]
NUM_CLASSES = len(CLASS_NAMES)


# -------------------------------------------------
# 2) Dataset oluşturma
# -------------------------------------------------
print("Eğitim ve doğrulama veri kümeleri oluşturuluyor...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIZINI,
    labels="inferred",
    label_mode="int",
    class_names=CLASS_NAMES,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIZINI,
    labels="inferred",
    label_mode="int",
    class_names=CLASS_NAMES,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)

print("Kullanılan sınıflar:", train_ds.class_names)

# -------------------------------------------------
# 3) Class weight hesaplama
# -------------------------------------------------
y_train = []

for _, labels in train_ds:
    y_train.extend(labels.numpy())

y_train = np.array(y_train)

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(NUM_CLASSES),
    y=y_train
)

class_weight_dict = {i: float(w) for i, w in enumerate(class_weights)}
print("Class weights:", class_weight_dict)

# Performans için prefetch
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.shuffle(1000, seed=SEED).prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)


# -------------------------------------------------
# 4) Data augmentation
# -------------------------------------------------
data_augmentation = tf.keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.10),
        layers.RandomContrast(0.15),
    ],
    name="data_augmentation"
)


# -------------------------------------------------
# 5) Basit CNN modeli
# -------------------------------------------------
def build_simple_cnn():
    inputs = layers.Input(shape=IMG_SIZE + (3,), name="input_image")

    x = data_augmentation(inputs)
    x = layers.Rescaling(1.0 / 255.0, name="rescaling")(x)

    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)

    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)

    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="conv3")(x)
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)

    x = layers.Conv2D(256, (3, 3), padding="same", activation="relu", name="conv4")(x)

    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.35, name="dropout")(x)

    outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs, outputs, name="Simple_CNN_Fire_Smoke_Natural")
    return model


model = build_simple_cnn()
model.summary()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# -------------------------------------------------
# 6) Callback'ler
# -------------------------------------------------
checkpoint_path = os.path.join(MODELS_DIZINI, "simple_cnn_best.keras")

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    checkpoint_path,
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=1e-6,
    verbose=1
)


# -------------------------------------------------
# 7) Eğitim
# -------------------------------------------------
print("\nBasit CNN eğitimi başlıyor...\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stop, checkpoint, reduce_lr],
    class_weight=class_weight_dict
)


# -------------------------------------------------
# 8) Eğitim grafikleri
# -------------------------------------------------
acc = history.history["accuracy"]
val_acc = history.history["val_accuracy"]
loss = history.history["loss"]
val_loss = history.history["val_loss"]

epochs_range = range(1, len(acc) + 1)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label="Eğitim Doğruluğu")
plt.plot(epochs_range, val_acc, label="Doğrulama Doğruluğu")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Basit CNN Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label="Eğitim Loss")
plt.plot(epochs_range, val_loss, label="Doğrulama Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Basit CNN Loss")
plt.legend()

plt.tight_layout()

grafik_yolu = os.path.join(OUTPUTS_DIZINI, "simple_cnn_egitim_grafikleri.png")
plt.savefig(grafik_yolu)
plt.close()

print("Eğitim grafikleri kaydedildi:", grafik_yolu)


# -------------------------------------------------
# 9) Değerlendirme
# -------------------------------------------------
print("\nDoğrulama verisi üzerinde değerlendirme yapılıyor...")

val_loss_value, val_acc_value = model.evaluate(val_ds, verbose=1)

print(f"Validation Loss: {val_loss_value:.4f}")
print(f"Validation Accuracy: {val_acc_value:.4f}")

y_true_list = []
y_pred_list = []

for images, labels in val_ds:
    preds = model.predict(images, verbose=0)
    pred_labels = np.argmax(preds, axis=1)

    y_true_list.extend(labels.numpy())
    y_pred_list.extend(pred_labels)

y_true = np.array(y_true_list)
y_pred = np.array(y_pred_list)

cm = confusion_matrix(y_true, y_pred)

print("\n=== Basit CNN Karışıklık Matrisi ===")
print("Sınıf sırası:", CLASS_NAMES)
print(cm)

report_text = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4
)

print("\n=== Basit CNN Classification Report ===")
print(report_text)

report_path = os.path.join(OUTPUTS_DIZINI, "simple_cnn_classification_report.txt")

with open(report_path, "w", encoding="utf-8") as f:
    f.write("Basit CNN Classification Report\n")
    f.write("--------------------------------\n\n")
    f.write("Sınıf sırası: " + str(CLASS_NAMES) + "\n\n")
    f.write(report_text)

print("Classification report kaydedildi:", report_path)


# -------------------------------------------------
# 10) Confusion matrix görseli
# -------------------------------------------------
plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation="nearest")
plt.title("Basit CNN Karışıklık Matrisi")
plt.colorbar()

ticks = np.arange(NUM_CLASSES)
plt.xticks(ticks, CLASS_NAMES, rotation=45)
plt.yticks(ticks, CLASS_NAMES)

plt.xlabel("Tahmin")
plt.ylabel("Gerçek")

# Hücrelerin içine sayı yaz
for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center")

plt.tight_layout()

cm_yolu = os.path.join(OUTPUTS_DIZINI, "simple_cnn_karisiklik_matrisi.png")
plt.savefig(cm_yolu)
plt.close()

print("Karışıklık matrisi görseli kaydedildi:", cm_yolu)


# -------------------------------------------------
# 11) Metrikleri JSON olarak kaydet
# -------------------------------------------------
accuracy = accuracy_score(y_true, y_pred)

precision, recall, f1, support = precision_recall_fscore_support(
    y_true,
    y_pred,
    labels=np.arange(NUM_CLASSES),
    zero_division=0
)

macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
    y_true,
    y_pred,
    average="weighted",
    zero_division=0
)

metrics = {
    "model_name": "Simple CNN",
    "class_names": CLASS_NAMES,
    "val_loss": float(val_loss_value),
    "val_accuracy": float(val_acc_value),
    "accuracy": float(accuracy),
    "macro_precision": float(macro_precision),
    "macro_recall": float(macro_recall),
    "macro_f1": float(macro_f1),
    "weighted_precision": float(weighted_precision),
    "weighted_recall": float(weighted_recall),
    "weighted_f1": float(weighted_f1),
    "per_class": {}
}

for idx, class_name in enumerate(CLASS_NAMES):
    metrics["per_class"][class_name] = {
        "precision": float(precision[idx]),
        "recall": float(recall[idx]),
        "f1": float(f1[idx]),
        "support": int(support[idx])
    }

metrics_path = os.path.join(OUTPUTS_DIZINI, "simple_cnn_metrics.json")

with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=4)

print("Metrikler kaydedildi:", metrics_path)


# -------------------------------------------------
# 12) Final modeli kaydet
# -------------------------------------------------
final_model_path = os.path.join(MODELS_DIZINI, "simple_cnn_fire_smoke_natural.keras")
model.save(final_model_path)

print("\nFinal model kaydedildi:", final_model_path)
print("En iyi checkpoint:", checkpoint_path)
print("\nBasit CNN eğitimi tamamlandı.")