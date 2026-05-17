"""
13_gelistirilmis_se_cnn_egitim.py
---------------------------------

Amaç:
- Yangın / duman / normal görüntülerini sınıflandırmak için geliştirilmiş özel bir CNN modeli eğitmek.
- Basit CNN'den farklı olarak:
    1) Batch Normalization
    2) Dropout
    3) SE Attention Block
    4) Class Weight
    5) Data Augmentation
  kullanılmaktadır.

Bu dosya final projede "mimariye katkı" kısmını temsil eder.

Çıktılar:
- models/se_cnn_fire_smoke_natural.keras
- models/se_cnn_best.keras
- outputs/se_cnn_egitim_grafikleri.png
- outputs/se_cnn_karisiklik_matrisi.png
- outputs/se_cnn_classification_report.txt
- outputs/se_cnn_metrics.json
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_recall_fscore_support
)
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
EPOCHS = 25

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


# -------------------------------------------------
# 4) Performans ayarları
# -------------------------------------------------
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.shuffle(1000, seed=SEED).prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)


# -------------------------------------------------
# 5) Data augmentation
# -------------------------------------------------
data_augmentation = tf.keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.06),
        layers.RandomZoom(0.12),
        layers.RandomContrast(0.18),
    ],
    name="data_augmentation"
)


# -------------------------------------------------
# 6) Yardımcı bloklar
# -------------------------------------------------
def conv_bn_relu(x, filters, kernel_size=3, name_prefix="block"):
    """
    Conv2D + Batch Normalization + ReLU bloğu.
    BatchNorm, eğitimi daha kararlı hale getirmek için kullanılır.
    """
    x = layers.Conv2D(
        filters,
        kernel_size,
        padding="same",
        use_bias=False,
        name=f"{name_prefix}_conv"
    )(x)

    x = layers.BatchNormalization(name=f"{name_prefix}_bn")(x)
    x = layers.Activation("relu", name=f"{name_prefix}_relu")(x)

    return x


def se_block(x, reduction=16, name_prefix="se"):
    """
    Squeeze-and-Excitation Attention Block.

    Mantık:
    - Önce feature map'teki kanal bilgileri özetlenir.
    - Sonra hangi kanalların daha önemli olduğu öğrenilir.
    - Model önemli kanallara daha fazla ağırlık verir.

    Bu proje için mimariye eklenen asıl katkı budur.
    """
    channels = int(x.shape[-1])

    se = layers.GlobalAveragePooling2D(name=f"{name_prefix}_squeeze")(x)

    se = layers.Dense(
        max(channels // reduction, 8),
        activation="relu",
        name=f"{name_prefix}_dense1"
    )(se)

    se = layers.Dense(
        channels,
        activation="sigmoid",
        name=f"{name_prefix}_dense2"
    )(se)

    se = layers.Reshape((1, 1, channels), name=f"{name_prefix}_reshape")(se)

    x = layers.Multiply(name=f"{name_prefix}_scale")([x, se])

    return x


# -------------------------------------------------
# 7) Geliştirilmiş SE-CNN modeli
# -------------------------------------------------
def build_se_cnn():
    inputs = layers.Input(shape=IMG_SIZE + (3,), name="input_image")

    x = data_augmentation(inputs)
    x = layers.Rescaling(1.0 / 255.0, name="rescaling")(x)

    # Blok 1
    x = conv_bn_relu(x, 32, name_prefix="block1_conv1")
    x = conv_bn_relu(x, 32, name_prefix="block1_conv2")
    x = se_block(x, reduction=8, name_prefix="se_block1")
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)
    x = layers.Dropout(0.15, name="dropout1")(x)

    # Blok 2
    x = conv_bn_relu(x, 64, name_prefix="block2_conv1")
    x = conv_bn_relu(x, 64, name_prefix="block2_conv2")
    x = se_block(x, reduction=8, name_prefix="se_block2")
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    x = layers.Dropout(0.20, name="dropout2")(x)

    # Blok 3
    x = conv_bn_relu(x, 128, name_prefix="block3_conv1")
    x = conv_bn_relu(x, 128, name_prefix="block3_conv2")
    x = se_block(x, reduction=16, name_prefix="se_block3")
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)
    x = layers.Dropout(0.25, name="dropout3")(x)

    # Blok 4
    x = conv_bn_relu(x, 256, name_prefix="block4_conv1")
    x = conv_bn_relu(x, 256, name_prefix="block4_conv2")
    x = se_block(x, reduction=16, name_prefix="se_block4")

    # Sınıflandırma başlığı
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)

    x = layers.Dense(256, use_bias=False, name="dense_features")(x)
    x = layers.BatchNormalization(name="dense_bn")(x)
    x = layers.Activation("relu", name="dense_relu")(x)
    x = layers.Dropout(0.45, name="final_dropout")(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="predictions"
    )(x)

    model = tf.keras.Model(
        inputs,
        outputs,
        name="SE_CNN_Fire_Smoke_Natural"
    )

    return model


model = build_se_cnn()
model.summary()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# -------------------------------------------------
# 8) Callback'ler
# -------------------------------------------------
checkpoint_path = os.path.join(MODELS_DIZINI, "se_cnn_best.keras")

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=6,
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
# 9) Eğitim
# -------------------------------------------------
print("\nGeliştirilmiş SE-CNN eğitimi başlıyor...\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stop, checkpoint, reduce_lr],
    class_weight=class_weight_dict
)


# -------------------------------------------------
# 10) Eğitim grafikleri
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
plt.title("SE-CNN Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label="Eğitim Loss")
plt.plot(epochs_range, val_loss, label="Doğrulama Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("SE-CNN Loss")
plt.legend()

plt.tight_layout()

grafik_yolu = os.path.join(OUTPUTS_DIZINI, "se_cnn_egitim_grafikleri.png")
plt.savefig(grafik_yolu)
plt.close()

print("Eğitim grafikleri kaydedildi:", grafik_yolu)


# -------------------------------------------------
# 11) Değerlendirme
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

print("\n=== SE-CNN Karışıklık Matrisi ===")
print("Sınıf sırası:", CLASS_NAMES)
print(cm)

report_text = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4
)

print("\n=== SE-CNN Classification Report ===")
print(report_text)

report_path = os.path.join(OUTPUTS_DIZINI, "se_cnn_classification_report.txt")

with open(report_path, "w", encoding="utf-8") as f:
    f.write("Geliştirilmiş SE-CNN Classification Report\n")
    f.write("------------------------------------------\n\n")
    f.write("Sınıf sırası: " + str(CLASS_NAMES) + "\n\n")
    f.write(report_text)

print("Classification report kaydedildi:", report_path)


# -------------------------------------------------
# 12) Confusion matrix görseli
# -------------------------------------------------
plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation="nearest")
plt.title("SE-CNN Karışıklık Matrisi")
plt.colorbar()

ticks = np.arange(NUM_CLASSES)
plt.xticks(ticks, CLASS_NAMES, rotation=45)
plt.yticks(ticks, CLASS_NAMES)

plt.xlabel("Tahmin")
plt.ylabel("Gerçek")

for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center")

plt.tight_layout()

cm_yolu = os.path.join(OUTPUTS_DIZINI, "se_cnn_karisiklik_matrisi.png")
plt.savefig(cm_yolu)
plt.close()

print("Karışıklık matrisi görseli kaydedildi:", cm_yolu)


# -------------------------------------------------
# 13) Metrikleri JSON olarak kaydet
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
    "model_name": "Improved SE-CNN",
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

metrics_path = os.path.join(OUTPUTS_DIZINI, "se_cnn_metrics.json")

with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=4)

print("Metrikler kaydedildi:", metrics_path)


# -------------------------------------------------
# 14) Final modeli kaydet
# -------------------------------------------------
final_model_path = os.path.join(MODELS_DIZINI, "se_cnn_fire_smoke_natural.keras")
model.save(final_model_path)

print("\nFinal model kaydedildi:", final_model_path)
print("En iyi checkpoint:", checkpoint_path)
print("\nGeliştirilmiş SE-CNN eğitimi tamamlandı.")