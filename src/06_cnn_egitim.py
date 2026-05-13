#sıfırdan bir CNN tasarlamak yerine, önceden eğitilmiş bir derin öğrenme modelini (MobileNetV2) kullanarak Transfer Learning tabanlı bir görüntü sınıflandırma yaptık.

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers
from sklearn.metrics import confusion_matrix, classification_report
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

# -------------------------------------------------
# 2) Dataset
# -------------------------------------------------
print("Eğitim ve doğrulama veri kümeleri oluşturuluyor...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIZINI,
    labels="inferred",
    label_mode="int",          # class_weight için int daha kolay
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
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
)

class_names = train_ds.class_names
num_classes = len(class_names)
print("Sınıf isimleri:", class_names)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.shuffle(1000, seed=SEED).prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# -------------------------------------------------
# 3) Class weight (özellikle natural için)
# -------------------------------------------------
y_train = np.concatenate([y.numpy() for _, y in train_ds], axis=0)
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(num_classes),
    y=y_train
)
class_weight_dict = {i: float(w) for i, w in enumerate(class_weights)}
print("Class weights:", class_weight_dict)

# -------------------------------------------------
# 4) Data Augmentation + Preprocess
# -------------------------------------------------
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.15),
    layers.RandomBrightness(0.15),
], name="augmentation")

preprocess = tf.keras.applications.mobilenet_v2.preprocess_input

# -------------------------------------------------
# 5) Transfer Learning: MobileNetV2
# -------------------------------------------------
base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False  # 1. aşama: dondur

inputs = layers.Input(shape=IMG_SIZE + (3,))
x = data_augmentation(inputs)
x = preprocess(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)

model = tf.keras.Model(inputs, outputs)
model.summary()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# -------------------------------------------------
# 6) Callback'ler
# -------------------------------------------------
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=4, restore_best_weights=True
)

ckpt_path = os.path.join(MODELS_DIZINI, "best_cnn.keras")
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    ckpt_path, monitor="val_accuracy", save_best_only=True
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6
)

print("\nCNN eğitimi başlatılıyor...\n")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stop, checkpoint, reduce_lr],
    class_weight=class_weight_dict
)

# -------------------------------------------------
# 7) Eğitim grafikleri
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
plt.xlabel("Epoch"); plt.ylabel("Doğruluk")
plt.title("Eğitim / Doğrulama Doğruluğu")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label="Eğitim Kaybı")
plt.plot(epochs_range, val_loss, label="Doğrulama Kaybı")
plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.title("Eğitim / Doğrulama Loss")
plt.legend()

plt.tight_layout()
grafik_yolu = os.path.join(OUTPUTS_DIZINI, "cnn_egitim_grafikleri.png")
plt.savefig(grafik_yolu)
plt.close()
print("Eğitim grafikleri kaydedildi:", grafik_yolu)

# -------------------------------------------------
# 8) Değerlendirme + Confusion Matrix + Report
# -------------------------------------------------
print("\nDoğrulama verisi üzerinde değerlendirme yapılıyor...")
val_loss_value, val_acc_value = model.evaluate(val_ds)
print(f"Doğrulama loss: {val_loss_value:.4f}")
print(f"Doğrulama acc : {val_acc_value:.4f}")

y_true_list = []
y_pred_list = []

for images, labels in val_ds:
    preds = model.predict(images, verbose=0)
    y_pred = np.argmax(preds, axis=1)
    y_true_list.extend(labels.numpy())
    y_pred_list.extend(y_pred)

y_true = np.array(y_true_list)
y_pred = np.array(y_pred_list)

cm = confusion_matrix(y_true, y_pred)
print("\n=== CNN Karışıklık Matrisi ===")
print("Sınıf sırası:", class_names)
print(cm)

print("\n=== CNN Sınıflandırma Raporu ===")
print(classification_report(y_true, y_pred, target_names=class_names, digits=3))

plt.figure(figsize=(5, 4))
plt.imshow(cm, interpolation="nearest")
plt.title("CNN Karışıklık Matrisi")
plt.colorbar()
ticks = np.arange(len(class_names))
plt.xticks(ticks, class_names, rotation=45)
plt.yticks(ticks, class_names)
plt.xlabel("Tahmin"); plt.ylabel("Gerçek")
plt.tight_layout()

cm_yolu = os.path.join(OUTPUTS_DIZINI, "cnn_karisiklik_matrisi.png")
plt.savefig(cm_yolu)
plt.close()
print("Karışıklık matrisi görseli kaydedildi:", cm_yolu)

# -------------------------------------------------
# 9) Final modeli kaydet
# -------------------------------------------------
final_path = os.path.join(MODELS_DIZINI, "cnn_fire_smoke_natural.keras")
model.save(final_path)
print("\nModel kaydedildi:", final_path)
print("En iyi checkpoint:", ckpt_path)
