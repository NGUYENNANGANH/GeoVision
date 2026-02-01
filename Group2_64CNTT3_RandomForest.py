# IMPORT LIBRARIES"""

import os
import random
import time
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import HalvingGridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc

# TensorFlow/Keras (giữ nguyên cho các phần khác)
import tensorflow as tf
from tensorflow.keras.applications import VGG19
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, Flatten
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical
import keras_tuner as kt
import optuna
from optuna.integration import TFKerasPruningCallback

print("=" * 60)
print("TensorFlow version:", tf.__version__)
print("Optuna installed successfully!")
print("=" * 60)

SEED = 69
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

"""# 1.Khám phá và tiền xử lý dữ liệu"""

DATASET_PATH = "/kaggle/input/eurosat-rgb-dataset/EuroSAT_RGB"

# Kiểm tra classes có sẵn
all_classes = os.listdir(DATASET_PATH)
print(f"Tất cả classes trong dataset: {all_classes}")
print(f"Tổng số classes: {len(all_classes)}")
# Chọn 4 classes để train
SELECTED_CLASSES = ['Forest', 'Highway', 'Residential', 'River']
print(f"\nClasses được chọn: {SELECTED_CLASSES}")

IMG_SIZE = 64

images = []
labels = []


for label in SELECTED_CLASSES:
    class_path = os.path.join(DATASET_PATH, label)

    for img_name in os.listdir(class_path):
        img_path = os.path.join(class_path, img_name)

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        images.append(img)
        labels.append(label)

X = np.array(images)
y = np.array(labels)

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Classes:", np.unique(y))

plt.figure(figsize=(8,8))

for i, label in enumerate(SELECTED_CLASSES):
    idx = np.where(y == label)[0][0]

    plt.subplot(2,2,i+1)
    plt.imshow(X[idx])
    plt.title(label)
    plt.axis("off")

plt.show()

# Chuẩn bị dữ liệu cho Random Forest
X_rf = X.reshape(X.shape[0], -1).astype("float32")
X_rf /= 255.0

le = LabelEncoder()
y_encoded = le.fit_transform(y)

idx_all = np.arange(len(X))
X_train_rf, X_test_rf, y_train_rf, y_test_rf, idx_train_rf, idx_test_rf = train_test_split(
    X_rf,
    y_encoded,
    idx_all,
    test_size=0.2,
    random_state=69,
    stratify=y_encoded,
)

print("RF feature size:", X_train_rf.shape[1])
print("Sample label:", le.inverse_transform([y_train_rf[0]])[0])

# Ảnh gốc tương ứng với tập test (dùng cho trực quan)
X_test_images = X[idx_test_rf]

print("Train shape:", X_train_rf.shape, "Test shape:", X_test_rf.shape)

# CHUẨN BỊ DỮ LIỆU CHO RANDOM FOREST
a_train = X_train_rf
a_test = X_test_rf

y_train_labels = y_train_rf
y_test_labels = y_test_rf

subset_size = min(12000, len(a_train))
idx_sub = np.random.choice(len(a_train), size=subset_size, replace=False)
X_sub = a_train[idx_sub]
y_sub = y_train_labels[idx_sub]

"""**2.Xây dựng và Huấn luyện mô hình**"""

# TUNING + TRAIN RANDOM FOREST (HIỂN THỊ TIẾN TRÌNH + THỜI GIAN)
param_grid = {
    "n_estimators": [200, 400],
    "max_depth": [None, 40, 70],
    "max_features": ["sqrt", "log2", 0.5],
    "min_samples_split": [2, 4, 8],
    "min_samples_leaf": [1, 2, 4],
    "bootstrap": [True],
}

base_rf = RandomForestClassifier(
    n_jobs=-1,
    random_state=69,
    class_weight="balanced_subsample",
)

halving_cv = HalvingGridSearchCV(
    base_rf,
    param_grid,
    factor=2,
    resource="n_samples",
    max_resources=subset_size,
    scoring="f1_macro",
    n_jobs=-1,
    cv=3,
    verbose=1,  # log tiến trình mỗi đợt
)

start_search = time.time()
halving_cv.fit(X_sub, y_sub)
print(f"HalvingGridSearchCV done in {time.time() - start_search:.1f}s")
print("Best params:", halving_cv.best_params_)
print(f"Best CV f1_macro: {halving_cv.best_score_:.4f}")

rf_clf = RandomForestClassifier(
    **halving_cv.best_params_,
    n_jobs=-1,
    random_state=69,
    class_weight="balanced_subsample",
    oob_score=True,
)

start_train = time.time()
rf_clf.fit(a_train, y_train_labels)
print(f"Train full data done in {time.time() - start_train:.1f}s")
print(f"OOB score (approx gen. accuracy): {rf_clf.oob_score_:.4f}")

pred_test = rf_clf.predict(a_test)
proba_test = rf_clf.predict_proba(a_test)
acc = accuracy_score(y_test_labels, pred_test)
prec, rec, f1, _ = precision_recall_fscore_support(
    y_test_labels, pred_test, average="macro", zero_division=0
)

print(f"Accuracy: {acc:.4f}")
print(f"Precision (macro): {prec:.4f}")
print(f"Recall (macro): {rec:.4f}")
print(f"F1 (macro): {f1:.4f}")
print(classification_report(y_test_labels, pred_test, target_names=SELECTED_CLASSES, digits=4))

cm = confusion_matrix(y_test_labels, pred_test)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=SELECTED_CLASSES, yticklabels=SELECTED_CLASSES)
plt.title('Confusion Matrix - RandomForest')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.show()

# ROC đa lớp (one-vs-rest)
y_test_bin = label_binarize(y_test_labels, classes=range(len(SELECTED_CLASSES)))
fpr = dict()
tpr = dict()
roc_auc = dict()
for i in range(len(SELECTED_CLASSES)):
    fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], proba_test[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Macro + micro
tpr_macro = np.zeros_like(tpr[0])
for i in range(len(SELECTED_CLASSES)):
    tpr_macro += np.interp(fpr[0], fpr[i], tpr[i])
tpr_macro /= len(SELECTED_CLASSES)
roc_auc_macro = auc(fpr[0], tpr_macro)
fpr_micro, tpr_micro, _ = roc_curve(y_test_bin.ravel(), proba_test.ravel())
roc_auc_micro = auc(fpr_micro, tpr_micro)

plt.figure(figsize=(8, 6))
for i in range(len(SELECTED_CLASSES)):
    plt.plot(fpr[i], tpr[i], label=f"{SELECTED_CLASSES[i]} (AUC={roc_auc[i]:.3f})")
plt.plot(fpr_micro, tpr_micro, linestyle="--", label=f"Micro (AUC={roc_auc_micro:.3f})")
plt.plot([0, 1], [0, 1], "k--", linewidth=1)
plt.title("ROC Curves - RandomForest")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.show()

# HIỂN THỊ DỰ ĐOÁN: MỖI CLASS 3 ẢNH
imgs_per_class = 3
n_classes = len(SELECTED_CLASSES)

fig, axes = plt.subplots(n_classes, imgs_per_class, figsize=(12, 3 * n_classes))
axes = np.atleast_2d(axes)

for cls_idx, cls_name in enumerate(SELECTED_CLASSES):
    cls_test_idxs = np.where(y_test_labels == cls_idx)[0]
    if len(cls_test_idxs) == 0:
        for j in range(imgs_per_class):
            axes[cls_idx, j].axis("off")
        axes[cls_idx, 0].set_title(f"{cls_name}: không có mẫu test", color="orange")
        continue

    sample_count = min(imgs_per_class, len(cls_test_idxs))
    chosen = np.random.choice(cls_test_idxs, sample_count, replace=False)

    for j in range(imgs_per_class):
        ax = axes[cls_idx, j]
        if j < sample_count:
            idx = chosen[j]
            ax.imshow(X_test_images[idx])
            true_lbl = SELECTED_CLASSES[y_test_labels[idx]]
            pred_lbl = SELECTED_CLASSES[pred_test[idx]]
            color = "green" if true_lbl == pred_lbl else "red"
            ax.set_title(f"T: {true_lbl}\nP: {pred_lbl}", color=color, fontsize=9)
            ax.axis("off")
        else:
            ax.axis("off")

plt.tight_layout()
plt.show()
print(f"Đã hiển thị tối đa {imgs_per_class} ảnh cho mỗi class.")