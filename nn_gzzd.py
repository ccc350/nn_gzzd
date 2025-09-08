import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# ========== 1. 模拟信号数据 ==========
np.random.seed(42)
n_samples = 1200
t = np.linspace(0, 1, 200)  # 每个样本200点

# 正常：1Hz 正弦 + 噪声
normal_signals = [np.sin(2*np.pi*1*t) + 0.1*np.random.randn(len(t)) for _ in range(n_samples//3)]
# 故障1：频率升高
fault1_signals = [np.sin(2*np.pi*2*t) + 0.1*np.random.randn(len(t)) for _ in range(n_samples//3)]
# 故障2：幅值增大 + 噪声增强
fault2_signals = [1.5*np.sin(2*np.pi*1*t) + 0.3*np.random.randn(len(t)) for _ in range(n_samples//3)]

signals = np.array(normal_signals + fault1_signals + fault2_signals)
labels = np.array([0]*(n_samples//3) + [1]*(n_samples//3) + [2]*(n_samples//3))

# 调整数据形状 (样本数, 时间步, 通道数=1)
X = signals[..., np.newaxis]
y = to_categorical(labels, num_classes=3)

# 划分训练/测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=labels)

# ========== 2. 构建 CNN 模型 ==========
model = Sequential([
    Conv1D(32, kernel_size=5, activation="relu", input_shape=(200,1)),
    MaxPooling1D(pool_size=2),
    Conv1D(64, kernel_size=5, activation="relu"),
    MaxPooling1D(pool_size=2),
    Flatten(),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dense(3, activation="softmax")
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

# ========== 3. 训练模型 ==========
history = model.fit(X_train, y_train, epochs=15, batch_size=32, validation_split=0.2, verbose=1)

# ========== 4. 模型评估 ==========
y_pred = np.argmax(model.predict(X_test), axis=1)
y_true = np.argmax(y_test, axis=1)

print("Classification Report：")
print(classification_report(y_true, y_pred, target_names=["正常", "故障1", "故障2"]))

print("混淆矩阵：")
print(confusion_matrix(y_true, y_pred))

# ========== 5. 训练曲线可视化 ==========
plt.figure(figsize=(10,4))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.title("CNN Training Process")
plt.show()
