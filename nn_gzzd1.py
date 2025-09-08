import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# ===================== 1. 模拟数据 =====================
# 假设我们有 1000 个时间序列样本，每个样本长度为 50，特征维度为 1
np.random.seed(42)
timesteps = 50
features = 1
samples = 1000

# 模拟正常信号
X_normal = np.sin(np.linspace(0, 8*np.pi, timesteps)).reshape(1, timesteps, features)
X_normal = np.repeat(X_normal, samples//2, axis=0) + 0.1*np.random.randn(samples//2, timesteps, features)

# 模拟故障信号
X_fault = np.sin(np.linspace(0, 8*np.pi, timesteps)).reshape(1, timesteps, features)
X_fault = np.repeat(X_fault, samples//2, axis=0) + 0.5*np.random.randn(samples//2, timesteps, features)

# 合并数据和标签
X = np.vstack((X_normal, X_fault))
y = np.array([0]*(samples//2) + [1]*(samples//2))  # 0: 正常, 1: 故障

# ===================== 2. 数据归一化 =====================
X_reshaped = X.reshape(-1, features)  # LSTM 前需要 2D 归一化
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X_reshaped)
X_scaled = X_scaled.reshape(-1, timesteps, features)

# ===================== 3. 划分训练/测试集 =====================
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# ===================== 4. 构建 LSTM 模型 =====================
model = Sequential()
model.add(LSTM(64, input_shape=(timesteps, features), return_sequences=False))
model.add(Dropout(0.2))
model.add(Dense(32, activation='relu'))
model.add(Dense(1, activation='sigmoid'))  # 二分类

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# ===================== 5. 模型训练 =====================
history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=30,
    batch_size=32,
    verbose=1
)

# ===================== 6. 模型评估 =====================
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy:.4f}")

# ===================== 7. 预测与报告 =====================
y_pred = (model.predict(X_test) > 0.5).astype(int)

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ===================== 8. 训练曲线可视化 =====================
plt.figure(figsize=(10,4))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('LSTM Training Process')
plt.legend()
plt.show()
