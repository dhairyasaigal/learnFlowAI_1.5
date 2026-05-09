#!/usr/bin/env python
"""Generate pre-trained LSTM models for forgetting curve and backlog prediction."""

import numpy as np
import tensorflow as tf
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models" / "saved"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

print("🔨 Generating pre-trained LSTM models...")

# ── Forgetting Curve LSTM ──────────────────────────────────
print("\n1️⃣  Building Forgetting Curve LSTM...")

forgetting_model = tf.keras.Sequential([
    tf.keras.layers.LSTM(64, activation='relu', input_shape=(10, 5), return_sequences=True),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.LSTM(32, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')  # Output: recall probability 0-1
])

forgetting_model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['mae']
)

# Generate synthetic training data
np.random.seed(42)
X_train_forgetting = np.random.randn(1000, 10, 5).astype(np.float32)  # 1000 sequences, 10 timesteps, 5 features
# Normalize to [0, 1]
X_train_forgetting = (X_train_forgetting - X_train_forgetting.min(axis=0)) / (X_train_forgetting.max(axis=0) - X_train_forgetting.min(axis=0))

# Create target: students who study more tend to remember more
y_train_forgetting = (X_train_forgetting[:, -1, 0] + 0.3 * X_train_forgetting[:, -1, 1]).reshape(-1, 1)
y_train_forgetting = np.clip(y_train_forgetting, 0, 1)

# Train model
print("   Training forgetting model (100 epochs)...")
forgetting_model.fit(
    X_train_forgetting, y_train_forgetting,
    epochs=100,
    batch_size=32,
    verbose=0
)

forgetting_model_path = MODELS_DIR / "forgetting_model.h5"
forgetting_model.save(str(forgetting_model_path))
print(f"   ✅ Saved to: {forgetting_model_path}")

# ── Backlog Severity LSTM ──────────────────────────────────
print("\n2️⃣  Building Backlog Severity LSTM...")

backlog_model = tf.keras.Sequential([
    tf.keras.layers.LSTM(64, activation='relu', input_shape=(14, 4), return_sequences=True),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.LSTM(32, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')  # Output: severity 0-1 (scales to 0-10)
])

backlog_model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

# Generate synthetic training data for backlog (14-day rolling window)
X_train_backlog = np.random.randn(1000, 14, 4).astype(np.float32)  # 14 days, 4 features
X_train_backlog = (X_train_backlog - X_train_backlog.min(axis=0)) / (X_train_backlog.max(axis=0) - X_train_backlog.min(axis=0))

# Target: backlog severity (students who skip days have higher backlog)
y_train_backlog = (0.3 * X_train_backlog[:, -1, 2] + 0.5 * (1 - X_train_backlog[:, :, 3].mean(axis=1))).reshape(-1, 1)
y_train_backlog = np.clip(y_train_backlog, 0, 1)

# Train model
print("   Training backlog model (100 epochs)...")
backlog_model.fit(
    X_train_backlog, y_train_backlog,
    epochs=100,
    batch_size=32,
    verbose=0
)

backlog_model_path = MODELS_DIR / "backlog_model.h5"
backlog_model.save(str(backlog_model_path))
print(f"   ✅ Saved to: {backlog_model_path}")

print("\n" + "="*60)
print("✅ Both LSTM models generated successfully!")
print("="*60)
print(f"\nModels location: {MODELS_DIR}")
print("\nYou can now run: python app.py")
